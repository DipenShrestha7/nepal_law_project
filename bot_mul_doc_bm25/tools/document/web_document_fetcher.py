import gc
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List
from urllib.parse import unquote, urljoin, urlparse

import httpx
import pymupdf
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety cap for 512 MB RAM environments
MAX_CANDIDATES_TO_INSPECT = 10
MIN_ACCEPTABLE_SCORE = 30
HIGH_CONFIDENCE_SCORE = 150
CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
DOCUMENT_CACHE_DIR = Path(
    os.getenv(
        "LEGAL_DOCUMENT_CACHE_DIR",
        str(Path(__file__).resolve().parents[2] / "cache" / "legal_documents"),
    )
)

# ============================================================================
# 1. Output Data Structure
# ============================================================================


@dataclass
class DocumentFetchResult:
    success: bool
    source_url: str | None = None
    file_bytes: bytes | None = None
    file_text: str | None = None
    file_type: str | None = None  # "pdf", "embedded_pdf", "html_statute"
    is_english: bool = False
    target_collection: str | None = None
    error_message: str | None = None


# ============================================================================
# 2. Language & Completeness Evaluators
# ============================================================================


def inspect_pdf_bytes(pdf_bytes: bytes) -> tuple[bool, str]:
    """
    Safely inspects page 1 of a PDF in a context manager (preventing C-heap leaks).
    Returns (is_english, page1_text).
    """
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            if len(doc) == 0:
                return False, ""

            first_page_text = doc[0].get_text("text").strip()
            if not first_page_text:
                return False, ""

            devanagari_chars = len(re.findall(r"[\u0900-\u097F]", first_page_text))
            total_chars = max(len(first_page_text), 1)
            is_english = (devanagari_chars / total_chars) < 0.10
            return is_english, first_page_text
    except Exception:
        return False, ""


def is_complete_html_statute(html_str: str) -> bool:
    """
    Validates plain HTML text to ensure it represents a complete statute
    rather than a short blog post, summary, or incomplete snippet.
    """
    soup = BeautifulSoup(html_str, "html.parser")
    clean_text = soup.get_text(separator=" ")

    if len(clean_text) < 6000:
        return False

    clean_text_lower = clean_text.lower()
    en_markers = ["section", "sub-section", "preamble", "chapter", "enacted by"]
    ne_markers = ["दफा", "उपदफा", "प्रस्तावना", "परिच्छेद", "ऐन"]

    has_en_structure = sum(1 for kw in en_markers if kw in clean_text_lower) >= 2
    has_ne_structure = sum(1 for kw in ne_markers if kw in clean_text_lower) >= 2

    return has_en_structure or has_ne_structure


# ============================================================================
# 3. Safe HTTP Streamer & HTML/Embedded PDF Resolver
# ============================================================================


async def _safe_get(
    client: httpx.AsyncClient, url: str, timeout: float = 15.0
) -> tuple[int, str, bytes]:
    """
    Streams response bytes up to MAX_DOWNLOAD_BYTES so oversized PDFs never trigger OOM.
    Returns (status_code, content_type, body_bytes).
    """
    async with client.stream(
        "GET", url, timeout=timeout, follow_redirects=True
    ) as response:
        content_type = response.headers.get("content-type", "").lower()
        if response.status_code != 200:
            return response.status_code, content_type, b""

        content_length = response.headers.get("content-length")
        if content_length and content_length.isdigit():
            if int(content_length) > MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"File exceeds {MAX_DOWNLOAD_BYTES // (1024 * 1024)}MB limit"
                )

        chunks = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=65536):
            chunks.extend(chunk)
            if len(chunks) > MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"File exceeded {MAX_DOWNLOAD_BYTES // (1024 * 1024)}MB limit"
                )

        return 200, content_type, bytes(chunks)


def _extract_pdf_links_from_html(
    base_url: str, html_text: str
) -> tuple[list[str], list[str]]:
    """
    Extracts embedded PDF URLs (from tags, viewer query params, or raw JS/text URLs)
    and Law Commission detail URLs from an HTML page.
    """
    soup = BeautifulSoup(html_text, "html.parser")
    pdf_urls: list[str] = []
    detail_urls: list[str] = []

    for tag in soup.find_all(["iframe", "embed", "object", "a"]):
        src = tag.get("src") or tag.get("data") or tag.get("href")
        if not src:
            continue

        src = unquote(src)
        if "file=" in src:
            match = re.search(r"[?&]file=([^&]+)", src)
            if match:
                src = match.group(1)

        full_url = urljoin(base_url, src)
        if ".pdf" in full_url.lower() and full_url not in pdf_urls:
            pdf_urls.append(full_url)
        elif (
            "lawcommission.gov.np/content/" in full_url.lower()
            and full_url not in detail_urls
        ):
            detail_urls.append(full_url)

    # Fallback: extract direct PDF URLs embedded in JS or viewer text (e.g. giwmscdnone.gov.np)
    for raw_pdf in re.findall(
        r'https?://[^\s"\'<>]+\.pdf', html_text, flags=re.IGNORECASE
    ):
        clean_pdf = unquote(raw_pdf)
        if clean_pdf not in pdf_urls:
            pdf_urls.append(clean_pdf)

    return pdf_urls, detail_urls


async def resolve_and_download_url(client: httpx.AsyncClient, url: str) -> dict:
    """
    Fetches a URL safely. Direct PDFs are returned immediately.
    If the URL is an HTML landing page with an embedded PDF viewer, extracts and downloads the PDF.
    """
    try:
        status, content_type, body = await _safe_get(client, url, timeout=15.0)
        if status != 200 or not body:
            print(f"[Resolver Warning] HTTP {status} or empty response from {url}")
            return {"valid": False, "url": url}

        # Case A: Direct PDF Link
        if "application/pdf" in content_type or body.startswith(b"%PDF"):
            return {
                "valid": True,
                "url": url,
                "file_bytes": body,
                "file_type": "pdf",
            }

        # Case B: HTML Landing Page
        if "text/html" in content_type:
            html_text = body.decode("utf-8", errors="ignore")
            del body

            pdf_urls, detail_urls = _extract_pdf_links_from_html(url, html_text)

            for pdf_url in pdf_urls[:3]:
                try:
                    p_status, p_content_type, p_body = await _safe_get(
                        client, pdf_url, timeout=15.0
                    )
                    if p_status == 200 and p_body.startswith(b"%PDF"):
                        return {
                            "valid": True,
                            "url": pdf_url,
                            "file_bytes": p_body,
                            "file_type": "embedded_pdf",
                        }
                    print(
                        f"[Resolver Warning] Embedded link was not a PDF "
                        f"(HTTP {p_status}, {p_content_type}): {pdf_url}"
                    )
                except Exception as error:
                    print(
                        f"[Resolver Warning] Embedded PDF failed for {pdf_url}: "
                        f"{type(error).__name__} {error!r}"
                    )
                    continue

            for detail_url in detail_urls[:3]:
                try:
                    d_status, _, d_body = await _safe_get(
                        client, detail_url, timeout=15.0
                    )
                    if d_status != 200 or not d_body:
                        print(
                            f"[Resolver Warning] Detail page returned HTTP "
                            f"{d_status} or an empty body: {detail_url}"
                        )
                        continue
                    if d_body.startswith(b"%PDF"):
                        return {
                            "valid": True,
                            "url": detail_url,
                            "file_bytes": d_body,
                            "file_type": "pdf",
                        }

                    d_html = d_body.decode("utf-8", errors="ignore")
                    del d_body
                    sub_pdfs, _ = _extract_pdf_links_from_html(detail_url, d_html)
                    for sub_pdf in sub_pdfs[:2]:
                        try:
                            p_status, p_content_type, p_body = await _safe_get(
                                client, sub_pdf, timeout=15.0
                            )
                            if p_status == 200 and p_body.startswith(b"%PDF"):
                                return {
                                    "valid": True,
                                    "url": sub_pdf,
                                    "file_bytes": p_body,
                                    "file_type": "embedded_pdf",
                                }
                            print(
                                f"[Resolver Warning] Nested link was not a PDF "
                                f"(HTTP {p_status}, {p_content_type}): {sub_pdf}"
                            )
                        except Exception as error:
                            print(
                                f"[Resolver Warning] Nested PDF failed for {sub_pdf}: "
                                f"{type(error).__name__} {error!r}"
                            )

                    if is_complete_html_statute(d_html):
                        return {
                            "valid": True,
                            "url": detail_url,
                            "file_text": d_html,
                            "file_type": "html_text",
                        }
                except Exception as error:
                    print(
                        f"[Resolver Warning] Detail page failed for {detail_url}: "
                        f"{type(error).__name__} {error!r}"
                    )
                    continue

            return {
                "valid": True,
                "url": url,
                "file_text": html_text,
                "file_type": "html_text",
            }
        print(
            f"[Resolver Warning] Unsupported content type '{content_type}' "
            f"from {url}"
        )

    except Exception as error:
        print(
            f"[Resolver Warning] Failed inspecting {url}: "
            f"{type(error).__name__} {error!r}"
        )

    return {"valid": False, "url": url}


# ============================================================================
# 4. Domain & Content Scoring Constants
# ============================================================================

BLACKLISTED_DOMAINS = [
    "slideshare.net",
    "coursehero.com",
    "studocu.com",
    "scribd.com",
    "academia.edu",
    "researchgate.net",
    "github.com",
    "drive.google.com",
    "wordpress.com",
    "blogspot.com",
    "medium.com",
    "apnilaw.com",
    "indiankanoon",
    "nepjol.info",
    "article/download",
    ".co.za",
    ".gov.in",
]

FOREIGN_STATUTE_DOMAINS = [
    ".co.za",
    ".gov.in",
    "indiankanoon",
    "legislation.gov.uk",
    "leginfo.legislature.ca.gov",
]

TRUSTED_ARCHIVES = [
    "lawcommission.gov.np",
    "giwmscdnone.gov.np",
    "ican.org.np",
    "bwcimplementation.org",
    "natlex.ilo.org",
    "ilo.org",
    "molpa.gov.np",
    "nepalrajpatra.ddg.gov.np",
    "ag.gov.np",
    "supremecourt.gov.np",
    "fwld.org",
    "faolex.fao.org",
    "jica.go.jp",
]

KNOWN_DOCUMENT_SOURCES = {
    "civil_code": [
        "https://www.jica.go.jp/english/activities/issues/governance/portal/"
        "__icsFiles/afieldfile/2025/02/06/civil_code_1st_amendment_en.pdf",
        "https://faolex.fao.org/docs/pdf/nep209663.pdf",
    ],
    "penal_code": [
        "https://bwcimplementation.org/sites/default/files/resource/"
        "NP_National%20Penal%20Code%20Act_EN.pdf",
    ],
}

CURRENT_EDITION_MARKERS = ["2017", "2074", "2076", "२०१७", "२०७४", "२०७६"]
HISTORICAL_EDITION_MARKERS = ["1993", "2049", "२०४९"]

STATUTORY_MARKERS = [
    "act no.",
    "an act relating to",
    "preamble:",
    "whereas, it is expedient",
    "short title and commencement",
    "published in nepal gazette",
    "authentication date",
]

USER_SUMMARY_PENALTIES = [
    "submitted by",
    "assignment",
    "lecture notes",
    "summary of",
    "prepared by",
    "class notes",
    "presentation",
    "submitted to",
    "draft bill",
    "proposal",
    "abstract:",
    "keywords:",
    "law review",
    "nepal law review",
    "issn",
    "doi:",
    "journal of",
]


def build_search_queries(act_en: str, act_ne: str) -> List[str]:
    """Build ordered statutory PDF queries for English and Nepali document lookup."""
    raw_en = act_en.replace("(Code)", "Code").strip()
    title_variants = [raw_en]
    variant_without_code = re.sub(
        r"\s*\(Code\)", "", raw_en, flags=re.IGNORECASE
    ).strip()
    variant_without_national = re.sub(
        r"^National\s+", "", variant_without_code, flags=re.IGNORECASE
    ).strip()
    year_stripped = re.sub(r",\s*\d{4}(?:\s*\(\d{4}\))?$", "", raw_en).strip()

    for variant in (
        variant_without_code,
        variant_without_national,
        year_stripped,
    ):
        if variant and variant not in title_variants:
            title_variants.append(variant)

    act_ne = act_ne.strip()
    queries = []
    for title_variant in title_variants:
        queries.extend(
            [
                f'"{title_variant}" Nepal PDF',
                f'"{title_variant}" Nepal site:lawcommission.gov.np',
                f'"{title_variant}" Nepal site:gov.np',
                f'"{title_variant}" Nepal Act PDF English',
            ]
        )
    if act_ne:
        queries.append(f'"{act_ne}" नेपाल site:lawcommission.gov.np')
        queries.append(f'"{act_ne}" नेपाल PDF')

    return queries


def _known_document_sources(
    act_name: str, act_en: str | None = None, act_ne: str | None = None
) -> list[str]:
    title = f"{act_en or act_name} {act_ne or ''}".casefold()
    if ("civil" in title and "code" in title) or (
        "देवानी" in title and "संहिता" in title
    ):
        return KNOWN_DOCUMENT_SOURCES["civil_code"]
    if (
        "penal" in title
        or "criminal code" in title
        or ("अपराध" in title and "संहिता" in title)
    ):
        return KNOWN_DOCUMENT_SOURCES["penal_code"]
    return []


def _is_trusted_document_source(url: str) -> bool:
    hostname = (urlparse(url).hostname or "").casefold()
    if hostname == "gov.np" or hostname.endswith(".gov.np"):
        return True
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in TRUSTED_ARCHIVES
    )


def _matches_expected_document_title(expected_title: str, page_text: str) -> bool:
    title = expected_title.casefold()
    title_region = " ".join(page_text[:3000].casefold().split())
    english_tokens = set(re.findall(r"[a-z]+", title_region))
    nepali_tokens = set(re.findall(r"[\u0900-\u097f]+", title_region))

    if "civil" in title and "code" in title:
        has_english_title = bool(
            re.search(
                r"\b(?:the\s+)?national\s+civil\s+(?:\(?code\)?\s*)?act\b"
                r"|\bcivil\s+code\s+of\s+nepal\b",
                title_region,
            )
        )
        return has_english_title or {"देवानी", "संहिता"}.issubset(nepali_tokens)

    if "penal" in title or "criminal code" in title:
        has_english_title = bool(
            re.search(
                r"\b(?:the\s+)?national\s+(?:penal|criminal)\s+"
                r"(?:\(?code\)?\s*)?(?:act|code)\b",
                title_region,
            )
        )
        return has_english_title or {"अपराध", "संहिता"}.issubset(nepali_tokens)

    expected_tokens = [
        token
        for token in re.findall(r"[a-z]+", title)
        if token not in {"the", "national", "nepal", "act", "of", "to"}
    ]
    if not expected_tokens:
        return True

    if not set(expected_tokens).issubset(english_tokens):
        return False
    return (
        "act" not in title
        or bool(re.search(r"\bact\b", title_region))
        or "ऐन" in nepali_tokens
    )


def score_candidate_document(
    url: str,
    page1_text: str,
    is_english: bool,
    expected_title: str | None = None,
) -> int:
    """
    Calculates a relevance & authority score based on legal structure, domain authority,
    and penalty keywords.
    """
    url_lower = url.lower()
    text_lower = page1_text.lower()

    if any(junk in url_lower for junk in BLACKLISTED_DOMAINS):
        return -500
    if any(foreign in url_lower for foreign in FOREIGN_STATUTE_DOMAINS):
        return -500

    # Immediately disqualify academic journal papers (both PDF and HTML)
    if any(
        marker in text_lower[:1500]
        for marker in ("abstract:", "keywords:", "law review", "issn", "doi:")
    ):
        return -500

    if expected_title:
        if not _matches_expected_document_title(expected_title, page1_text):
            return -500

    score = 50 if is_english else 10

    if any(domain in url_lower for domain in TRUSTED_ARCHIVES):
        score += 40
    if "lawcommission.gov.np" in url_lower or "giwmscdnone.gov.np" in url_lower:
        score += 60

    if any(
        marker in url_lower or marker in text_lower
        for marker in CURRENT_EDITION_MARKERS
    ):
        score += 100
    if any(
        marker in url_lower or marker in text_lower
        for marker in HISTORICAL_EDITION_MARKERS
    ):
        score -= 100

    for marker in STATUTORY_MARKERS:
        if marker in text_lower:
            score += 30

    if "unofficial translation" in text_lower:
        score -= 80

    for penalty in USER_SUMMARY_PENALTIES:
        if penalty in text_lower or penalty in url_lower:
            score -= 150

    if url_lower.endswith(".pdf"):
        score += 60
    if any(
        d in url_lower for d in (".gov.np", "faolex.fao.org", "lawcommission.gov.np")
    ):
        score += 100

    is_nepal_source = (
        ".gov.np" in url_lower
        or "nepal" in text_lower
        or "नेपाल" in page1_text
        or any(domain in url_lower for domain in TRUSTED_ARCHIVES)
    )
    if not is_nepal_source:
        return -500
    if not _is_trusted_document_source(url):
        return -500

    if (
        "short title and commencement" in text_lower
        or "संक्षिप्त नाम र प्रारम्भ" in page1_text
    ):
        score += 80

    return score


def _cache_paths(act_title: str) -> tuple[Path, Path] | None:
    if not re.search(r"\b(act|code)\b|ऐन|संहिता", act_title, re.IGNORECASE):
        return None
    cache_key = hashlib.sha256(
        " ".join(act_title.casefold().split()).encode("utf-8")
    ).hexdigest()
    return (
        DOCUMENT_CACHE_DIR / f"{cache_key}.pdf",
        DOCUMENT_CACHE_DIR / f"{cache_key}.json",
    )


def _load_cached_document(
    act_name: str, act_en: str | None = None
) -> DocumentFetchResult | None:
    act_title = act_en or act_name
    paths = _cache_paths(act_title)
    if paths is None:
        return None

    pdf_path, metadata_path = paths
    if not pdf_path.is_file() or not metadata_path.is_file():
        return None

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if time.time() - float(metadata["cached_at"]) > CACHE_TTL_SECONDS:
            print(f"[Document Cache] Expired cached copy for '{act_title}'")
            return None

        pdf_bytes = pdf_path.read_bytes()
        if (
            len(pdf_bytes) > MAX_DOWNLOAD_BYTES
            or not pdf_bytes.startswith(b"%PDF")
            or hashlib.sha256(pdf_bytes).hexdigest() != metadata["sha256"]
        ):
            print(f"[Document Cache] Invalid cached PDF for '{act_title}'")
            return None

        is_english, page1_text = inspect_pdf_bytes(pdf_bytes)
        source_url = metadata["source_url"]
        if (
            not page1_text
            or not _matches_expected_document_title(act_title, page1_text)
            or not _is_trusted_document_source(source_url)
            or score_candidate_document(
                source_url, page1_text, is_english, expected_title=act_title
            )
            < MIN_ACCEPTABLE_SCORE
        ):
            print(f"[Document Cache] Cached PDF did not pass validation for '{act_title}'")
            return None

        print(f"[Document Cache] Using verified cached copy for '{act_title}'")
        return DocumentFetchResult(
            success=True,
            source_url=source_url,
            file_bytes=pdf_bytes,
            file_type="pdf",
            is_english=is_english,
            target_collection=(
                "core_english_statutes"
                if is_english
                else "nepali_legal_chunks"
            ),
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(
            f"[Document Cache Warning] Could not read cache for '{act_title}': "
            f"{type(error).__name__} {error!r}"
        )
        return None


def _atomic_cache_write(path: Path, contents: bytes) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(contents)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError as error:
                print(
                    f"[Document Cache Warning] Could not remove temporary file "
                    f"{temporary_path}: {type(error).__name__} {error!r}"
                )


def _cache_verified_pdf(
    act_name: str, act_en: str | None, result: DocumentFetchResult
) -> None:
    if not result.file_bytes or not result.source_url:
        return

    act_title = act_en or act_name
    paths = _cache_paths(act_title)
    if paths is None:
        return

    is_english, page1_text = inspect_pdf_bytes(result.file_bytes)
    if (
        not page1_text
        or not _matches_expected_document_title(act_title, page1_text)
        or score_candidate_document(
            result.source_url, page1_text, is_english, expected_title=act_title
        )
        < MIN_ACCEPTABLE_SCORE
    ):
        print(f"[Document Cache] Skipped caching unverified PDF for '{act_title}'")
        return

    pdf_path, metadata_path = paths
    metadata = {
        "act_title": act_title,
        "source_url": result.source_url,
        "cached_at": time.time(),
        "sha256": hashlib.sha256(result.file_bytes).hexdigest(),
    }

    try:
        DOCUMENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_cache_write(pdf_path, result.file_bytes)
        _atomic_cache_write(
            metadata_path,
            json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
        )
        print(f"[Document Cache] Stored verified copy for '{act_title}'")
    except OSError as error:
        print(
            f"[Document Cache Warning] Could not store '{act_title}': "
            f"{type(error).__name__} {error!r}"
        )


# ============================================================================
# 5. Core Fetching & Selection Engine
# ============================================================================


class WebDocumentFetcher:
    def __init__(self, tavily_api_key: str | None = None):
        self.search_tool = TavilySearch(max_results=10)

    async def _search_web_for_links(
        self,
        act_name: str,
        act_en: str | None = None,
        act_ne: str | None = None,
        search_terms: list[str] | None = None,
    ) -> list[str]:
        """Searches the web using ordered statutory anchor phrases."""
        official_en = (act_en or act_name).strip()
        official_ne = (act_ne or "").strip()
        urls: list[str] = []
        seen_urls: set[str] = set()
        targeted_queries = [
            f'"{official_en}" {term[:180]} Nepal law PDF'
            for term in (search_terms or [])
            if term.strip()
        ]
        queries = list(
            dict.fromkeys(targeted_queries + build_search_queries(official_en, official_ne))
        )

        for query in queries:
            try:
                results = await self.search_tool.ainvoke({"query": query})
                if isinstance(results, dict):
                    results = results.get("results", [])
                elif not isinstance(results, list):
                    results = []

                for res in results:
                    url = (
                        res.get("url")
                        if isinstance(res, dict)
                        else (
                            res
                            if isinstance(res, str) and res.startswith("http")
                            else None
                        )
                    )
                    if (
                        url
                        and url not in seen_urls
                        and not any(
                            blocked in url.lower() for blocked in BLACKLISTED_DOMAINS
                        )
                        and not any(
                            foreign in url.lower()
                            for foreign in FOREIGN_STATUTE_DOMAINS
                        )
                    ):
                        seen_urls.add(url)
                        urls.append(url)
            except Exception as error:
                print(
                    f"[Search Warning] Query failed: {query}: "
                    f"{type(error).__name__} {error!r}"
                )

            if len(urls) >= 10:
                break

        return urls[:10]

    async def fetch_best_document(
        self,
        act_name: str,
        act_en: str | None = None,
        act_ne: str | None = None,
        search_terms: list[str] | None = None,
    ) -> DocumentFetchResult:
        """
        Uses a verified cache, then curated sources, then trusted search results.
        Candidate documents are inspected sequentially with a bounded download count.
        """
        cached_result = _load_cached_document(act_name, act_en)
        if cached_result:
            return cached_result

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "application/pdf,text/html,application/xhtml+xml,*/*;q=0.9",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "close",
        }

        async def candidate_urls():
            seen_urls = set()
            for url in _known_document_sources(act_name, act_en, act_ne):
                if url not in seen_urls:
                    seen_urls.add(url)
                    yield url

            search_urls = await self._search_web_for_links(
                act_name,
                act_en,
                act_ne,
                search_terms=search_terms,
            )
            clean_urls = [
                url
                for url in search_urls
                if _is_trusted_document_source(url)
                and not any(bad in url.lower() for bad in BLACKLISTED_DOMAINS)
            ]
            clean_urls.sort(
                key=lambda url: (
                    ".gov.np" in url.lower(),
                    url.lower().endswith(".pdf"),
                ),
                reverse=True,
            )
            for url in clean_urls:
                if url not in seen_urls:
                    seen_urls.add(url)
                    yield url

        best_result: DocumentFetchResult | None = None
        best_score = MIN_ACCEPTABLE_SCORE - 1
        inspected_count = 0

        async with httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=15.0,
            verify=False,
        ) as client:
            async for url in candidate_urls():
                if inspected_count >= MAX_CANDIDATES_TO_INSPECT:
                    break
                inspected_count += 1
                print(f"[Document Fetch] Inspecting candidate {inspected_count}: {url}")
                candidate = await resolve_and_download_url(client, url)
                if not candidate.get("valid"):
                    continue

                file_type = candidate.get("file_type")
                if file_type in ("pdf", "embedded_pdf"):
                    pdf_bytes = candidate.get("file_bytes")
                    if not pdf_bytes:
                        continue
                    is_english, page1_text = inspect_pdf_bytes(pdf_bytes)
                    if not _matches_expected_document_title(
                        act_en or act_name, page1_text
                    ):
                        print(
                            f"[Document Fetch] Rejected PDF with a non-matching "
                            f"title: {candidate['url']}"
                        )
                        del candidate, pdf_bytes
                        gc.collect()
                        continue

                    score = score_candidate_document(
                        url=candidate["url"],
                        page1_text=page1_text,
                        is_english=is_english,
                        expected_title=act_en or act_name,
                    )

                    if score < MIN_ACCEPTABLE_SCORE:
                        print(
                            f"[Document Fetch] Rejected low-scoring PDF "
                            f"(score {score}): {candidate['url']}"
                        )
                        del pdf_bytes, candidate
                        gc.collect()
                        continue

                    candidate_result = DocumentFetchResult(
                        success=True,
                        source_url=candidate["url"],
                        file_bytes=pdf_bytes,
                        file_type=file_type,
                        is_english=is_english,
                        target_collection=(
                            "core_english_statutes"
                            if is_english
                            else "nepali_legal_chunks"
                        ),
                    )
                    candidate["file_bytes"] = None
                    del candidate, pdf_bytes
                    if score > best_score:
                        if best_result:
                            best_result.file_bytes = None
                            best_result.file_text = None
                            gc.collect()
                        best_result = candidate_result
                        best_score = score
                    else:
                        candidate_result.file_bytes = None

                    if score >= HIGH_CONFIDENCE_SCORE:
                        break

                elif file_type == "html_text":
                    html_str = candidate.get("file_text", "")
                    if not is_complete_html_statute(html_str):
                        del html_str, candidate
                        gc.collect()
                        continue

                    if not _matches_expected_document_title(
                        act_en or act_name, html_str[:3000]
                    ):
                        print(
                            f"[Document Fetch] Rejected HTML with a non-matching "
                            f"title: {candidate['url']}"
                        )
                        del html_str, candidate
                        gc.collect()
                        continue

                    devanagari_chars = len(re.findall(r"[\u0900-\u097F]", html_str))
                    is_english = (devanagari_chars / max(len(html_str), 1)) < 0.10

                    score = score_candidate_document(
                        url=candidate["url"],
                        page1_text=html_str[:2000],
                        is_english=is_english,
                        expected_title=act_en or act_name,
                    )

                    if score < MIN_ACCEPTABLE_SCORE:
                        print(
                            f"[Document Fetch] Rejected low-scoring HTML "
                            f"(score {score}): {candidate['url']}"
                        )
                        del html_str, candidate
                        gc.collect()
                        continue

                    candidate_result = DocumentFetchResult(
                        success=True,
                        source_url=candidate["url"],
                        file_text=html_str,
                        file_type="html_statute",
                        is_english=is_english,
                        target_collection=(
                            "core_english_statutes"
                            if is_english
                            else "nepali_legal_chunks"
                        ),
                    )
                    candidate["file_text"] = None
                    del html_str, candidate
                    if score > best_score:
                        if best_result:
                            best_result.file_bytes = None
                            best_result.file_text = None
                            gc.collect()
                        best_result = candidate_result
                        best_score = score
                    else:
                        candidate_result.file_text = None

                    if score >= HIGH_CONFIDENCE_SCORE:
                        break

        if best_result:
            if best_result.file_bytes:
                _cache_verified_pdf(act_name, act_en, best_result)
            print(
                f"[Selection Success] Selected URL: {best_result.source_url} "
                f"(Score: {best_score})"
            )
            return best_result

        return DocumentFetchResult(
            success=False,
            error_message="No verified or complete legal documents found matching quality standards.",
        )
