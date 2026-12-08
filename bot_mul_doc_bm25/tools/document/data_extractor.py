import pymupdf
import re
import os
import unicodedata
from rank_bm25 import BM25Okapi
from langchain_openai import ChatOpenAI
from chatbot.tools.document.web_document_fetcher import (
    WebDocumentFetcher,
    DocumentFetchResult,
)

from chatbot.config import OPENROUTER_API_KEY, DEFAULT_MODEL

translator_llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    model=DEFAULT_MODEL,
    temperature=0.1,
    default_headers={
        "HTTP-Referer": os.getenv("APP_URL", "http://localhost:3000"),
        "X-Title": "Nepal Legal Assistant - English",
    },
)

RETRIEVAL_STOPWORDS = {
    "a",
    "an",
    "act",
    "and",
    "are",
    "about",
    "be",
    "by",
    "can",
    "code",
    "could",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "law",
    "of",
    "on",
    "or",
    "should",
    "section",
    "statute",
    "subsection",
    "the",
    "this",
    "to",
    "under",
    "was",
    "what",
    "when",
    "which",
    "who",
    "with",
    "would",
}


def extract_and_split_pdf_in_memory(pdf_bytes: bytes) -> list[str]:
    """
    Extracts text from PDF bytes in RAM and splits into logical sections.
    Supports both English and Devanagari text.
    """
    full_text = ""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                full_text += text + "\n"

    full_text = unicodedata.normalize("NFC", full_text)
    full_text = re.sub(r"\s+", " ", full_text)

    # Split ONLY at actual section headings (e.g., "Section 14." or "दफा १४.")
    if re.search(r"दफा\s*[\d०-९]+\s*[\.:।\-]", full_text):
        raw_parts = re.split(r"(?=दफा\s*[\d०-९]+\s*[\.:।\-])", full_text)
        sections = [p.strip() for p in raw_parts if len(p.strip()) > 30]
    elif re.search(r"\bSection\s+\d+\s*[\.:\-]", full_text, flags=re.IGNORECASE):
        raw_parts = re.split(
            r"(?=\bSection\s+\d+\s*[\.:\-])", full_text, flags=re.IGNORECASE
        )
        sections = [p.strip() for p in raw_parts if len(p.strip()) > 30]
    else:
        # Larger 2,500-character fallback chunks (with 300-char overlap)
        sections = [full_text[i : i + 2500] for i in range(0, len(full_text), 2200)]

    return sections


def filter_top_sections_in_memory(
    sections: list[str], user_query: str, top_k: int = 3
) -> list[str]:
    """
    Ranks sections with BM25 and rejects candidates matching fewer than two
    distinct meaningful query terms.
    """
    if not sections:
        return []

    tokenized_corpus = [re.findall(r"\w+", sec.lower()) for sec in sections]
    tokenized_query = re.findall(r"\w+", user_query.lower())
    meaningful_query_tokens = [
        token for token in tokenized_query if token not in RETRIEVAL_STOPWORDS
    ]
    if not meaningful_query_tokens:
        return []
    bm25 = BM25Okapi(tokenized_corpus)
    query_token_set = set(meaningful_query_tokens)
    ranked_sections = sorted(
        zip(bm25.get_scores(tokenized_query), sections, tokenized_corpus),
        key=lambda item: item[0],
        reverse=True,
    )
    top_sections = [
        section
        for _, section, section_tokens in ranked_sections
        if len(query_token_set.intersection(section_tokens)) >= 2
    ][:top_k]
    if not top_sections:
        return []

    # A PDF may be split at sub-clause boundaries (for example, 29(1)(a)).
    # Expand each BM25 hit to every chunk belonging to its parent section so
    # penalties, exceptions, and appeal periods are returned together.
    section_patterns = (
        re.compile(r"^\s*Section\s+(\d+)", re.IGNORECASE),
        re.compile(r"^\s*दफा\s+(\d+)"),
    )

    def parent_section_key(section: str) -> tuple[str, str] | None:
        for pattern in section_patterns:
            match = pattern.match(section)
            if match:
                return (pattern.pattern, match.group(1))
        return None

    sections_by_parent: dict[tuple[str, str], list[str]] = {}
    for section in sections:
        key = parent_section_key(section)
        if key is not None:
            sections_by_parent.setdefault(key, []).append(section)

    expanded_sections: list[str] = []
    seen_sections: set[str] = set()
    for hit in top_sections:
        key = parent_section_key(hit)
        candidates = sections_by_parent.get(key, [hit]) if key is not None else [hit]
        for section in candidates:
            if section not in seen_sections:
                expanded_sections.append(section)
                seen_sections.add(section)

    return expanded_sections


async def translate_snippets_if_needed(snippets: list[str], is_english: bool) -> str:
    """
    If text is already English, returns as is.
    If Devanagari, translates ONLY the top filtered snippets using LLM API.
    """
    combined_text = "\n\n".join(snippets)

    if is_english or not combined_text.strip():
        return combined_text

    # Translate only the small required snippet
    prompt = f"""
    You are an expert Nepalese legal translator.
    Translate the following Nepalese legal provisions into clear, precise legal English.
    Preserve all [Source Statute: ...] headers, section numbers, fines, terms of imprisonment, and legal conditions.

    Nepali Text:
    {combined_text}
    """

    response = await translator_llm.ainvoke(prompt)
    return response.content


async def live_web_search_and_extract(
    act_name: str,
    user_query: str,
    act_en: str | None = None,
    act_ne: str | None = None,
    query_specs: list[dict[str, str]] | None = None,
) -> dict:
    """
    Master Live Pipeline:
    1. Searches web (inspects up to 10 files, prefers English).
    2. Downloads best PDF to RAM.
    3. Splits and filters top sections in RAM using BM25.
    4. Translates required snippets via AI if Nepali.
    5. Returns clean English context ready for the answer node.
    """
    if not query_specs:
        query_specs = [
            {
                "question_id": "Q1",
                "question": user_query,
                "search_query": user_query,
            }
        ]

    search_terms = list(
        dict.fromkeys(
            spec.get("search_query", "").strip()
            for spec in query_specs
            if spec.get("search_query", "").strip()
        )
    )[:3]
    fetcher = WebDocumentFetcher()
    print(f"[Live Fetch] Searching web for latest version of '{act_name}'...")

    # 1. Inspect up to 10 candidate files (Prefers English, falls back to Nepali)
    fetch_result: DocumentFetchResult = await fetcher.fetch_best_document(
        act_name=act_name,
        act_en=act_en,
        act_ne=act_ne,
        search_terms=search_terms,
    )

    if not fetch_result.success:
        return {
            "success": False,
            "error": fetch_result.error_message
            or "Could not retrieve document from web.",
        }

    print(f"[Live Fetch] Retrieved document from: {fetch_result.source_url}")
    print(
        f"[Live Fetch] Language: {'English' if fetch_result.is_english else 'Nepali (Devanagari)'}"
    )

    # 2. Extract & split either a PDF or complete HTML statute in memory
    if fetch_result.file_bytes:
        pdf_bytes = fetch_result.file_bytes
        sections = extract_and_split_pdf_in_memory(pdf_bytes)
        fetch_result.file_bytes = None
        del pdf_bytes
    elif fetch_result.file_text:
        text = unicodedata.normalize("NFC", fetch_result.file_text)
        text = re.sub(r"\s+", " ", text).strip()
        sections = [text[i : i + 800] for i in range(0, len(text), 700)] if text else []
        fetch_result.file_text = None
        del text
    else:
        return {
            "success": False,
            "error": "Document retrieval returned no usable PDF or HTML text.",
        }

    # 3. Rank and translate each assigned request in sequence against this one document.
    # 3. Rank and translate each assigned request in sequence against this one document.
    statute_title = (act_en or act_name).strip()
    extracted_results = []
    for query_spec in query_specs:
        search_query = (
            query_spec.get("search_query") or query_spec.get("question") or user_query
        )
        top_snippets = filter_top_sections_in_memory(
            sections=sections, user_query=search_query, top_k=7
        )
        print(
            f"[Section Retrieval] {query_spec.get('question_id', '')}: "
            f"matched {len(top_snippets)} sections"
        )
        if not top_snippets:
            extracted_results.append(
                {
                    "success": False,
                    "question_id": query_spec.get("question_id", ""),
                    "question": query_spec.get("question", ""),
                    "error": "No relevant sections found in downloaded document.",
                }
            )
            continue

        # Prepend the governing Act title to every individual section after BM25 ranking
        labeled_snippets = [
            f"[Source Statute: {statute_title}]\n{snippet}" for snippet in top_snippets
        ]

        clean_english_context = await translate_snippets_if_needed(
            snippets=labeled_snippets, is_english=fetch_result.is_english
        )
        extracted_results.append(
            {
                "success": True,
                "question_id": query_spec.get("question_id", ""),
                "question": query_spec.get("question", ""),
                "extracted_context": clean_english_context,
            }
        )

    if not any(result["success"] for result in extracted_results):
        return {
            "success": False,
            "error": "No relevant sections found in downloaded document.",
            "results": extracted_results,
        }

    # 4. Return only extracted text, not the downloaded file bytes, to graph state.
    return {
        "success": True,
        "source_url": fetch_result.source_url,
        "is_english_source": fetch_result.is_english,
        "results": extracted_results,
        "extracted_context": "\n\n".join(
            result["extracted_context"]
            for result in extracted_results
            if result["success"]
        ),
    }
