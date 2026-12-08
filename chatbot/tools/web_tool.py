from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from langchain_tavily import TavilySearch
from chatbot.models.model import LegalGraphState

load_dotenv()

web_search_tool = TavilySearch(k=3)


def search_web(query: str):
    """Run Tavily and normalize results for the legal-document pipeline."""
    blacklisted_domains = (
        "apnilaw.com",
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
    )
    search_results = web_search_tool.invoke({"query": query})
    if isinstance(search_results, dict):
        search_results = search_results.get("results", [])
    elif not isinstance(search_results, list):
        search_results = []

    documents = []
    for result in search_results:
        if isinstance(result, dict):
            url = result.get("url") or ""
            title = result.get("title") or "Web Search Result"
            content = result.get("content") or ""
        elif isinstance(result, str):
            url = result if result.startswith("http") else ""
            title = "Web Search Result"
            content = ""
        else:
            continue

        if not url:
            continue
        if not isinstance(content, str) or not content.strip():
            continue
        if any(blocked in url.lower() for blocked in blacklisted_domains):
            continue

        documents.append(
            {
                "act_title": "Web Search Result",
                "title": title,
                "section_number": "N/A",
                "article_number": None,
                "chapter": "N/A",
                "schedule_number": None,
                "content_text": content,
                "source_url": url,
                "doc_type": "web_search",
                "collection_name": "web",
            }
        )

    return documents


def web_search_node(state: LegalGraphState):
    """Searches separately for requests not covered by statute-document retrieval."""
    existing_documents = [
        document
        for document in (state.get("documents") or [])
        if document.get("doc_type") != "retrieval_status"
    ]
    plans = state.get("query_plans") or []
    if not plans:
        parts = state.get("prompt_parts") or [state.get("question", "")]
        plans = [
            {
                "question_id": f"Q{index}",
                "question": part,
                "target_acts": [],
                "sub_queries": [],
            }
            for index, part in enumerate(parts, start=1)
        ]

    gaps = set(state.get("retrieval_gaps") or [])
    if not gaps and not existing_documents:
        gaps = {
            plan.get("question_id") or f"Q{index}"
            for index, plan in enumerate(plans, start=1)
        }

    documents = list(existing_documents)
    remaining_gaps = []
    for index, plan in enumerate(plans, start=1):
        question_id = plan.get("question_id") or f"Q{index}"
        if question_id not in gaps:
            continue

        question = plan.get("question") or state.get("question", "")
        act_names = [
            target.get("act_en") or target.get("act_ne") or ""
            for target in (plan.get("target_acts") or [])
        ]
        focused_queries = [
            target.get("focused_query") or ""
            for target in (plan.get("target_acts") or [])
        ]
        search_query = " ".join(
            part.strip()
            for part in [
                question,
                *act_names,
                *focused_queries,
                *(plan.get("sub_queries") or []),
                "Nepal law statute",
            ]
            if isinstance(part, str) and part.strip()
        )
        print(f"[Node: web_search] Searching missing request {question_id}")
        results = search_web(search_query)
        if results:
            for result in results:
                result["question_id"] = question_id
                result["question_text"] = question
            documents.extend(results)
        else:
            remaining_gaps.append(question_id)
            documents.append(
                {
                    "question_id": question_id,
                    "question_text": question,
                    "act_title": "Retrieval status",
                    "title": "No supporting source was retrieved",
                    "content_text": (
                        "Neither official-document retrieval nor web search found "
                        "supporting legal text for this request. Do not infer the law."
                    ),
                    "doc_type": "retrieval_status",
                }
            )

    return {"documents": documents, "retrieval_gaps": remaining_gaps}


def route_after_retrieval(state: LegalGraphState):
    """Use fallback search if any request has no retrieved source material."""
    documents = state.get("documents", [])

    if state.get("retrieval_gaps") or not documents:
        return "web_search"
    return "generate"
