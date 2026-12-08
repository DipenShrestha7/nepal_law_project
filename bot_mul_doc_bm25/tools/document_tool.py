import asyncio
import gc
from chatbot.tools.document.data_extractor import live_web_search_and_extract
from chatbot.models.model import LegalGraphState


def doc_search_node(state: LegalGraphState) -> dict:
    """
    Processes unique document groups sequentially and associates extracted
    context with every request that needs each document.
    """
    original_query = state.get("question", "")
    plans = state.get("query_plans") or []
    if not plans:
        anchors = state.get("anchors") or {}
        plans = [
            {
                "question_id": "Q1",
                "question": original_query,
                "target_acts": [
                    {
                        "act_en": state.get("official_act_en")
                        or anchors.get("target_act", ""),
                        "act_ne": state.get("official_act_ne", ""),
                        "focused_query": original_query,
                    }
                ],
                "sub_queries": state.get("sub_queries", []),
            }
        ]

    question_order = {}
    question_texts = {}
    for index, plan in enumerate(plans, start=1):
        question_id = plan.get("question_id") or f"Q{index}"
        question_order[question_id] = index
        question_texts[question_id] = plan.get("question", "")

    groups: dict[str, dict] = {}
    for index, plan in enumerate(plans, start=1):
        question_id = plan.get("question_id") or f"Q{index}"
        question = plan.get("question") or original_query
        targets = plan.get("target_acts") or [{}]

        for target in targets:
            act_en = (target.get("act_en") or "").strip()
            act_ne = (target.get("act_ne") or "").strip()
            act_name = act_en or act_ne or question
            normalized_name = " ".join((act_en or act_ne).casefold().split())
            group_key = normalized_name or f"unresolved:{question_id}"

            if group_key not in groups:
                groups[group_key] = {
                    "act_name": act_name,
                    "act_en": act_en,
                    "act_ne": act_ne,
                    "requests": {},
                }

            group = groups[group_key]
            request = group["requests"].setdefault(
                question_id,
                {
                    "question_id": question_id,
                    "question": question,
                    "search_queries": [],
                },
            )
            focused_query = (target.get("focused_query") or "").strip()
            request["search_queries"].extend(
                query
                for query in [
                    focused_query,
                    *plan.get("sub_queries", []),
                    *plan.get("statutory_keywords", []),
                ]
                if isinstance(query, str) and query.strip()
            )

    async def process_groups() -> tuple[list[dict], list[str]]:
        documents = []
        successful_request_groups: dict[str, int] = {}
        expected_request_groups: dict[str, int] = {}

        for group in groups.values():
            query_specs = []
            for request in group["requests"].values():
                queries = list(dict.fromkeys(request["search_queries"]))
                query_specs.append(
                    {
                        "question_id": request["question_id"],
                        "question": request["question"],
                        "search_query": " ".join(queries) or request["question"],
                    }
                )
                expected_request_groups[request["question_id"]] = (
                    expected_request_groups.get(request["question_id"], 0) + 1
                )

            print(
                f"[Node: doc_search] Fetching document for: '{group['act_name']}' "
                f"(requests: {', '.join(group['requests'])})"
            )
            result = await live_web_search_and_extract(
                act_name=group["act_name"],
                user_query=original_query,
                act_en=group["act_en"] or None,
                act_ne=group["act_ne"] or None,
                query_specs=query_specs,
            )

            if result["success"]:
                for extracted in result["results"]:
                    if not extracted["success"]:
                        continue
                    question_id = extracted["question_id"]
                    successful_request_groups[question_id] = (
                        successful_request_groups.get(question_id, 0) + 1
                    )
                    documents.append(
                        {
                            "question_id": question_id,
                            "question_text": extracted["question"],
                            "act_title": group["act_name"],
                            "title": "Official document excerpt",
                            "content_text": extracted["extracted_context"],
                            "source_url": result["source_url"],
                            "doc_type": "document_pdf",
                        }
                    )
            else:
                print(
                    f"[Node: doc_search] {result.get('error', 'Document search failed.')}"
                )
            gc.collect()

        retrieval_gaps = [
            question_id
            for question_id, expected_count in expected_request_groups.items()
            if successful_request_groups.get(question_id, 0) < expected_count
        ]
        for question_id in retrieval_gaps:
            documents.append(
                {
                    "question_id": question_id,
                    "question_text": question_texts.get(question_id, ""),
                    "act_title": "Retrieval status",
                    "title": "Some required source material was unavailable",
                    "content_text": (
                        "The document search did not retrieve relevant provisions "
                        "for every source needed to answer this request. Do not "
                        "infer missing legal rules."
                    ),
                    "doc_type": "retrieval_status",
                }
            )

        documents.sort(
            key=lambda document: question_order.get(
                document.get("question_id", ""), len(question_order)
            )
        )
        return documents, retrieval_gaps

    documents, retrieval_gaps = asyncio.run(process_groups())
    return {"documents": documents, "retrieval_gaps": retrieval_gaps}
