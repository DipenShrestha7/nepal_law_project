from typing import Any, Dict, List, Optional, TypedDict


class StatutoryAnchors(TypedDict):
    article_number: Optional[int]
    section_number: Optional[int]
    schedule_number: Optional[int]
    article_numbers: List[int]
    section_numbers: List[int]
    schedule_numbers: List[int]
    target_act: Optional[str]
    is_constitutional_schedule_query: bool


class LegalGraphState(TypedDict, total=False):
    question: str
    prompt_parts: List[str]
    query_plans: List[Dict[str, Any]]
    target_acts: List[Dict[str, str]]
    official_act_en: str
    official_act_ne: str
    statutory_keywords: List[str]
    sub_queries: List[str]
    search_query: str
    search_queries: List[str]
    anchors: StatutoryAnchors
    documents: List[Dict[str, Any]]
    retrieval_gaps: List[str]
    context_str: str
    answer: str
