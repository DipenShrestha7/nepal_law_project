import re
from typing import Any, Dict, List
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from chatbot.models.model import LegalGraphState
from chatbot.utils.extraction import extract_statutory_anchors
from chatbot.services.clients import llm


class TargetAct(BaseModel):
    act_en: str = Field(
        description="Official English title of the governing Nepalese statute (e.g., 'National Civil (Code) Act, 2017')"
    )
    act_ne: str = Field(
        description="Official Nepali title in Devanagari (e.g., 'मुलुकी देवानी संहिता, २०७४')"
    )
    focused_query: str = Field(
        description="Keyword-dense search phrase to match sections inside this specific Act"
    )


class LegalSearchPlan(BaseModel):
    target_acts: List[TargetAct] = Field(
        description="All governing Nepalese Acts needed to answer this request; include multiple Acts only when needed"
    )
    statutory_keywords: List[str] = Field(
        description="3-5 formal statutory terms likely to appear inside the exact sections"
    )
    sub_queries: List[str] = Field(
        description="1-3 focused search phrases for in-memory BM25 section matching"
    )


SYSTEM_EXPANSION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert Nepalese legal research assistant and search query optimizer.
Your task is to analyze one independently answerable request and build a structured search plan for retrieving the governing Nepalese statute PDF and matching the exact sections via in-memory lexical (BM25) search.

GUIDELINES:
1. Identify the Statute: Determine the exact official English and Devanagari Nepali titles of the governing Nepalese Act or Regulation—even if the user did not name any Act in their question.
   - Normalize colloquial names to official titles (e.g., "Muluki Civil Code" -> "National Civil (Code) Act, 2017" / "मुलुकी देवानी संहिता, २०७४").
   - For open questions without an Act name, infer the governing law (e.g., "minimum age to marry" -> "National Civil (Code) Act, 2017"; "murder" -> "National Penal (Code) Act, 2017").
2. Statutory Keywords: Provide 3-5 formal terms actually printed inside Nepalese statutory text that verify the right section was retrieved (e.g., for marriage age, use "twenty years of age" and "conclude marriage" rather than "minimum age").
3. Sub-Queries for BM25: Convert layperson phrasing into 1-3 keyword-dense queries using formal statutory vocabulary.
   - Do not invent legal facts, ages, or gender-specific rules in a search query.
     Use neutral statutory terms when the rule is uncertain.
    For Example:
   - "haddamyad" -> "statute of limitation time limit appeal days"
   - "murder" -> "homicide intention of causing death life imprisonment"
   - "firing" -> "employment termination dismissal notice period"
   - For punishment for child marriage, include the National Penal (Code) Act, 2017
     and focus on Section 173, prohibition of child marriage, imprisonment, and fine.
     The Act Relating to Children is not a substitute for the criminal penalty provision.
   - If this request has multiple aspects, create separate sub-queries for each aspect.""",
        ),
        ("human", "{user_query}"),
    ]
)

# Bind structured Pydantic output directly to the LLM
query_planner_chain = SYSTEM_EXPANSION_PROMPT | llm.with_structured_output(
    LegalSearchPlan
)


def _is_child_marriage_penalty_request(query: str) -> bool:
    normalized_query = query.casefold()
    child_marriage_terms = (
        "child marriage",
        "child-marriage",
        "underage marriage",
        "minor marriage",
        "marriage of a child",
        "बाल विवाह",
    )
    penalty_terms = (
        "punishment",
        "penalty",
        "punishable",
        "imprisonment",
        "fine",
        "sentence",
        "सजाय",
        "दण्ड",
        "कैद",
        "जरिवाना",
    )
    return any(term in normalized_query for term in child_marriage_terms) and any(
        term in normalized_query for term in penalty_terms
    )


def _is_marriage_conditions_request(query: str) -> bool:
    normalized_query = query.casefold()
    has_marriage_topic = any(
        term in normalized_query
        for term in ("marriage", "marry", "विवाह", "विवाहको")
    )
    asks_about_conditions = any(
        term in normalized_query
        for term in (
            "condition",
            "requirement",
            "eligible",
            "eligibility",
            "valid marriage",
            "who can marry",
        )
    )
    return (
        has_marriage_topic
        and asks_about_conditions
        and not _is_child_marriage_penalty_request(query)
    )


def prepare_query_node(state: LegalGraphState) -> Dict[str, Any]:
    original_query = (state.get("question") or state.get("user_query") or "").strip()
    prompt_parts = [
        part.strip()
        for part in state.get("prompt_parts", [])
        if isinstance(part, str) and part.strip()
    ] or ([original_query] if original_query else [])

    query_plans: List[Dict[str, Any]] = []
    for index, user_query in enumerate(prompt_parts, start=1):
        anchors = extract_statutory_anchors(user_query)
        target_acts: List[Dict[str, str]] = []
        statutory_keywords: List[str] = []
        sub_queries: List[str] = []

        try:
            plan: LegalSearchPlan = query_planner_chain.invoke(
                {"user_query": user_query}
            )
            target_acts = [
                {
                    "act_en": act.act_en.strip(),
                    "act_ne": act.act_ne.strip(),
                    "focused_query": act.focused_query.strip(),
                }
                for act in plan.target_acts
                if act.act_en.strip() or act.act_ne.strip()
            ]
            statutory_keywords = [
                keyword.strip()
                for keyword in plan.statutory_keywords
                if keyword.strip()
            ]
            sub_queries = [
                query.strip() for query in plan.sub_queries if query.strip()
            ]
        except Exception as error:
            print(
                f"[Query Node Warning] Planning failed for Q{index}: {error}"
            )
            if isinstance(anchors, dict) and anchors.get("target_act"):
                target_acts = [
                    {
                        "act_en": str(anchors["target_act"]),
                        "act_ne": "",
                        "focused_query": user_query,
                    }
                ]
            sub_queries = [
                " ".join(re.findall(r"\b[A-Za-z]{4,}\b", user_query))
                or user_query
            ]

        if not target_acts and isinstance(anchors, dict) and anchors.get("target_act"):
            target_acts = [
                {
                    "act_en": str(anchors["target_act"]),
                    "act_ne": "",
                    "focused_query": user_query,
                }
            ]

        if _is_marriage_conditions_request(user_query):
            target_acts = [
                {
                    "act_en": "National Civil (Code) Act, 2017",
                    "act_ne": "मुलुकी देवानी संहिता, २०७४",
                    "focused_query": (
                        "marriage may be concluded age consent prohibited degree "
                        "relationship already married"
                    ),
                }
            ]
            sub_queries = [
                (
                    "marriage may be concluded age consent prohibited degree "
                    "relationship already married"
                ),
                "marriage free and full consent",
                "marriage prohibited degree of relationship",
                "marriage registration authority",
            ]
            statutory_keywords = [
                "marriage may be concluded",
                "consent",
                "prohibited degree of relationship",
                "already married",
                "marriage registration",
            ]

        if _is_child_marriage_penalty_request(user_query) and not any(
            "penal" in act["act_en"].casefold()
            or "criminal code" in act["act_en"].casefold()
            or "अपराध संहिता" in act["act_ne"]
            for act in target_acts
        ):
            target_acts.append(
                {
                    "act_en": "National Penal (Code) Act, 2017",
                    "act_ne": "मुलुकी अपराध संहिता, २०७४",
                    "focused_query": (
                        "Section 173 prohibition of child marriage "
                        "imprisonment fine"
                    ),
                }
            )
            for query in (
                "Section 173 child marriage punishment",
                "prohibition of child marriage imprisonment fine",
            ):
                if query not in sub_queries:
                    sub_queries.insert(0, query)
            statutory_keywords.extend(
                keyword
                for keyword in (
                    "Section 173",
                    "prohibition of child marriage",
                    "imprisonment",
                    "fine",
                )
                if keyword not in statutory_keywords
            )

        if isinstance(anchors, dict):
            anchor_terms = []
            for key, label in (
                ("section_number", "Section"),
                ("article_number", "Article"),
                ("schedule_number", "Schedule"),
            ):
                value = anchors.get(key)
                if value is not None:
                    anchor_term = f"{label} {value}"
                    anchor_terms.append(anchor_term)
                    if anchor_term not in statutory_keywords:
                        statutory_keywords.insert(0, anchor_term)
            sub_queries = anchor_terms + sub_queries

        if not sub_queries:
            sub_queries = [user_query]

        query_plans.append(
            {
                "question_id": f"Q{index}",
                "question": user_query,
                "target_acts": target_acts,
                "statutory_keywords": list(dict.fromkeys(statutory_keywords)),
                "sub_queries": list(dict.fromkeys(sub_queries))[:4],
                "anchors": anchors,
            }
        )
        planned_act_names = [
            act["act_en"] or act["act_ne"] for act in target_acts
        ]
        print(
            f"[Query Plan] Q{index}: Acts={planned_act_names}; "
            f"queries={query_plans[-1]['sub_queries']}"
        )

    first_plan = query_plans[0] if query_plans else {}
    first_target = (first_plan.get("target_acts") or [{}])[0]
    first_sub_queries = first_plan.get("sub_queries", [])

    return {
        "query_plans": query_plans,
        "target_acts": first_plan.get("target_acts", []),
        "official_act_en": first_target.get("act_en", ""),
        "official_act_ne": first_target.get("act_ne", ""),
        "statutory_keywords": first_plan.get("statutory_keywords", []),
        "sub_queries": first_sub_queries,
        "search_queries": first_sub_queries,
        "search_query": " | ".join(first_sub_queries),
        "anchors": first_plan.get("anchors", {}),
    }
