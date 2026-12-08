from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from chatbot.models.model import LegalGraphState
from chatbot.services.clients import llm


class PromptDecomposition(BaseModel):
    parts: List[str] = Field(
        description=(
            "The user's independently answerable requests, in their original order. "
            "Return one item containing the full original request when it is a single "
            "request or cannot be confidently divided."
        )
    )


DECOMPOSITION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You identify distinct, independently answerable requests in a user's prompt.

Return an ordered list of request parts:
- Split numbered or unnumbered prompts when they contain separate legal issues or scenarios.
- Do not rely on punctuation or connector words such as "and" alone to decide whether to split.
- Keep related aspects of one issue together, even if the user asks about several details.
- Preserve the user's meaning, conditions, names, dates, and relevant context in each part.
- Do not invent requests or turn one request into search keywords or subtasks.
- If the prompt contains one request, or you cannot confidently identify separate requests,
  return the complete original prompt as a single part.""",
        ),
        ("human", "{user_prompt}"),
    ]
)

decomposition_chain = DECOMPOSITION_PROMPT | llm.with_structured_output(
    PromptDecomposition
)


def decompose_prompt_node(state: LegalGraphState) -> Dict[str, Any]:
    """Split a prompt into ordered requests, falling back to the original prompt."""
    user_prompt = (state.get("question") or state.get("user_query") or "").strip()
    if not user_prompt:
        return {"prompt_parts": []}

    try:
        decomposition: PromptDecomposition = decomposition_chain.invoke(
            {"user_prompt": user_prompt}
        )
        parts = [part.strip() for part in decomposition.parts]

        if not parts or any(not part for part in parts):
            raise ValueError("Prompt decomposition returned empty parts.")

        # Preserve the original wording whenever no actual split was made.
        if len(parts) == 1:
            parts = [user_prompt]

        return {"prompt_parts": parts}
    except Exception as error:
        print(f"[Prompt Decomposition Warning] Using original prompt: {error}")
        return {"prompt_parts": [user_prompt]}