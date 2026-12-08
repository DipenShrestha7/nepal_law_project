from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from chatbot.models.model import LegalGraphState
from chatbot.nodes.decompose_prompt_node import decompose_prompt_node
from chatbot.nodes.query_node import prepare_query_node
from chatbot.nodes.format_node import format_context_node
from chatbot.nodes.answer_node import generate_answer_node
from chatbot.tools.web_tool import web_search_node, route_after_retrieval
from chatbot.tools.document_tool import doc_search_node


def build_english_rag_graph() -> CompiledStateGraph:
    """
    Constructs and compiles the master English Legal RAG LangGraph workflow.

    Execution Paths:
    1. Web Document Search:
       decompose_prompt -> prepare_query -> retrieve -> format_context -> generate -> END

    2. Web Search Fallback:
       decompose_prompt -> prepare_query -> retrieve -> web_search -> format_context -> generate -> END
    """
    workflow = StateGraph(LegalGraphState)

    # 1. Register all graph nodes
    workflow.add_node("decompose_prompt", decompose_prompt_node)
    workflow.add_node("prepare_query", prepare_query_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("doc_search", doc_search_node)
    workflow.add_node("format_context", format_context_node)
    workflow.add_node("generate", generate_answer_node)

    # 2. Set entry point and primary edge
    workflow.set_entry_point("decompose_prompt")
    workflow.add_edge("decompose_prompt", "prepare_query")
    workflow.add_edge("prepare_query", "doc_search")

    # 3. Add conditional fallback edge after vector retrieval
    workflow.add_conditional_edges(
        "doc_search",
        route_after_retrieval,
        {
            "web_search": "web_search",
            "generate": "format_context",  # Redirects local retrieval output to format_context
        },
    )

    # 4. Connect fallback path into context formatting
    workflow.add_edge("web_search", "format_context")

    # 5. Connect formatting output to answer generation and termination
    workflow.add_edge("format_context", "generate")
    workflow.add_edge("generate", END)

    # Compile executable graph
    return workflow.compile()


# Export compiled application instance
app = build_english_rag_graph()
