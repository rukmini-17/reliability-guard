from langgraph.graph import StateGraph, END
from .state import AgentState
from .nodes import transform_query, retrieve, rerank, generate, grade

def decide_next_step(state: AgentState):
    # If the score is high enough, or we've tried 3 times, finish.
    if state["faithfulness_score"] >= 0.8 or state["iteration_count"] >= 3:
        return "finalize"
    return "transform_query"

def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("transform_query", transform_query)
    workflow.add_node("retriever", retrieve)
    workflow.add_node("reranker", rerank)
    workflow.add_node("generator", generate)
    workflow.add_node("grader", grade)

    workflow.set_entry_point("transform_query")
    workflow.add_edge("transform_query", "retriever")
    workflow.add_edge("retriever", "reranker")
    workflow.add_edge("reranker", "generator")
    workflow.add_edge("generator", "grader")

    workflow.add_conditional_edges(
        "grader",
        decide_next_step,
        {"transform_query": "transform_query", "finalize": END}
    )
    
    return workflow.compile()