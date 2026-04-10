from typing import TypedDict, List

class AgentState(TypedDict):
    query: str
    expanded_queries: List[str]
    target_ticker: str  # NEW: Used for Metadata Filtering
    context: List[any]
    reranked_context: List[str]
    generation: str
    faithfulness_score: float
    iteration_count: int