import os
import time
import re
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness
from flashrank import Ranker, RerankRequest
from .state import AgentState
from .database import get_vectorstore

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/tmp")

def transform_query(state: AgentState):
    print("--- ROUTING & TRANSFORMING QUERY ---")
    query = state["query"]
    
    # 1. The LLM acts as a Router
    template = """You are a financial router. Analyze the question and extract the stock ticker (e.g., NVDA, AMD, INTC). 
    If the company is not specified, default to 'UNKNOWN'.
    Also provide 2 search query variations for an SEC filing.
    Return strictly as JSON: {{"ticker": "TICKER", "queries": ["q1", "q2"]}}
    Question: {question}"""
    
    chain = PromptTemplate.from_template(template) | llm | StrOutputParser()
    result_str = chain.invoke({"question": query})
    
    # 2. BULLETPROOF JSON PARSING: Hunt for the JSON block
    try:
        # Use regex to find everything between the first { and the last }
        match = re.search(r'\{.*\}', result_str, re.DOTALL)
        if match:
            clean_str = match.group(0)
            routing_data = json.loads(clean_str)
            ticker = routing_data.get("ticker", "UNKNOWN").upper()
            queries = routing_data.get("queries", [])
        else:
            raise ValueError("No brackets found in LLM response.")
            
    except Exception as e:
        print(f"WARNING: Router failed to parse JSON. Defaulting to UNKNOWN. Error: {e}")
        # Debug print to see what the LLM actually said
        print(f"RAW LLM OUTPUT WAS:\n{result_str}") 
        ticker = "UNKNOWN"
        queries = [query]
        
    return {
        "expanded_queries": queries + [query],
        "target_ticker": ticker
    }

def retrieve(state: AgentState):
    ticker = state["target_ticker"]
    print(f"--- RETRIEVING CONTEXT FOR: {ticker} ---")
    
    vectorstore = get_vectorstore()
    
    # METADATA FILTERING: Isolate the search space to the specific company
    search_kwargs = {"k": 15}
    if ticker != "UNKNOWN":
        search_kwargs["filter"] = {"ticker": ticker}
        
    vector_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    
    all_docs = []
    search_queries = state["expanded_queries"][:2] 
    for q in search_queries:
        all_docs.extend(vector_retriever.invoke(q))
    
    unique_docs = []
    seen = set()
    for d in all_docs:
        if d.page_content not in seen:
            unique_docs.append(d)
            seen.add(d.page_content)
    return {"context": unique_docs}

def rerank(state: AgentState):
    print("--- RERANKING CHUNKS ---")
    if not state["context"]:
        return {"reranked_context": []}
        
    passages = [{"id": i, "text": d.page_content, "meta": {"p": d.metadata.get("page", "Unknown")}} for i, d in enumerate(state["context"])]
    results = ranker.rerank(RerankRequest(query=state["query"], passages=passages))
    top_texts = [r["text"] for r in results[:5]]
    print(f"DEBUG: Best chunk on Page {results[0]['meta']['p']}")
    return {"reranked_context": top_texts}

def generate(state: AgentState):
    print("--- GENERATING ANSWER ---")
    if not state["reranked_context"]:
        return {"generation": "I cannot answer."}
        
    template = """Answer in a formal sentence based ONLY on context. If missing, say 'I cannot answer'.
    Context: {context} | Question: {question} | Answer:"""
    chain = PromptTemplate.from_template(template) | llm | StrOutputParser()
    gen = chain.invoke({"context": "\n\n".join(state["reranked_context"]), "question": state["query"]})
    return {"generation": gen}

def grade(state: AgentState):
    print("--- EVALUATING ANSWER ---")
    gen = state["generation"]
    ctx = state["reranked_context"]
    iters = state.get("iteration_count", 0)

    if "I cannot answer" in gen:
        return {"faithfulness_score": 1.0, "iteration_count": iters + 1}

    numbers = re.findall(r'\d[\d,]*\d|\d+\.\d+', gen)
    for num in numbers:
        clean_num = num.replace(",", "")
        if len(clean_num) >= 3 and clean_num not in ["2024", "2025", "2026", "2027", "2028"]:
            if any(clean_num in c.replace(",", "") for c in ctx):
                print(f"--- INFO: Fast-Pass Certified (Numeric Match: {num}) ---")
                return {"faithfulness_score": 1.0, "iteration_count": iters + 1}

    print("LOG: Fast-Pass uncertain. Falling back to RAGAS (15s buffer)...")
    time.sleep(15)
    data = {"question": [state["query"]], "contexts": [ctx], "answer": [gen]}
    try:
        res = evaluate(Dataset.from_dict(data), metrics=[faithfulness], llm=llm)
        score = res.get("faithfulness", 0.0)
    except Exception as e:
        print(f"WARNING: Evaluation error: {e}")
        score = 0.5 if iters < 2 else 0.0

    print(f"INFO: Faithfulness Score: {score}")
    return {"faithfulness_score": score, "iteration_count": iters + 1}