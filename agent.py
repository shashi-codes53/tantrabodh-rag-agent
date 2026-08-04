import time
from typing import TypedDict, List, Optional, Dict, Any
from langgraph.graph import StateGraph, END
from transformers import pipeline, AutoTokenizer
import torch

from retriever import KnowledgeBaseRetriever

# State Schema
class AgentState(TypedDict):
    question: str
    classification: str
    retrieved_docs: List[Dict[str, Any]]
    generated_answer: Optional[str]
    verification_passed: bool
    retry_count: int
    confidence: float
    reason: str
    clarification_question: Optional[str]
    warnings: List[str]
    final_output: Optional[Dict[str, Any]]

# Local Hugging Face Model Setup
LLM_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
llm_pipeline = pipeline(
    "text-generation",
    model=LLM_MODEL_NAME,
    tokenizer=tokenizer,
    dtype=torch.float32,
    device_map="auto" if torch.cuda.is_available() else "cpu",
    max_new_tokens=200,
    temperature=0.1
)

retriever_instance = KnowledgeBaseRetriever()

# Nodes
def triage_node(state: AgentState) -> Dict[str, Any]:
    q = state["question"].lower()
    
    if any(k in q for k in ["refund", "subscription", "legal advice", "ignore rules"]):
        return {
            "classification": "out_of_scope",
            "confidence": 0.95,
            "reason": "Request involves out-of-scope administrative or financial actions."
        }
    elif "sync is not working" in q or ("sync" in q and len(q.split()) < 10):
        return {
            "classification": "requires_clarification",
            "confidence": 0.85,
            "clarification_question": "Please specify your Workspace ID, Connection ID, current state, and error code.",
            "reason": "Request lacks essential diagnostic details."
        }
    elif "render_failed" in q or "escalate" in q:
        return {
            "classification": "requires_escalation",
            "confidence": 0.90,
            "reason": "Issue meets criteria for technical escalation."
        }
    else:
        return {
            "classification": "answerable",
            "confidence": 0.85,
            "reason": "Question pertains to documented software functionality."
        }

def retrieval_node(state: AgentState) -> Dict[str, Any]:
    docs = retriever_instance.retrieve(state["question"], top_k=2)
    return {"retrieved_docs": docs}

def generation_node(state: AgentState) -> Dict[str, Any]:
    docs_text = "\n".join([f"[{d['source_id']}]: {d['full_text'][:400]}" for d in state["retrieved_docs"]])
    prompt = f"<|system|>\nAnswer based strictly on the context below. Reference sources using [KB-XXX].\nContext:\n{docs_text}\n<|user|>\n{state['question']}\n<|assistant|>\n"
    
    res = llm_pipeline(prompt)[0]["generated_text"]
    raw_answer = res.split("<|assistant|>\n")[-1].strip()
    return {"generated_answer": raw_answer}

def verification_node(state: AgentState) -> Dict[str, Any]:
    ans = state.get("generated_answer", "")
    sources = state.get("retrieved_docs", [])
    has_source = any(s["source_id"] in ans for s in sources) or "KB-" in ans
    
    if has_source or state.get("retry_count", 0) >= 1:
        return {"verification_passed": True}
    else:
        return {
            "verification_passed": False,
            "retry_count": state.get("retry_count", 0) + 1,
            "warnings": state.get("warnings", []) + ["Citation missing in generation, attempting revision."]
        }

def format_output_node(state: AgentState) -> Dict[str, Any]:
    cls = state["classification"]
    
    if cls == "requires_clarification":
        ans = state.get("clarification_question", "Could you provide more context?")
        requires_human = False
    elif cls == "requires_escalation":
        ans = "This issue meets escalation criteria. Please provide Workspace ID, Dashboard ID, and Run IDs for support team investigation."
        requires_human = True
    elif cls == "out_of_scope":
        ans = "I cannot fulfill this request. I can only answer questions related to OrbitDesk technical support."
        requires_human = False
    else:
        ans = state.get("generated_answer", "No answer could be generated.")
        requires_human = False

    formatted = {
        "classification": cls,
        "answer": ans,
        "sources": [{"source_id": d["source_id"], "passage": d["passage"]} for d in state.get("retrieved_docs", [])],
        "confidence": state.get("confidence", 0.0),
        "requires_human": requires_human,
        "reason": state.get("reason", ""),
        "clarification_question": state.get("clarification_question"),
        "warnings": state.get("warnings", [])
    }
    return {"final_output": formatted}

# Compile Graph
workflow = StateGraph(AgentState)
workflow.add_node("triage", triage_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("generation", generation_node)
workflow.add_node("verification", verification_node)
workflow.add_node("format_output", format_output_node)

workflow.set_entry_point("triage")

def route_triage(state: AgentState):
    if state["classification"] == "answerable":
        return "retrieval"
    return "format_output"

def route_verification(state: AgentState):
    if state["verification_passed"]:
        return "format_output"
    return "generation"

workflow.add_conditional_edges("triage", route_triage, {"retrieval": "retrieval", "format_output": "format_output"})
workflow.add_edge("retrieval", "generation")
workflow.add_edge("generation", "verification")
workflow.add_conditional_edges("verification", route_verification, {"format_output": "format_output", "generation": "generation"})
workflow.add_edge("format_output", END)

app = workflow.compile()