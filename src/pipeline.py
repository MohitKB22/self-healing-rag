"""
Self-Healing RAG Pipeline

A retrieval-augmented generation system that critiques its own output
and retries with reformulated queries when hallucinations are detected.
"""

import os
from typing import TypedDict, List, Optional
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from .vector_store import VectorStore
from .critic import CriticAgent
from .query_reformulator import QueryReformulator

# langchain_openai is optional at import time — error surfaces only on use
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None  # type: ignore

load_dotenv()


# ── State definition ──────────────────────────────────────────────────────────

class RAGState(TypedDict):
    question: str
    retrieved_chunks: List[Document]
    answer: str
    critique: dict          # {"grounded": bool, "reason": str, "confidence": float}
    retry_count: int
    reformulated_query: Optional[str]
    final_answer: str
    status: str             # "running" | "success" | "gave_up"


MAX_RETRIES = 2


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_llm_call(llm, messages):
    """
    Invoke the LLM and return its response text.
    Converts auth/quota errors into readable messages instead of crashing.
    """
    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as exc:
        err = str(exc)
        if "401" in err or "invalid_api_key" in err or "AuthenticationError" in err:
            raise RuntimeError(
                "\n\nOpenAI API key is missing or invalid.\n"
                "Steps to fix:\n"
                "  1. Open the file .env in the project folder\n"
                "  2. Replace the placeholder with your real key:\n"
                "       OPENAI_API_KEY=sk-...your-key-here...\n"
                "  3. Save the file and run demo.py again\n"
                "Get a key at: https://platform.openai.com/account/api-keys\n"
            ) from None
        if "429" in err or "RateLimitError" in err:
            raise RuntimeError(
                "\n\nOpenAI rate limit hit — you have no credits or hit your quota.\n"
                "Check your usage at: https://platform.openai.com/usage\n"
            ) from None
        raise


# ── Node functions ─────────────────────────────────────────────────────────────

def retrieve(state: RAGState, vector_store: VectorStore) -> RAGState:
    """Pull the most relevant chunks from the vector store."""
    query = state.get("reformulated_query") or state["question"]
    chunks = vector_store.search(query, k=4)
    return {**state, "retrieved_chunks": chunks}


def generate(state: RAGState, llm) -> RAGState:
    """Produce an answer grounded in the retrieved chunks."""
    context = "\n\n---\n\n".join(c.page_content for c in state["retrieved_chunks"])
    question = state["question"]

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY the "
        "context below. If the context doesn't contain enough information, say "
        "\"I don't have enough information to answer this.\" Do NOT invent facts."
    )
    user_prompt = "Context:\n" + context + "\n\nQuestion: " + question

    content = _safe_llm_call(llm, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])
    return {**state, "answer": content}


def critique(state: RAGState, critic: CriticAgent) -> RAGState:
    """Ask the critic agent whether the answer is grounded in the chunks."""
    result = critic.evaluate(
        question=state["question"],
        answer=state["answer"],
        chunks=state["retrieved_chunks"],
    )
    return {**state, "critique": result}


def reformulate(state: RAGState, reformulator: QueryReformulator) -> RAGState:
    """Rewrite the query to try to fetch better evidence."""
    new_query = reformulator.reformulate(
        original=state["question"],
        failed_answer=state["answer"],
        reason=state["critique"]["reason"],
    )
    return {
        **state,
        "reformulated_query": new_query,
        "retry_count": state["retry_count"] + 1,
    }


def finalize_success(state: RAGState) -> RAGState:
    return {**state, "final_answer": state["answer"], "status": "success"}


def finalize_gave_up(state: RAGState) -> RAGState:
    return {
        **state,
        "final_answer": "I don't have enough information to answer this reliably.",
        "status": "gave_up",
    }


# ── Routing logic ──────────────────────────────────────────────────────────────

def should_retry(state: RAGState) -> str:
    """Decide whether to retry, accept, or give up."""
    if state["critique"]["grounded"]:
        return "accept"
    if state["retry_count"] >= MAX_RETRIES:
        return "give_up"
    return "retry"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(vector_store: VectorStore, llm,
                critic: CriticAgent, reformulator: QueryReformulator):
    """Assemble the stateful, cyclical LangGraph workflow."""

    graph = StateGraph(RAGState)

    graph.add_node("retrieve",         lambda s: retrieve(s, vector_store))
    graph.add_node("generate",         lambda s: generate(s, llm))
    graph.add_node("critique",         lambda s: critique(s, critic))
    graph.add_node("reformulate",      lambda s: reformulate(s, reformulator))
    graph.add_node("finalize_success", finalize_success)
    graph.add_node("finalize_gave_up", finalize_gave_up)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "critique")

    graph.add_conditional_edges(
        "critique",
        should_retry,
        {
            "accept":  "finalize_success",
            "retry":   "reformulate",
            "give_up": "finalize_gave_up",
        },
    )

    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("finalize_success", END)
    graph.add_edge("finalize_gave_up", END)

    return graph.compile()


# ── Public entry point ─────────────────────────────────────────────────────────

class SelfHealingRAG:
    """High-level interface for the self-healing RAG pipeline."""

    def __init__(
        self,
        documents: Optional[List[Document]] = None,
        openai_api_key: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
    ):
        # Fix macOS OpenMP crash when PyTorch and FAISS both link libomp
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

        if ChatOpenAI is None:
            lines = [
                "langchain-openai is not installed in this Python environment.",
                "Fix: /usr/local/bin/python3 -m pip install langchain-openai",
                "(Use the same Python binary you run this project with.)",
            ]
            raise ImportError("\n".join(lines))

        api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            lines = [
                "",
                "OPENAI_API_KEY is not set.",
                "Steps to fix:",
                "  1. Open .env in the project folder",
                "  2. Set:  OPENAI_API_KEY=sk-...your-key-here...",
                "  3. Save and re-run demo.py",
                "Get a key at: https://platform.openai.com/account/api-keys",
                "",
            ]
            raise ValueError("\n".join(lines))

        self.llm = ChatOpenAI(model=model, temperature=0.2, api_key=api_key)
        self.vector_store = VectorStore()
        self.critic = CriticAgent(self.llm)
        self.reformulator = QueryReformulator(self.llm)
        self.graph = build_graph(
            self.vector_store, self.llm, self.critic, self.reformulator
        )

        if documents:
            self.vector_store.add_documents(documents)

    def add_documents(self, documents: List[Document]) -> None:
        self.vector_store.add_documents(documents)

    def query(self, question: str) -> dict:
        initial_state: RAGState = {
            "question": question,
            "retrieved_chunks": [],
            "answer": "",
            "critique": {},
            "retry_count": 0,
            "reformulated_query": None,
            "final_answer": "",
            "status": "running",
        }
        result = self.graph.invoke(initial_state)
        return {
            "question":      result["question"],
            "answer":        result["final_answer"],
            "status":        result["status"],
            "retries":       result["retry_count"],
            "last_critique": result.get("critique", {}),
        }
