"""
Test suite for the Self-Healing RAG Pipeline.

Tests run without an OpenAI key by mocking LLM calls.
"""

import sys
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS OpenMP fix
import unittest
from unittest.mock import MagicMock, patch
from typing import List

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

# Make sure src/ is importable regardless of how tests are run
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vector_store import VectorStore
from src.critic import CriticAgent
from src.query_reformulator import QueryReformulator
from src.pipeline import SelfHealingRAG, build_graph, should_retry, RAGState


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_docs(texts: List[str]) -> List[Document]:
    return [Document(page_content=t, metadata={"source": "test"}) for t in texts]


def mock_llm_response(content: str) -> MagicMock:
    """Return a ChatOpenAI mock that always responds with `content`."""
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content=content)
    return llm


# ── VectorStore tests ──────────────────────────────────────────────────────────

class TestVectorStore(unittest.TestCase):

    def setUp(self):
        self.vs = VectorStore()

    def test_empty_search_returns_empty_list(self):
        results = self.vs.search("anything")
        self.assertEqual(results, [])

    def test_add_and_search(self):
        docs = make_docs([
            "The sky is blue.",
            "Cats are mammals.",
            "Python is a programming language.",
        ])
        self.vs.add_documents(docs)
        results = self.vs.search("programming language", k=1)
        self.assertEqual(len(results), 1)
        self.assertIn("Python", results[0].page_content)

    def test_len_increases_after_add(self):
        docs = make_docs(["one", "two", "three"])
        self.assertEqual(len(self.vs), 0)
        self.vs.add_documents(docs)
        self.assertEqual(len(self.vs), 3)

    def test_search_respects_k(self):
        docs = make_docs(["alpha", "beta", "gamma", "delta", "epsilon"])
        self.vs.add_documents(docs)
        results = self.vs.search("greek letters", k=2)
        self.assertLessEqual(len(results), 2)

    def test_clear_empties_store(self):
        self.vs.add_documents(make_docs(["hello"]))
        self.vs.clear()
        self.assertEqual(len(self.vs), 0)
        self.assertEqual(self.vs.search("hello"), [])

    def test_retrieval_score_attached(self):
        self.vs.add_documents(make_docs(["Quantum mechanics describes subatomic particles."]))
        results = self.vs.search("quantum physics")
        self.assertIn("retrieval_score", results[0].metadata)
        self.assertIsInstance(results[0].metadata["retrieval_score"], float)


# ── CriticAgent tests ──────────────────────────────────────────────────────────

class TestCriticAgent(unittest.TestCase):

    def _make_critic(self, json_response: str) -> CriticAgent:
        return CriticAgent(mock_llm_response(json_response))

    def test_grounded_true(self):
        critic = self._make_critic(
            '{"grounded": true, "confidence": 0.95, "reason": "All facts are in the context."}'
        )
        result = critic.evaluate("Q", "A", make_docs(["Some context."]))
        self.assertTrue(result["grounded"])
        self.assertAlmostEqual(result["confidence"], 0.95)

    def test_grounded_false(self):
        critic = self._make_critic(
            '{"grounded": false, "confidence": 0.8, "reason": "The answer contains facts not in context."}'
        )
        result = critic.evaluate("Q", "A", make_docs(["Some context."]))
        self.assertFalse(result["grounded"])

    def test_malformed_json_fallback(self):
        # Should not raise; should return a sensible default
        critic = self._make_critic("I cannot determine if this is grounded or true.")
        result = critic.evaluate("Q", "A", make_docs(["context"]))
        self.assertIn("grounded", result)
        self.assertIn("confidence", result)
        self.assertIn("reason", result)

    def test_markdown_fences_stripped(self):
        critic = self._make_critic(
            '```json\n{"grounded": true, "confidence": 0.9, "reason": "OK"}\n```'
        )
        result = critic.evaluate("Q", "A", make_docs(["context"]))
        self.assertTrue(result["grounded"])


# ── QueryReformulator tests ────────────────────────────────────────────────────

class TestQueryReformulator(unittest.TestCase):

    def test_returns_new_query_string(self):
        ref = QueryReformulator(mock_llm_response("machine learning algorithms overview"))
        new_q = ref.reformulate("What is ML?", "ML is...", "Answer not grounded.")
        self.assertEqual(new_q, "machine learning algorithms overview")

    def test_strips_quotes(self):
        ref = QueryReformulator(mock_llm_response('"machine learning basics"'))
        new_q = ref.reformulate("What is ML?", "ML is...", "Hallucinated.")
        self.assertEqual(new_q, "machine learning basics")

    def test_falls_back_to_original_on_empty_response(self):
        ref = QueryReformulator(mock_llm_response("   "))
        new_q = ref.reformulate("What is ML?", "ML is...", "Hallucinated.")
        self.assertEqual(new_q, "What is ML?")


# ── Routing logic tests ────────────────────────────────────────────────────────

class TestRouting(unittest.TestCase):

    def _state(self, grounded: bool, retry_count: int) -> RAGState:
        return RAGState(
            question="Q",
            retrieved_chunks=[],
            answer="A",
            critique={"grounded": grounded, "confidence": 0.9, "reason": "test"},
            retry_count=retry_count,
            reformulated_query=None,
            final_answer="",
            status="running",
        )

    def test_accept_when_grounded(self):
        self.assertEqual(should_retry(self._state(True, 0)), "accept")

    def test_retry_when_not_grounded_and_under_limit(self):
        self.assertEqual(should_retry(self._state(False, 0)), "retry")
        self.assertEqual(should_retry(self._state(False, 1)), "retry")

    def test_give_up_when_max_retries_reached(self):
        self.assertEqual(should_retry(self._state(False, 2)), "give_up")


# ── Integration test (mocked LLM) ──────────────────────────────────────────────

class TestPipelineIntegration(unittest.TestCase):
    """End-to-end graph test with mocked LLM calls."""

    def _rag_with_mocks(self, generate_reply: str, critique_reply: str):
        """Build a SelfHealingRAG where LLM responses are fully controlled."""
        rag = SelfHealingRAG.__new__(SelfHealingRAG)
        rag.vector_store = VectorStore()
        rag.vector_store.add_documents(make_docs([
            "The Eiffel Tower is located in Paris, France.",
            "Paris is the capital city of France.",
        ]))

        llm = MagicMock()

        def smart_invoke(messages):
            # Critic prompt contains "fact-checker" in system message
            system_content = messages[0].content if messages else ""
            if "fact-checker" in system_content:
                return AIMessage(content=critique_reply)
            elif "search-query optimizer" in system_content:
                return AIMessage(content="eiffel tower location france")
            else:
                return AIMessage(content=generate_reply)

        llm.invoke.side_effect = smart_invoke

        from src.critic import CriticAgent
        from src.query_reformulator import QueryReformulator
        from src.pipeline import build_graph

        rag.llm = llm
        rag.critic = CriticAgent(llm)
        rag.reformulator = QueryReformulator(llm)
        rag.graph = build_graph(rag.vector_store, llm, rag.critic, rag.reformulator)
        return rag

    def test_successful_grounded_answer(self):
        critique_json = '{"grounded": true, "confidence": 0.95, "reason": "All claims verified."}'
        rag = self._rag_with_mocks(
            generate_reply="The Eiffel Tower is in Paris, France.",
            critique_reply=critique_json,
        )
        result = rag.query("Where is the Eiffel Tower?")
        self.assertEqual(result["status"], "success")
        self.assertIn("Eiffel", result["answer"])
        self.assertEqual(result["retries"], 0)

    def test_gave_up_after_max_retries(self):
        critique_json = '{"grounded": false, "confidence": 0.9, "reason": "Hallucinated facts."}'
        rag = self._rag_with_mocks(
            generate_reply="The Eiffel Tower is on the moon.",
            critique_reply=critique_json,
        )
        result = rag.query("Where is the Eiffel Tower?")
        self.assertEqual(result["status"], "gave_up")
        self.assertIn("don't have enough information", result["answer"])

    def test_result_keys_present(self):
        critique_json = '{"grounded": true, "confidence": 0.8, "reason": "OK."}'
        rag = self._rag_with_mocks("Paris.", critique_json)
        result = rag.query("Capital of France?")
        for key in ("question", "answer", "status", "retries", "last_critique"):
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
