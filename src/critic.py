"""
Critic Agent

Evaluates whether a generated answer is actually grounded in the
retrieved document chunks, or whether the model hallucinated.
"""

from __future__ import annotations

import json
import re
from typing import List

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


SYSTEM_PROMPT = """You are a strict fact-checker.

Your job: decide whether a given answer is supported by the provided context passages.

Rules:
1. The answer is GROUNDED if every key claim can be traced to at least one passage.
2. The answer is NOT GROUNDED if it contains facts, numbers, or statements absent from the passages.
3. The phrase "I don't have enough information" is always considered grounded (it's honest).

Respond with a JSON object only — no prose, no markdown fences:
{
  "grounded": true | false,
  "confidence": 0.0-1.0,
  "reason": "One sentence explaining your verdict."
}"""


class CriticAgent:
    """LLM-powered critic that judges answer grounding."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: List[Document],
    ) -> dict:
        """
        Returns a dict:
          {
            "grounded":   bool,
            "confidence": float,
            "reason":     str
          }
        """
        context = "\n\n---\n\n".join(
            f"[Chunk {i+1}]:\n{c.page_content}"
            for i, c in enumerate(chunks)
        )

        user_msg = (
            f"Question: {question}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            f"Answer to evaluate:\n{answer}"
        )

        response = self.llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_msg),
        ])

        return self._parse(response.content)

    # ── Parsing ───────────────────────────────────────────────────────────────

    @staticmethod
    def _parse(raw: str) -> dict:
        """Robustly parse the LLM's JSON verdict."""
        # Strip accidental markdown fences
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

        try:
            data = json.loads(cleaned)
            return {
                "grounded":   bool(data.get("grounded", False)),
                "confidence": float(data.get("confidence", 0.5)),
                "reason":     str(data.get("reason", "No reason given.")),
            }
        except (json.JSONDecodeError, ValueError):
            # Fall back to keyword search if JSON is malformed
            lower = raw.lower()
            grounded = "true" in lower and "grounded" in lower
            return {
                "grounded":   grounded,
                "confidence": 0.5,
                "reason":     raw[:200],
            }
