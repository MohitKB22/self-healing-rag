"""
Query Reformulator

When the critic rejects an answer, this component rewrites the original
question to try to surface better evidence from the vector store.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


SYSTEM_PROMPT = """You are a search-query optimizer.

You will be given:
- An original question
- An answer that was rejected because it wasn't grounded in the retrieved context
- The reason it was rejected

Your task: rewrite the original question as a new search query that is more
likely to retrieve relevant evidence. The new query should:
- Use different vocabulary / synonyms
- Be more specific or focus on a sub-aspect of the question
- Avoid the gap identified in the rejection reason

Return ONLY the new query string. No explanations, no numbering, no quotes."""


class QueryReformulator:
    """Rewrites a query when the previous retrieval didn't yield grounded results."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def reformulate(self, original: str, failed_answer: str, reason: str) -> str:
        """Return a new search query string."""
        user_msg = (
            f"Original question: {original}\n\n"
            f"Rejected answer: {failed_answer}\n\n"
            f"Rejection reason: {reason}\n\n"
            "New search query:"
        )

        response = self.llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_msg),
        ])

        # Clean up: sometimes the model adds quotes or leading/trailing whitespace
        new_query = response.content.strip().strip('"').strip("'")
        return new_query if new_query else original
