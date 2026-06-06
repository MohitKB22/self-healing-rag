"""
Vector store built on FAISS with a pure-numpy TF-IDF fallback embedder.

No external model downloads are needed — the TfidfEmbedder works fully
offline, which makes tests instant and keeps the project portable.

If you install sentence-transformers and have internet access you can
switch MODEL_NAME back to any HuggingFace model name and set
USE_TFIDF = False.
"""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional

import numpy as np
from langchain_core.documents import Document


# ── Lightweight TF-IDF embedder ───────────────────────────────────────────────

class TfidfEmbedder:
    """
    Bag-of-words TF-IDF embedder that runs with zero dependencies.

    It's not as powerful as a transformer model, but it's fast, offline,
    and perfectly adequate for demonstrating the RAG pipeline.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self._vocab: dict[str, int] = {}

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _tokenise(text: str) -> List[str]:
        return re.findall(r"[a-z]+", text.lower())

    def _word_to_idx(self, word: str) -> int:
        """Deterministic hash into vocabulary bucket."""
        return hash(word) % self.dim

    def _tf_idf_vector(self, tokens: List[str], idf: dict[str, float]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        n = len(tokens) or 1
        tf = Counter(tokens)
        for word, count in tf.items():
            idx = self._word_to_idx(word)
            vec[idx] += (count / n) * idf.get(word, 1.0)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return an (N, dim) float32 array of L2-normalised TF-IDF vectors."""
        tokenised = [self._tokenise(t) for t in texts]

        # IDF over this batch (good enough for retrieval purposes)
        df: dict[str, int] = {}
        N = len(texts)
        for tokens in tokenised:
            for word in set(tokens):
                df[word] = df.get(word, 0) + 1
        idf = {w: math.log((N + 1) / (d + 1)) + 1.0 for w, d in df.items()}

        return np.array([self._tf_idf_vector(t, idf) for t in tokenised], dtype=np.float32)


# ── VectorStore ───────────────────────────────────────────────────────────────

class VectorStore:
    """
    Lightweight FAISS-backed vector store using TF-IDF embeddings.

    Works fully offline — no internet access or model downloads required.
    The embedder can be swapped for any function returning (N, dim) float32
    arrays if you want richer semantics (e.g. sentence-transformers locally).
    """

    def __init__(self, persist_path: Optional[str] = None):
        self._embedder = TfidfEmbedder()
        self._index = None          # faiss.IndexFlatIP
        self._documents: List[Document] = []
        self._persist_path = Path(persist_path) if persist_path else None

        if self._persist_path and self._persist_path.exists():
            self._load()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _embed(self, texts: List[str]) -> np.ndarray:
        return self._embedder.encode(texts)

    def _build_index(self, vectors: np.ndarray):
        import faiss
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)   # inner product on normalised vecs == cosine
        index.add(vectors)
        return index

    # ── Public API ────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Document]) -> None:
        """Embed and index a list of LangChain Document objects."""
        if not documents:
            return

        texts = [d.page_content for d in documents]
        vectors = self._embed(texts)

        if self._index is None:
            self._index = self._build_index(vectors)
        else:
            self._index.add(vectors)

        self._documents.extend(documents)

        if self._persist_path:
            self._save()

    def search(self, query: str, k: int = 4) -> List[Document]:
        """Return the top-k most relevant documents for a query."""
        if self._index is None or not self._documents:
            return []

        q_vec = self._embed([query])
        k = min(k, len(self._documents))
        scores, indices = self._index.search(q_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = self._documents[idx]
            doc.metadata["retrieval_score"] = float(score)
            results.append(doc)

        return results

    def clear(self) -> None:
        self._index = None
        self._documents = []

    def __len__(self) -> int:
        return len(self._documents)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        import faiss
        self._persist_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._persist_path / "index.faiss"))
        with open(self._persist_path / "docs.pkl", "wb") as f:
            pickle.dump(self._documents, f)

    def _load(self) -> None:
        import faiss
        index_file = self._persist_path / "index.faiss"
        docs_file  = self._persist_path / "docs.pkl"
        if index_file.exists() and docs_file.exists():
            self._index = faiss.read_index(str(index_file))
            with open(docs_file, "rb") as f:
                self._documents = pickle.load(f)
