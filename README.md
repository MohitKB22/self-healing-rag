# Self-Healing RAG Pipeline

A Retrieval-Augmented Generation system that doesn't just retrieve-and-generate —
it **critiques its own output and retries** using [LangGraph](https://github.com/langchain-ai/langgraph).

---

## How it works

```
User Question
      │
      ▼
┌─────────────┐
│   Retrieve  │  ←──────────────────────────────────┐
│  (FAISS +   │                                     │
│  MiniLM)    │                                     │
└──────┬──────┘                                     │
       │                                            │
       ▼                                            │
┌─────────────┐                                     │
│  Generate   │  LLM answers using retrieved chunks │
└──────┬──────┘                                     │
       │                                            │
       ▼                                       (retry loop)
┌─────────────┐                                     │
│   Critique  │  "Is this answer grounded,          │
│   Agent     │   or did the model hallucinate?"    │
└──────┬──────┘                                     │
       │                                            │
    grounded?                                       │
    ┌────┴────┐                                     │
   Yes       No                                     │
    │         │                                     │
    │    retries < MAX?──Yes──► Reformulate ────────┘
    │         │
    │        No
    │         │
    ▼         ▼
 Final     "I don't have
 Answer    enough info"
```

The cycle is built as a **stateful LangGraph workflow** — not a simple linear chain.


## Quick start

```bash
# 1. Clone / unzip the project
cd self_healing_rag

# 2. Install dependencies
# IMPORTANT: use the same Python you will run the project with.
# If you have multiple versions (Anaconda, Homebrew, system…) use the full path:
/usr/local/bin/python3 -m pip install -r requirements.txt
# or, if using conda:
conda activate <your_env> && pip install -r requirements.txt

# 3. Add your OpenAI key
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...

# 4. Run the demo
python demo.py

# 5. Run the test suite (no API key needed — all LLM calls are mocked)
python -m pytest tests/ -v
```


## Project layout

```
self_healing_rag/
├── src/
│   ├── __init__.py
│   ├── pipeline.py          # LangGraph graph + SelfHealingRAG class
│   ├── vector_store.py      # FAISS + sentence-transformers
│   ├── critic.py            # Hallucination-detection agent
│   └── query_reformulator.py# Query rewriting on failure
├── data/
│   └── sample_docs.py       # Built-in knowledge base for demo/tests
├── tests/
│   └── test_pipeline.py     # Full test suite (mocked LLM)
├── demo.py                  # Interactive CLI demo
├── requirements.txt
└── .env.example
```


## Using the library

```python
from langchain_core.documents import Document
from src.pipeline import SelfHealingRAG

# Build the RAG with your documents
rag = SelfHealingRAG(
    documents=[
        Document(page_content="Python was created by Guido van Rossum in 1991."),
        Document(page_content="LangChain is a framework for building LLM applications."),
    ]
)

result = rag.query("Who created Python?")
print(result["answer"])   # Python was created by Guido van Rossum.
print(result["status"])   # success
print(result["retries"])  # 0
```

The `query()` method returns:

| Key | Type | Description |
|-----|------|-------------|
| `question` | str | The original question |
| `answer` | str | Final answer (or graceful refusal) |
| `status` | str | `"success"` or `"gave_up"` |
| `retries` | int | Number of retrieval retries |
| `last_critique` | dict | `grounded`, `confidence`, `reason` from critic |


## Running tests

```bash
python -m pytest tests/ -v
```

All tests mock the LLM so they run instantly with no API key.


## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Your OpenAI key (required for live runs) |
| `MAX_RETRIES` in `pipeline.py` | `2` | Max retrieval retries before giving up |
| `k` in `VectorStore.search()` | `4` | Chunks retrieved per query |
| `model` in `SelfHealingRAG()` | `gpt-3.5-turbo` | LLM model name |
