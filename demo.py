"""
demo.py — Interactive demo of the Self-Healing RAG Pipeline

Run with:
    OPENAI_API_KEY=sk-... python demo.py

Or put your key in the .env file:
    echo "OPENAI_API_KEY=sk-...your-key..." > .env
    python demo.py
"""

import os
import sys
import textwrap

# Must be set BEFORE importing faiss or torch to fix the macOS OpenMP crash:
#   OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.pipeline import SelfHealingRAG
except ImportError as exc:
    if "langchain_openai" in str(exc):
        print("\n[ERROR] langchain-openai is not installed.")
        print("Fix:    /usr/local/bin/python3 -m pip install langchain-openai\n")
        sys.exit(1)
    raise

from data.sample_docs import SAMPLE_DOCS


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║          Self-Healing RAG Pipeline  —  Live Demo             ║
║                                                              ║
║  This system retrieves context, generates an answer, then    ║
║  uses a critic agent to check for hallucinations.            ║
║  If grounding fails it reformulates the query and retries.   ║
╚══════════════════════════════════════════════════════════════╝
"""

DEMO_QUESTIONS = [
    "How does photosynthesis work?",
    "What is quantum computing?",
    "Who created Python and when?",
    "How large is the Amazon rainforest?",
    "What is the capital of Mars?",
    "What were the Roman Empire's boundaries?",
]


def pretty_result(result):
    icons = {"success": "✅", "gave_up": "⚠️ "}
    icon = icons.get(result["status"], "❓")
    sep = "─" * 65

    print("\n" + sep)
    print("Q: " + result["question"])
    print("\nA: " + textwrap.fill(result["answer"], 63))
    print("\n" + icon + " Status  : " + result["status"])
    print("   Retries : " + str(result["retries"]))

    c = result.get("last_critique", {})
    if c:
        grounded = "Yes" if c.get("grounded") else "No"
        conf = c.get("confidence", 0)
        print("   Critic  : grounded=" + grounded + "  conf=" + "{:.0%}".format(conf))
        print("   Reason  : " + str(c.get("reason", "")))


def check_api_key():
    """Load .env and verify a key exists before touching the LLM."""
    from dotenv import load_dotenv
    load_dotenv()

    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        print("""
╔══════════════════════════════════════════════════════════════╗
║                  API KEY NOT SET                             ║
╠══════════════════════════════════════════════════════════════╣
║  The demo needs an OpenAI API key to call the LLM.           ║
║                                                              ║
║  Quick fix — run this once in your terminal:                 ║
║                                                              ║
║    echo "OPENAI_API_KEY=sk-...your-key..." > .env            ║
║                                                              ║
║  Then run the demo again:                                    ║
║    /usr/local/bin/python3 demo.py                            ║
║                                                              ║
║  Get a key at: https://platform.openai.com/account/api-keys  ║
╚══════════════════════════════════════════════════════════════╝
""")
        sys.exit(1)
    return key


def main():
    print(BANNER)

    api_key = check_api_key()

    print("📚 Loading knowledge base ...")
    try:
        rag = SelfHealingRAG(documents=SAMPLE_DOCS, openai_api_key=api_key)
    except (ValueError, RuntimeError) as exc:
        print("\n[ERROR] " + str(exc))
        sys.exit(1)

    print("   " + str(len(SAMPLE_DOCS)) + " documents indexed.\n")

    for question in DEMO_QUESTIONS:
        try:
            result = rag.query(question)
            pretty_result(result)
        except RuntimeError as exc:
            print("\n[ERROR] " + str(exc))
            sys.exit(1)

    print("\n" + "─" * 65)
    print("\n💬 Interactive mode — type a question or 'quit' to exit.\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        try:
            result = rag.query(q)
            pretty_result(result)
        except RuntimeError as exc:
            print("\n[ERROR] " + str(exc))
            break

    print("\nGoodbye!\n")


if __name__ == "__main__":
    main()
