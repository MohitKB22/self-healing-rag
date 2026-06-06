"""
Sample knowledge base used for demo and tests.
No external data sources required.
"""

from langchain_core.documents import Document


SAMPLE_DOCS = [
    Document(
        page_content=(
            "The water cycle, also known as the hydrological cycle, describes the continuous "
            "movement of water on, above and below the surface of the Earth. Water evaporates "
            "from oceans and lakes, rises as water vapor, condenses into clouds, and falls "
            "back to Earth as precipitation (rain or snow)."
        ),
        metadata={"source": "science_textbook", "topic": "water cycle"},
    ),
    Document(
        page_content=(
            "Photosynthesis is the process by which plants use sunlight, water, and carbon "
            "dioxide to produce oxygen and energy in the form of glucose. The chlorophyll "
            "in plant leaves absorbs sunlight, which powers the conversion of CO2 and H2O "
            "into C6H12O6 (glucose) and O2."
        ),
        metadata={"source": "science_textbook", "topic": "photosynthesis"},
    ),
    Document(
        page_content=(
            "The Python programming language was created by Guido van Rossum and first "
            "released in 1991. Python emphasizes code readability and uses significant "
            "indentation. It supports multiple programming paradigms, including structured, "
            "object-oriented and functional programming."
        ),
        metadata={"source": "tech_encyclopedia", "topic": "python"},
    ),
    Document(
        page_content=(
            "Machine learning is a subset of artificial intelligence that enables systems "
            "to learn and improve from experience without being explicitly programmed. "
            "It focuses on developing computer programs that can access data and use it "
            "to learn for themselves. Common algorithms include linear regression, "
            "decision trees, and neural networks."
        ),
        metadata={"source": "ai_glossary", "topic": "machine learning"},
    ),
    Document(
        page_content=(
            "The Roman Empire was one of the largest empires in ancient history. At its "
            "height around 117 AD under Emperor Trajan, the empire covered approximately "
            "5 million square kilometers. The city of Rome served as the capital, and Latin "
            "was the official language."
        ),
        metadata={"source": "history_textbook", "topic": "roman empire"},
    ),
    Document(
        page_content=(
            "Quantum computing uses quantum mechanical phenomena such as superposition and "
            "entanglement to perform computations. Unlike classical bits that are either 0 "
            "or 1, quantum bits (qubits) can exist in both states simultaneously. This "
            "parallelism allows quantum computers to solve certain problems exponentially "
            "faster than classical computers."
        ),
        metadata={"source": "tech_encyclopedia", "topic": "quantum computing"},
    ),
    Document(
        page_content=(
            "The Amazon rainforest covers approximately 5.5 million square kilometres and "
            "represents over half of the planet's remaining rainforests. It is home to an "
            "estimated 390 billion individual trees and around 16,000 species. The Amazon "
            "plays a crucial role in regulating the Earth's climate and oxygen levels."
        ),
        metadata={"source": "geography_textbook", "topic": "amazon rainforest"},
    ),
    Document(
        page_content=(
            "Neural networks are computing systems inspired by the biological neural networks "
            "that constitute animal brains. They consist of layers of interconnected nodes "
            "or 'neurons' that process information using connectionist approaches to computation. "
            "Deep learning refers to neural networks with many layers (deep architectures)."
        ),
        metadata={"source": "ai_glossary", "topic": "neural networks"},
    ),
]
