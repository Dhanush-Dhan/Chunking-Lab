"""
Configuration for RAG Chunking Comparison Lab

All settings are fixed for fair comparison of chunking strategies.
Only the chunking algorithm changes between runs.
"""

# LLM & Embedding Configuration (FIXED - DO NOT CHANGE FOR COMPARISON)
EMBEDDING_MODEL = "models/embedding-001"  # Google Gemini Embedding
CHAT_MODEL = "claude-haiku-5-5-20251001"  # Anthropic Claude Haiku 5.5
VECTOR_DB = "pinecone"
TOP_K_CHUNKS = 3  # Retrieved chunks for RAG
TEMPERATURE = 0  # Deterministic answers

# Chunking Strategy Configuration
CHUNKING_STRATEGIES = {
    "Fixed-Size": {
        "chunk_size": 400,
        "overlap": 50,
    },
    "Recursive": {
        "chunk_size": 400,
        "separators": ["\n\n", "\n", ". ", " "],
    },
    "Semantic": {
        "threshold": 0.5,
        "embedding_model": EMBEDDING_MODEL,
    },
    "LLM-Based": {
        "model": CHAT_MODEL,
        "max_input_chars": 8000,  # First N chars sent to LLM
    },
    "Structure-Based": {
        "preserve_headings": True,
    }
}

# Answer Generation Prompt (FIXED - DO NOT CHANGE)
ANSWER_PROMPT = """You are answering questions about a single document. Use ONLY the context below. If the context does not contain the answer, say "Not found in the retrieved context." Quote numbers exactly as written.

Context:
{retrieved_chunks}

Question: {question}

Answer:"""

# LLM Chunking Prompt (Can be improved)
LLM_CHUNKING_PROMPT = """Split the document below into chunks for a retrieval system. Rules:
1. Each chunk must be self-contained: replace pronouns and vague references ("the second option", "it") with the specific names they refer to.
2. Keep each chunk to a single idea, 300-600 characters.
3. Keep section headings or dates with the text they apply to.
4. Remove repeated boilerplate such as signatures, disclaimers and quoted duplicates.
5. If a later statement updates or corrects an earlier one, write a chunk that states the latest value and notes what it replaced.
6. Do not invent facts. Copy numbers exactly.
Return a JSON array of strings and nothing else.

Document:
{document_text}"""

# UI Configuration
MAX_UPLOADED_FILES = 5
MAX_CHUNK_DISPLAY = 50  # Show first N chunks in inspector
MAX_PREVIEW_LENGTH = 200  # Truncate chunks in preview

# Evaluation Rubric (F7)
EVALUATION_RUBRIC = {
    "0": "Not relevant to question",
    "1": "Partially addresses question",
    "2": "Addresses question with gaps",
    "3": "Addresses question adequately",
    "4": "Addresses question well",
    "5": "Perfectly addresses question"
}

# Cost Tracking
COST_TRACKING = {
    "embedding_cost_per_1k": 0.00002,  # USD per 1K embeddings (approximate)
    "llm_cost_per_1k_input": 0.000075,  # USD per 1K input tokens (flash)
    "llm_cost_per_1k_output": 0.0003,   # USD per 1K output tokens (flash)
}

# Pinecone Configuration
PINECONE_DIMENSION = 768  # Gemini embedding dimension
PINECONE_METRIC = "cosine"
