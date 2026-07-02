"""
All settings for the RAG pipeline in one place.
"""

OLLAMA_BASE_URL = "http://10.22.39.192:11434"

# qwen2.5vl works for embeddings (Ollama's /api/embed endpoint works with
# any model), but it's not an embedding-specialized model, so retrieval
# quality will be mediocre. For much better results, run:
#     ollama pull nomic-embed-text
# on the remote machine, then change EMBEDDING_MODEL below to
# "nomic-embed-text". No other code changes needed.
EMBEDDING_MODEL = "qwen2.5vl:latest"
GENERATION_MODEL = "qwen2.5vl:latest"

DOCUMENTS_DIR = "documents"
INDEX_PATH = "vector_index.json"

# --- Chunking ---
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 100      # overlap between consecutive chunks, so context isn't cut mid-thought

# --- Retrieval ---
TOP_K = 3                  # how many chunks to retrieve per query

# --- Generation ---
REQUEST_TIMEOUT = 120         # seconds - local inference on CPU/modest GPU can be slow
