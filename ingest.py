"""
Ingestion pipeline: read every .txt file in documents/, chunk it, embed
each chunk via Ollama, and save the resulting vector index to disk.

Run:
    python ingest.py
"""

import glob
import os
import config
import ollama_client
from chunking import chunk_file
from vector_store import VectorStore


def main():
    print(f"Checking connection to Ollama at {config.OLLAMA_BASE_URL} ...")
    if not ollama_client.check_connection():
        print(f"ERROR: could not reach Ollama at {config.OLLAMA_BASE_URL}")
        print("Make sure Ollama is running on that machine and reachable from here.")
        return

    available = ollama_client.list_models()
    print(f"Connected. Available models: {available}")
    if config.EMBEDDING_MODEL not in available:
        print(f"WARNING: '{config.EMBEDDING_MODEL}' not found in available models - "
              f"the embed request will likely fail.")

    paths = sorted(glob.glob(os.path.join(config.DOCUMENTS_DIR, "*.txt")))
    if not paths:
        print(f"No .txt files found in {config.DOCUMENTS_DIR}/ - add some documents first.")
        return

    all_chunks = []
    for path in paths:
        chunks = chunk_file(path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        print(f"  {path}: {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"\nTotal chunks to embed: {len(all_chunks)}")

    store = VectorStore()
    texts = [c.text for c in all_chunks]

    # Embed in batches so we're not making hundreds of tiny HTTP requests
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_chunks = all_chunks[i:i + batch_size]
        embeddings = ollama_client.embed_batch(batch_texts)
        for chunk, embedding in zip(batch_chunks, embeddings):
            store.add(chunk, embedding)
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)}")

    store.save(config.INDEX_PATH)
    print(f"\nSaved index with {len(store.chunks)} chunks to {config.INDEX_PATH}")


if __name__ == "__main__":
    main()
