"""
Ask a question against the ingested documents. This is the "R" and "G" of
RAG in one script:
  1. Embed the question.
  2. Retrieve the top-k most similar chunks from the vector store.
  3. Stuff those chunks into a prompt as context.
  4. Ask the LLM to answer USING ONLY that context, and cite which chunk
     each part of the answer came from.

Run:
    python query.py "What is the refund policy?"
"""

import sys
import config
import ollama_client
from vector_store import VectorStore


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.
Rules:
- If the answer isn't in the context, say so clearly - do not make anything up.
- Cite which source chunk(s) you used for each claim, like [Source 1], [Source 2].
- Be concise."""


def build_prompt(question: str, retrieved: list) -> str:
    context_blocks = []
    for i, (chunk, score) in enumerate(retrieved, start=1):
        context_blocks.append(f"[Source {i}] (from {chunk.source}, similarity={score:.3f})\n{chunk.text}")
    context = "\n\n".join(context_blocks)

    return f"""Context:
{context}

Question: {question}

Answer using only the context above, with [Source N] citations."""


def main():
    if len(sys.argv) < 2:
        print('Usage: python query.py "your question here"')
        return
    question = " ".join(sys.argv[1:])

    print("Loading index...")
    store = VectorStore.load(config.INDEX_PATH)
    print(f"Loaded {len(store.chunks)} chunks.\n")

    print(f"Embedding question: {question!r}")
    query_embedding = ollama_client.embed(question)

    print(f"Retrieving top {config.TOP_K} chunks...\n")
    retrieved = store.search(query_embedding, top_k=config.TOP_K)

    print("=" * 70)
    print("RETRIEVED CONTEXT")
    print("=" * 70)
    for i, (chunk, score) in enumerate(retrieved, start=1):
        preview = chunk.text[:150].replace("\n", " ")
        print(f"[Source {i}] score={score:.3f} | {chunk.source} | {preview}...")
    print()

    prompt = build_prompt(question, retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    print("=" * 70)
    print("GENERATING ANSWER...")
    print("=" * 70)
    answer = ollama_client.chat(messages)
    print(f"\n{answer}\n")


if __name__ == "__main__":
    main()
