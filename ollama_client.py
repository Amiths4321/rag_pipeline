"""
Minimal wrapper around Ollama's REST API. Two operations only:
  - embed(text)          -> list[float]   (via /api/embed)
  - chat(messages)       -> str            (via /api/chat)

No SDK dependency - just `requests`, so it's easy to see exactly what's
being sent over the wire, which matters for understanding (and debugging)
what's actually happening.
"""

import requests
import config


def embed(text: str) -> list:
    """Get an embedding vector for a single piece of text."""
    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/embeddings",
        json={"model": config.EMBEDDING_MODEL, "input": text},
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    # /api/embed returns {"embeddings": [[...]]} - a list of vectors, one per input.
    # We sent a single string, so we want the first (only) vector.
    return data["embeddings"][0]


def embed_batch(texts: list) -> list:
    """Get embeddings for multiple texts in a single request (more efficient than looping)."""
    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/embeddings",
        json={"model": config.EMBEDDING_MODEL, "input": texts},
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def chat(messages: list, temperature: float = 0.3) -> str:
    """
    messages: list of {"role": "system"|"user"|"assistant", "content": "..."}
    Returns the assistant's reply text.
    """
    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": config.GENERATION_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def check_connection() -> bool:
    """Quick health check - does the Ollama server respond at all?"""
    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        return True
    except requests.RequestException:
        return False


def list_models() -> list:
    resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
    resp.raise_for_status()
    return [m["name"] for m in resp.json().get("models", [])]
