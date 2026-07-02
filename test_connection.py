"""
Run this FIRST to sanity-check everything before running ingest.py/query.py.

Run:
    python test_connection.py
"""

import config
import ollama_client


def main():
    print(f"Testing connection to {config.OLLAMA_BASE_URL} ...\n")

    if not ollama_client.check_connection():
        print("FAILED: could not reach the Ollama server.")
        print("Checklist:")
        print("  - Is Ollama running on the remote machine? (`ollama serve`)")
        print("  - Is port 11434 reachable from this machine (firewall, VPN, same network)?")
        print(f"  - Is {config.OLLAMA_BASE_URL} the correct address?")
        return

    print("Connection OK.\n")

    models = ollama_client.list_models()
    print(f"Available models: {models}\n")

    for role, model in [("embedding", config.EMBEDDING_MODEL), ("generation", config.GENERATION_MODEL)]:
        status = "FOUND" if model in models else "NOT FOUND - pull it with `ollama pull " + model + "`"
        print(f"  {role} model '{model}': {status}")

    print("\nTesting an actual embed call...")
    try:
        vec = ollama_client.embed("This is a test sentence.")
        print(f"  OK - got a {len(vec)}-dimensional embedding vector.")
    except Exception as e:
        print(f"  FAILED: {e}")

    print("\nTesting an actual chat call...")
    try:
        reply = ollama_client.chat([{"role": "user", "content": "Reply with exactly: RAG pipeline test OK"}])
        print(f"  OK - model replied: {reply!r}")
    except Exception as e:
        print(f"  FAILED: {e}")


if __name__ == "__main__":
    main()
