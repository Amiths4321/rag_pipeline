# RAG Pipeline (Local-Only, via Ollama)

A complete Retrieval-Augmented Generation pipeline running entirely
against your own Ollama server - no OpenAI, Anthropic, or Hugging Face
involved anywhere.

## Why this project matters for interviews

RAG is one of the most commonly deployed LLM patterns in real products,
and interviewers often want to know you understand *why* each step
exists, not just that you can call a framework's `RAGChain.run()`. This
project has zero framework magic - every step is visible.

## Project structure

```
rag_pipeline/
├── documents/                # sample .txt files to ingest (swap in your own)
├── config.py                   # Ollama URL, model names, chunk size, top_k
├── ollama_client.py              # thin HTTP wrapper: embed() and chat()
├── chunking.py                     # splits documents into overlapping chunks
├── vector_store.py                   # in-memory NumPy cosine-similarity search
├── ingest.py                           # build the index: docs -> chunks -> embeddings -> storage
├── query.py                              # ask a question -> retrieve -> generate -> cited answer
└── test_connection.py                      # run this FIRST to sanity-check your Ollama server
```

## How to run

```bash
cd rag_pipeline
pip install requests numpy

python test_connection.py     # confirms Ollama is reachable and models exist
python ingest.py                # builds vector_index.json from documents/
python query.py "What is the refund policy for digital products?"
```

## Important: your embedding model situation

You currently have `qwen2.5vl:latest` pulled - a vision-language *chat*
model, not an embedding-specialized model. `config.py` defaults to using
it for embeddings anyway, since Ollama's `/api/embed` endpoint technically
works with any model. It'll run, but retrieval quality will be mediocre
because qwen2.5vl wasn't trained to produce good semantic similarity
vectors.

**Recommended upgrade** (one command, one config line):
```bash
ollama pull nomic-embed-text
```
Then in `config.py`:
```python
EMBEDDING_MODEL = "nomic-embed-text"
```
No other code changes needed - `ollama_client.embed()` works with
whatever model name you give it.

## The RAG pipeline, step by step

**Ingestion (`ingest.py`, run once per document set):**
1. Read every `.txt` file in `documents/`
2. Split each into overlapping chunks (`chunking.py`)
3. Embed every chunk via Ollama (`ollama_client.embed_batch`)
4. Store chunk text + embedding vector together (`vector_store.py`)
5. Save the whole index to `vector_index.json`

**Query (`query.py`, run per question):**
1. Embed the user's question with the *same* embedding model used during ingestion
2. Compute cosine similarity between the question's vector and every stored
   chunk vector - `vector_store.py`'s `search()` does this with plain NumPy
3. Take the top-k most similar chunks
4. Stuff those chunks into a prompt as context, with explicit instructions
   to answer only from that context and cite sources
5. Send that prompt to the chat model via Ollama and print the answer

## Why each design choice matters

- **Chunking with overlap** (`config.CHUNK_OVERLAP`): without overlap, a
  sentence split across a chunk boundary loses coherence in both halves.
  Overlap guarantees every idea appears whole in at least one chunk.

- **Cosine similarity, not Euclidean distance**: cosine measures the
  *angle* between vectors, ignoring magnitude - so a short, focused chunk
  and a long chunk on the same topic can both score highly relevant to a
  query, regardless of length.

- **The system prompt explicitly says "answer only from context, cite
  sources, say so if the answer isn't there"** - this is the core defense
  against hallucination in RAG systems. Without this instruction, the
  model will happily answer from its own training data instead of your
  documents, which defeats the purpose of RAG.

- **Same embedding model at ingest and query time, always.** If you
  switch `EMBEDDING_MODEL` in `config.py`, you MUST re-run `ingest.py` -
  vectors from different models live in incompatible spaces and
  similarity scores between them are meaningless.

## Things to experiment with

- **Add your own documents** to `documents/` (any `.txt` files) and
  re-run `ingest.py`. Ask questions only your documents could answer,
  and check the model doesn't just fall back on general knowledge.
- **Lower `CHUNK_SIZE`** to something small (e.g. 150) and see how
  retrieval changes - too small and you lose context; too large and
  retrieval gets less precise.
- **Increase `TOP_K`** and observe when irrelevant chunks start diluting
  the context and degrading answer quality - a live demonstration of why
  "just retrieve more" isn't always better.
- **Ask a question with no answer in your documents** (e.g. "what's the
  weather today?") and confirm the model says it doesn't know, rather
  than hallucinating - this tests whether your system prompt is actually
  working.
- **Compare qwen2.5vl vs nomic-embed-text as the embedding model** on the
  exact same question - a great concrete example of "embedding model
  quality matters" for an interview answer.

## Key talking points for an interview

- RAG's core value: it lets a model answer from **your specific,
  up-to-date data** without retraining the model itself - the model's
  weights never change, only what's stuffed into its context window.
- **Retrieval quality is the bottleneck** in most RAG systems, not
  generation quality - a great LLM given irrelevant context still gives
  a bad answer. This is why embedding model choice, chunk size, and
  top-k all matter more than people expect.
- **Grounding via prompting** (explicit "answer only from context, cite
  sources") is a cheap but real mitigation for hallucination - not a
  complete solution, but a meaningful one.
- Production RAG systems swap this project's NumPy vector store for
  something like FAISS, pgvector, or a managed vector DB purely for
  **scale** (millions of vectors, approximate nearest-neighbor search) -
  the underlying math (cosine similarity, top-k) is identical.
- This is a fully **local/private RAG stack** - relevant if you're ever
  asked about data privacy, air-gapped deployments, or cost control vs.
  hosted APIs.
