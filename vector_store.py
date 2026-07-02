"""
A minimal vector store: NumPy array of embeddings + cosine similarity
search. No external vector DB - the point is to see exactly what "vector
search" actually does under the hood, since production tools (FAISS,
Pinecone, Chroma, pgvector) are all doing a more optimized version of
this same core operation.
"""

import json
import numpy as np


class VectorStore:
    def __init__(self):
        self.embeddings = None  # (num_chunks, embedding_dim) once built
        self.chunks = []         # parallel list of Chunk objects (text + metadata)

    def add(self, chunk, embedding):
        self.chunks.append(chunk)
        vec = np.array(embedding, dtype=np.float32)
        if self.embeddings is None:
            self.embeddings = vec.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, vec])

    def search(self, query_embedding, top_k: int):
        """Return the top_k most similar chunks to the query embedding,
        as a list of (chunk, similarity_score) tuples, highest first."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32)

        # Cosine similarity = dot product of normalized vectors.
        # This measures the ANGLE between vectors, not their magnitude -
        # so a short chunk and a long chunk about the same topic can still
        # score highly similar, which is what we want.
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
        doc_norms = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = doc_norms @ query_norm  # (num_chunks,)

        top_indices = np.argsort(-similarities)[:top_k]
        return [(self.chunks[i], float(similarities[i])) for i in top_indices]

    def save(self, path: str):
        data = {
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
            "chunks": [
                {"text": c.text, "source": c.source, "chunk_index": c.chunk_index}
                for c in self.chunks
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str):
        from chunking import Chunk  # local import to avoid circular import at module load time

        with open(path) as f:
            data = json.load(f)

        store = cls()
        if data["embeddings"]:
            store.embeddings = np.array(data["embeddings"], dtype=np.float32)
        store.chunks = [
            Chunk(text=c["text"], source=c["source"], chunk_index=c["chunk_index"])
            for c in data["chunks"]
        ]
        return store
