"""
Splits documents into overlapping chunks.

Why chunk at all? Embedding models and context windows both have limits,
and retrieval works better on focused pieces of text than whole documents -
if you embed an entire 10-page document as one vector, that vector is a
blurry average of everything in it, and won't match specific questions well.

Why overlap chunks? Without overlap, a sentence that happens to fall right
at a chunk boundary gets split in half, and neither half retrieves well.
Overlap ensures every piece of context appears whole in at least one chunk.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str        # which file this came from
    chunk_index: int    # position within that file


def chunk_text(text: str, source: str, chunk_size: int, overlap: int) -> list:
    """Slide a window of `chunk_size` characters across `text`, stepping by
    (chunk_size - overlap) each time."""
    chunks = []
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than chunk_size")

    start = 0
    index = 0
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(Chunk(text=piece, source=source, chunk_index=index))
            index += 1
        start += step

    return chunks


def chunk_file(path: str, chunk_size: int, overlap: int) -> list:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return chunk_text(text, source=path, chunk_size=chunk_size, overlap=overlap)
