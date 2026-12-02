"""Core RAG logic: loading, chunking, embedding, retrieval and grounded generation.

No Streamlit imports here, so this module is easy to test and reuse.
"""
import io
import os
import time
from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"  # hosted embeddings: no local model download
EMBED_DIM = 768       # Matryoshka output size (default is 3072); smaller = less memory, similar quality
BATCH_SIZE = 50       # chunks per API request
MAX_CHUNKS = 300      # keeps uploads within free-tier rate limits
MAX_RETRIES = 4
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you use inline like [1] or [2]. "
    "If the answer is not contained in the passages, say you couldn't find it in the documents. "
    "Be concise and never invent facts."
)


@dataclass
class Chunk:
    text: str
    source: str
    page: int


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Index:
    def __init__(self, chunks: List[Chunk], vectors: np.ndarray, truncated: bool = False):
        self.chunks = chunks
        self.vectors = vectors  # L2-normalised, so dot product == cosine similarity
        self.truncated = truncated  # True if the upload was capped at MAX_CHUNKS


# ---------- Loading & chunking ----------
def load_pages(name: str, data: bytes) -> List[Tuple[int, str]]:
    """Return [(page_number, text)] for a PDF, or a single 'page' for text files."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(1, data.decode("utf-8", errors="ignore"))]


def chunk_text(text: str, size: int = 150, overlap: int = 30) -> List[str]:
    """Sliding word window with overlap so answers split across a boundary aren't lost."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


# ---------- Embedding (Gemini API) ----------
def _gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Get a free key at aistudio.google.com and add it "
                           "to .env or your deployment secrets.")
    from google import genai
    return genai.Client(api_key=api_key)


def _embed(texts: List[str], task_type: str) -> np.ndarray:
    """Embed texts in batches, retrying on rate-limit (429) and transient server errors."""
    from google.genai import errors, types

    client = _gemini_client()
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM)
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        for attempt in range(MAX_RETRIES):
            try:
                result = client.models.embed_content(model=EMBED_MODEL, contents=batch, config=config)
                vectors.extend(e.values for e in result.embeddings)
                break
            except errors.APIError as e:
                retryable = getattr(e, "code", None) in (429, 500, 503)
                if not retryable or attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(5 * 2 ** attempt)  # 5s, 10s, 20s
    return np.array(vectors, dtype=np.float32)


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def embed_documents(texts: List[str]) -> np.ndarray:
    return _normalise(_embed(texts, "RETRIEVAL_DOCUMENT"))


def embed_query(question: str) -> np.ndarray:
    return _normalise(_embed([question], "RETRIEVAL_QUERY"))[0]


# ---------- Indexing & retrieval ----------
def build_index(files: List[Tuple[str, bytes]], size: int = 150, overlap: int = 30) -> Index:
    chunks: List[Chunk] = []
    for name, data in files:
        for page_no, text in load_pages(name, data):
            for piece in chunk_text(text, size, overlap):
                chunks.append(Chunk(text=piece, source=name, page=page_no))
    if not chunks:
        return Index([], np.zeros((0, 1)))
    truncated = len(chunks) > MAX_CHUNKS
    chunks = chunks[:MAX_CHUNKS]
    return Index(chunks, embed_documents([c.text for c in chunks]), truncated)


def retrieve(index: Index, question: str, top_k: int = 4) -> List[Hit]:
    if not index.chunks:
        return []
    scores = index.vectors @ embed_query(question)  # cosine similarity (vectors are unit length)
    order = np.argsort(-scores)[:top_k]
    return [Hit(chunk=index.chunks[i], score=float(scores[i]), rank=r + 1) for r, i in enumerate(order)]


# ---------- Grounded generation ----------
def build_messages(question: str, hits: List[Hit]) -> list:
    context = "\n\n".join(
        f"[{h.rank}] ({h.chunk.source}, p.{h.chunk.page})\n{h.chunk.text}" for h in hits
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context passages:\n{context}\n\nQuestion: {question}"},
    ]


def stream_answer(question: str, hits: List[Hit]) -> Iterator[str]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or your deployment secrets.")
    from groq import Groq

    client = Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=build_messages(question, hits),
        temperature=0,
        stream=True,
    )
    for event in stream:
        delta = event.choices[0].delta.content
        if delta:
            yield delta
