from typing import List, Dict, Any
import os
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from .config import QDRANT_PATH, QDRANT_COLLECTION, PDF_DIR
from .genai_wrappers import GeminiEmbeddings, generate_text


def _client() -> QdrantClient:
    os.makedirs(QDRANT_PATH, exist_ok=True)
    return QdrantClient(path=QDRANT_PATH)


def ensure_collection(dim: int = 768):
    client = _client()
    if QDRANT_COLLECTION not in [c.name for c in client.get_collections().collections]:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


def load_pdfs_to_texts() -> List[str]:
    texts: List[str] = []
    if not os.path.isdir(PDF_DIR):
        return texts
    for name in os.listdir(PDF_DIR):
        if not name.lower().endswith(".pdf"):
            continue
        reader = PdfReader(os.path.join(PDF_DIR, name))
        doc_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        texts.append(doc_text)
    return texts


def ingest_pdfs(chunk_size: int = 1200, chunk_overlap: int = 200) -> int:
    docs = load_pdfs_to_texts()
    if not docs:
        return 0
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in docs:
        chunks.extend(splitter.split_text(d))
    if not chunks:
        return 0
    emb = GeminiEmbeddings()
    vectors = emb.embed_documents(chunks)
    ensure_collection(dim=len(vectors[0]))
    client = _client()
    points = [
        PointStruct(id=i, vector=vectors[i], payload={"text": chunks[i]})
        for i in range(len(chunks))
    ]
    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    return len(points)


def retrieve(query: str, k: int = 4, min_score: float | None = None) -> List[Dict[str, Any]]:
    client = _client()
    try:
        emb = GeminiEmbeddings()
        qv = emb.embed_query(query)
        result = client.search(collection_name=QDRANT_COLLECTION, query_vector=qv, limit=k)
        hits = [{"text": r.payload.get("text", ""), "score": r.score} for r in result]
        if min_score is not None:
            hits = [h for h in hits if h["score"] >= min_score]
        return hits
    except Exception:
        return []


def _rewrite_with_history(query: str, history: list | None = None) -> str:
    if not history:
        return query
    # Use last up to 5 turns as context to rewrite follow-up into a standalone query
    trimmed = history[-5:]
    lines = []
    for role, msg in trimmed:
        if role in ("user", "assistant"):
            lines.append(f"{role.capitalize()}: {msg}")
    context = "\n".join(lines)
    prompt = f"""
Rewrite the user's latest question into a standalone query using the prior conversation context.
Return only the rewritten question.

Context:
{context}

User question:
{query}
"""
    return generate_text(prompt)


def answer_with_rag(query: str, history: list | None = None, min_score: float = 0.70) -> Dict[str, Any]:
    standalone = _rewrite_with_history(query, history)
    hits = retrieve(standalone, min_score=min_score)
    if not hits:
        return {"answer": "Knowledge base is empty or unavailable. Please run ingestion.", "sources": [], "query": standalone}
    context = "\n\n".join(f"[Score {h['score']:.3f}] {h['text']}" for h in hits)
    hist_lines = []
    if history:
        for role, msg in (history[-5:]):
            if role in ("user", "assistant"):
                hist_lines.append(f"{role.capitalize()}: {msg}")
    hist_block = "\n".join(hist_lines)
    prompt = f"""
You are a helpful assistant. Use the retrieval context and the brief conversation context to answer.
If the answer isn't in the retrieval context, say you don't have enough information.

Conversation context (last turns):
{hist_block}

Retrieval context:
{context}

User question:
{query}

Answer succinctly:
"""
    out = generate_text(prompt)
    return {"answer": out, "sources": hits, "query": standalone}
