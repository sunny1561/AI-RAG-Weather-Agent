from app.rag import ingest_pdfs, retrieve, ensure_collection
from app.config import QDRANT_PATH
import os


def test_qdrant_path_exists():
    # ensure embedded path can be created
    os.makedirs(QDRANT_PATH, exist_ok=True)
    assert os.path.isdir(QDRANT_PATH)


def test_retrieve_empty_db():
    hits = retrieve("test query")
    assert isinstance(hits, list)

