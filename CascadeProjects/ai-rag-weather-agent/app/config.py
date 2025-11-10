import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY", "")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
QDRANT_PATH = os.getenv("QDRANT_PATH", os.path.join(DATA_DIR, "qdrant"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks")

LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "ai-rag-weather-agent")

# Warn in runtime where appropriate; do not raise here to allow partial features.
