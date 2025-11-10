from typing import List, Dict, Any
from google import genai
from google.genai import types
from .config import GEMINI_API_KEY

_client = None

def get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not set. Please add it to your .env file.")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client

# Embeddings helper compatible with LangChain Embeddings interface
class GeminiEmbeddings:
    model: str = "gemini-embedding-001"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        client = get_client()
        # Batched call: google-genai supports single content per call; loop for simplicity
        vectors: List[List[float]] = []
        for t in texts:
            resp = client.models.embed_content(model=self.model, contents=t)
            vectors.append(resp.embeddings[0].values)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        client = get_client()
        resp = client.models.embed_content(model=self.model, contents=text)
        return resp.embeddings[0].values

# Simple LLM call via google-genai

def generate_text(prompt: str, model: str = "gemini-2.5-flash", thinking_budget: int = 0, system: str = "") -> str:
    client = get_client()
    # google-genai 0.3.0 may not expose ThinkingConfig; call without config for compatibility
    if system:
        contents = f"System:\n{system}\n\nUser:\n{prompt}"
    else:
        contents = prompt
    resp = client.models.generate_content(model=model, contents=contents)
    return resp.candidates[0].content.parts[0].text

