# AI RAG + Weather Agent (LangGraph, LangChain, LangSmith)

This project demonstrates an agentic pipeline using LangGraph for routing, LangChain for processing, Qdrant (embedded) for vector storage, Google Gemini for LLM and embeddings, and Streamlit for a simple chat UI. It includes LangSmith wiring for tracing and an example evaluation script.

## Features
- Router node in LangGraph decides between:
  - Weather via OpenWeatherMap API
  - RAG over a local PDF knowledge base stored in Qdrant
- Google Gemini models for both LLM (`gemini-2.5-flash`) and embeddings (`gemini-embedding-001`) using `google-genai` client
- PDF ingestion to Qdrant (embedded/local path)
- RAG retrieval and summarization
- LangSmith tracing and sample evaluation script
- Streamlit chat UI
- Unit tests for weather tool, embeddings/Qdrant, and router logic

## Setup
1. Create and fill `.env` (see `.env.example`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Ingest your PDFs (place them in `data/pdfs/` first):
   ```bash
   python -m app.ingest
   ```
4. Run Streamlit UI:
   ```bash
   streamlit run streamlit_app.py
   ```

## Environment Variables
See `.env.example` for full list. Minimum required:
- `GEMINI_API_KEY`
- `OPENWEATHERMAP_API_KEY`
- `QDRANT_PATH` (folder path for embedded Qdrant) 
- `LANGSMITH_API_KEY` (optional for tracing/evals)
- `LANGSMITH_PROJECT` (optional)
- `LANGCHAIN_TRACING_V2=true` (optional)

## Project Structure
```
ai-rag-weather-agent/
  app/
    __init__.py
    config.py
    genai_wrappers.py
    weather_tool.py
    rag.py
    graph.py
    ingest.py
    utils.py
  data/
    pdfs/
    qdrant/
  scripts/
    langsmith_eval.py
  tests/
    test_weather.py
    test_embeddings_and_qdrant.py
    test_graph_router.py
  streamlit_app.py
  requirements.txt
  .env.example
  README.md
```

## Testing
- Activate the virtual environment
  - Windows PowerShell: `./.venv/Scripts/Activate.ps1`

- Install test runner (first time only)
  - `pip install pytest`

- Run all tests
  - `pytest -q`

- Run a single test file
  - `pytest -q tests/test_weather.py`

- Verbose output and show prints/logs
  - `pytest -v -s`

### Test prerequisites
- Some tests call external services (Gemini for LLM/embeddings, OpenWeatherMap). Ensure `.env` has:
  - `GEMINI_API_KEY`
  - `OPENWEATHERMAP_API_KEY`

- To reduce tracing noise during tests, disable LangSmith in the same shell:
  - PowerShell: `$env:LANGCHAIN_TRACING_V2="false"`

### Troubleshooting
- If you see `ModuleNotFoundError: No module named 'app'`:
  - Run tests from project root and ensure `tests/conftest.py` exists (it adds the project root to `sys.path`).
- If weather tests fail due to API key handling:
  - Confirm the key is set or temporarily skip that test; the code checks the key at call time.

## Notes
- Qdrant runs in embedded mode via `qdrant-client` with `path=QDRANT_PATH`. No external server needed.
- If Qdrant data is missing, the app warns but weather features still work.
- LangSmith eval script illustrates how to run a toy evaluation; you must set your LangSmith keys and project.
- Sample PDFs placed under `data/pdfs/` include a law-related document and my resume (used for the RAG demo).

## Deliverables Checklist
- LangGraph + LangChain integration: see `app/graph.py`
- Decision node: `router` in `graph.py`
- Vector DB storage and retrieval: `rag.py` and `ingest.py`
- LangSmith evaluation: `scripts/langsmith_eval.py`
- Tests: `tests/*`
- Streamlit UI: `streamlit_app.py`

## Sample questions for your PDFs
Use these in the chat to exercise the RAG pipeline against your law-related PDF and resume:

### Conceptual Questions
- What is data processing, and how has it evolved with the advent of artificial intelligence (AI)?
- How does AI enhance traditional data processing methods?
- Which AI technologies are used to process text, images, and patterns? Provide examples.
- What are some potential benefits of using AI in data processing?
- Why is it important to balance innovation with ethical and regulatory issues in AI development?

### Analytical / Application Questions
- How is AI transforming industries such as healthcare, banking, agriculture, and cybersecurity?
- In what ways does natural language processing (NLP) improve human–AI interactions?
- Explain how federated learning supports decentralized AI model training.
- What role does edge computing play in enhancing AI performance?
- How might advances in computer vision impact the development of uncrewed vehicles?

### Predictive / Future-Oriented Questions
- What are the predicted trends for AI growth in the next two years according to the text?
- How could AI-powered virtual assistants and predictive analytics influence business operations in the future?
- What improvements are expected in cross-linguistic communication due to advancements in NLP?
- How might AI-driven real-time processing reshape data handling in edge devices?
- Based on the passage, what are the challenges that must be addressed as AI continues to evolve?

