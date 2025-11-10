import os
import sys
from pathlib import Path
from typing import List, Dict

# Ensure project root is on sys.path when running this file directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langsmith import Client
from app.graph import run_query
from langchain_core.runnables import RunnableLambda

# Simple demonstration of evaluating the graph against a dataset in LangSmith.
# Requires environment:
#   LANGSMITH_API_KEY, LANGSMITH_PROJECT, LANGCHAIN_TRACING_V2=true


def main():
    dataset_name = os.getenv("LANGSMITH_DATASET", "ai-rag-weather-sample")
    client = Client()

    # Create toy dataset if not exists
    try:
        client.create_dataset(dataset_name=dataset_name, description="Weather vs RAG router sample")
        client.create_examples(
            inputs=[{"query": "What's the weather in Paris?"}, {"query": "Summarize the introduction from the PDF."}],
            outputs=[{"route": "weather"}, {"route": "rag"}],
            dataset_name=dataset_name,
        )
    except Exception:
        pass

    # Define the evaluation function
    def predictor(example: Dict):
        return run_query(example["query"])  # returns dict with route and result

    # Provide a trivial chain to satisfy the API; real predictions come from `predictor` above
    def llm_or_chain_factory():
        return RunnableLambda(lambda x: x)

    results = client.run_on_dataset(
        dataset_name=dataset_name,
        llm_or_chain_factory=llm_or_chain_factory,
        evaluation_name="graph-router-eval",
        predict=predictor,
    )
    # The SDK prints dataset and comparison URLs. Nothing else to print here.


if __name__ == "__main__":
    main()
