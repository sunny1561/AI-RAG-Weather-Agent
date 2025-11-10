from .rag import ingest_pdfs

if __name__ == "__main__":
    n = ingest_pdfs()
    if n == 0:
        print("No chunks ingested. Ensure PDFs exist in data/pdfs.")
    else:
        print(f"Ingested {n} chunks into Qdrant.")
