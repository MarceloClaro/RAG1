from pathlib import Path
from rag_qualis.ingest import ingest_corpus

if __name__ == "__main__":
    ingest_corpus(Path("data/raw"), Path("data/index/faiss"))
