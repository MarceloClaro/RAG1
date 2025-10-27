from pathlib import Path

from rag_qualis.ingest import ingest_corpus
from rag_qualis.retriever import Retriever


def test_retriever_build_and_search(tmp_path: Path, monkeypatch):
    # usar dados de exemplo já em data/raw
    idx_dir = tmp_path / "index"
    ingest_corpus(Path("data/raw"), idx_dir)

    r = Retriever(idx_dir).load()
    res = r.search("O que é RAG?", k=3)
    assert isinstance(res, list)
    assert len(res) > 0
    assert hasattr(res[0], "text")
