from pathlib import Path

from rag_qualis.ingest import ingest_corpus
from rag_qualis.pipeline import DummyLLM, RAGPipeline
from rag_qualis.retriever import Retriever


def test_pipeline_with_dummy_llm(tmp_path: Path):
    idx_dir = tmp_path / "index"
    ingest_corpus(Path("data/raw"), idx_dir)

    retriever = Retriever(idx_dir).load()
    pipe = RAGPipeline(retriever=retriever, llm=DummyLLM())
    out = pipe.query("Explique o objetivo do projeto deste repositório.")

    assert out.text.startswith("[DUMMY]")
    assert len(out.citations) > 0
    assert out.latency_ms >= 0
