"""RAG Qualis A1 - núcleo do sistema RAG.

Módulos:
- config: configuração e variáveis (Pydantic BaseSettings)
- utils: utilitários (IO, chunking, jsonl, temporização)
- ingest: leitura de documentos e construção de índice
- retriever: carregamento e busca no índice
- pipeline: pipeline RAG com provedores de LLM
- eval: avaliação com RAGAS (opcional) e métricas locais
"""

__all__ = [
    "config",
    "utils",
    "ingest",
    "retriever",
    "pipeline",
    "eval",
]
