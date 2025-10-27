"""
Módulo de feedback e otimização dinâmica de chunks/embeddings.
Permite melhorar a arquitetura RAG com base nas interações.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rich import print

from .config import settings
from .ingest import embed_chunks, persist_faiss
from .utils import chunk_text


@dataclass
class FeedbackEntry:
    """Registro de feedback do usuário sobre uma resposta."""

    question: str
    answer: str
    rating: int  # 1-5
    comment: str | None = None
    retrieved_docs: list[str] | None = None


class FeedbackManager:
    """Gerencia feedback e otimização de chunks."""

    def __init__(self, feedback_file: Path | None = None):
        self.feedback_file = feedback_file or Path("data/feedback.jsonl")
        self.feedback_file.parent.mkdir(parents=True, exist_ok=True)

    def save_feedback(self, entry: FeedbackEntry):
        """Salva feedback do usuário."""
        with open(self.feedback_file, "a", encoding="utf-8") as f:
            data = {
                "question": entry.question,
                "answer": entry.answer,
                "rating": entry.rating,
                "comment": entry.comment,
                "retrieved_docs": entry.retrieved_docs,
            }
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
        print("[green]✓ Feedback salvo com sucesso![/green]")

    def load_feedback(self) -> list[FeedbackEntry]:
        """Carrega todo o feedback."""
        entries = []
        if self.feedback_file.exists():
            with open(self.feedback_file, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    entries.append(
                        FeedbackEntry(
                            question=data["question"],
                            answer=data["answer"],
                            rating=data["rating"],
                            comment=data.get("comment"),
                            retrieved_docs=data.get("retrieved_docs"),
                        )
                    )
        return entries

    def analyze_feedback(self) -> dict:
        """Analisa feedback para identificar oportunidades de melhoria."""
        entries = self.load_feedback()
        if not entries:
            return {"total": 0, "avg_rating": 0, "recommendations": []}

        total = len(entries)
        avg_rating = sum(e.rating for e in entries) / total
        low_ratings = [e for e in entries if e.rating <= 2]

        recommendations = []
        if len(low_ratings) > total * 0.3:  # Mais de 30% com baixa avaliação
            recommendations.append("Considere reduzir CHUNK_SIZE para contextos mais específicos")
            recommendations.append("Aumente TOP_K para recuperar mais contextos")

        if avg_rating < 3:
            recommendations.append("Documentos podem estar mal organizados - revisar estrutura")
            recommendations.append("Considere re-treinar embeddings com dados atualizados")

        return {
            "total": total,
            "avg_rating": round(avg_rating, 2),
            "low_ratings": len(low_ratings),
            "recommendations": recommendations,
        }


def recompute_chunks_and_embeddings(
    source_dir: Path,
    index_dir: Path,
    new_chunk_size: int | None = None,
    new_overlap: int | None = None,
):
    """
    Recalcula chunks e embeddings com novos parâmetros.
    Útil após análise de feedback para otimizar a arquitetura.
    """
    from .ingest import build_chunks, load_documents

    chunk_size = new_chunk_size or settings.chunk_size
    overlap = new_overlap or settings.chunk_overlap

    print(f"[cyan]Reprocessando documentos com chunk_size={chunk_size}, overlap={overlap}[/cyan]")

    # Recarregar e rechunkear documentos
    docs = load_documents(source_dir)
    chunks = build_chunks(docs, chunk_size=chunk_size, chunk_overlap=overlap)

    # Recalcular embeddings
    embeddings, dim = embed_chunks(chunks, settings.embedding_model)

    # Persistir novo índice
    meta = {
        "embedding_model": settings.embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "recomputed": True,
    }
    persist_faiss(index_dir, embeddings, chunks, dim, meta)

    print(f"[green]✓ Índice recalculado com sucesso! {len(chunks)} chunks, dimensão={dim}[/green]")
    return len(chunks), dim
