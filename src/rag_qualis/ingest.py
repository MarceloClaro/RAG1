from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from rich import print
from sentence_transformers import SentenceTransformer

from .config import settings
from .utils import chunk_text, iter_files, read_text_file, save_jsonl


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_documents(root: Path) -> list[dict]:
    docs: list[dict] = []
    for path in iter_files(root, [".txt", ".md", ".pdf"]):
        text = ""
        if path.suffix.lower() in (".txt", ".md"):
            text = read_text_file(path)
        elif path.suffix.lower() == ".pdf":
            # Leitura simples de PDF (texto extraído)
            try:
                reader = PdfReader(str(path))
                pages = [p.extract_text() or "" for p in reader.pages]
                text = "\n".join(pages)
            except Exception as e:
                print(f"[yellow]Aviso:[/yellow] Falha ao ler PDF {path}: {e}")
                continue
        text = text.strip()
        if not text:
            continue
        docs.append(
            {
                "id": _hash_text(str(path) + str(len(text))),
                "path": str(path),
                "text": text,
            }
        )
    return docs


def build_chunks(docs: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
    rows: list[dict] = []
    for d in docs:
        parts = chunk_text(d["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for i, ch in enumerate(parts):
            rows.append(
                {
                    "doc_id": d["id"],
                    "chunk_id": f"{d['id']}::{i}",
                    "path": d["path"],
                    "text": ch,
                }
            )
    return rows


def _ensure_faiss():
    try:
        import faiss  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "FAISS não disponível. Instale 'faiss-cpu' ou use fallback de busca densa simples."
        ) from e
    return faiss


def embed_chunks(chunks: list[dict], model_name: str) -> tuple[np.ndarray, int]:
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    embs = model.encode(
        texts, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True
    )
    dim = int(embs.shape[1])
    return embs.astype(np.float32), dim


def persist_faiss(
    index_dir: Path, embeddings: np.ndarray, chunks: list[dict], dim: int, meta: dict
):
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / "meta.jsonl"
    cfg_path = index_dir / "config.json"
    index_path = index_dir / "index.faiss"

    # salvar metadados
    save_jsonl(meta_path, chunks)
    cfg = {"dim": dim, **meta}
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # salvar índice FAISS
    faiss = _ensure_faiss()
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(index_path))


def ingest_corpus(
    raw_dir: Path | None = None,
    index_dir: Path | None = None,
    embedding_model: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
):
    raw_dir = raw_dir or settings.data_raw_dir
    index_dir = index_dir or settings.index_dir
    embedding_model = embedding_model or settings.embedding_model
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    print(f"[bold]Ingestão[/bold] de {raw_dir} -> índice em {index_dir}")
    docs = load_documents(Path(raw_dir))
    if not docs:
        print("[red]Nenhum documento encontrado em data/raw[/red]")
        return
    print(f"Documentos lidos: {len(docs)}")

    chunks = build_chunks(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Chunks gerados: {len(chunks)} (size={chunk_size}, overlap={chunk_overlap})")

    embeddings, dim = embed_chunks(chunks, model_name=embedding_model)
    persist_faiss(
        Path(index_dir),
        embeddings,
        chunks,
        dim,
        meta={
            "embedding_model": embedding_model,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )
    print("[green]Índice FAISS salvo com sucesso.[/green]")
