from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rich import print

from .pipeline import RAGPipeline


@dataclass
class EvalResult:
    question: str
    answer: str
    latency_ms: float
    provider: str
    aux: dict


def _try_import_ragas():  # pragma: no cover - opcional
    try:
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except Exception:
        return None
    return {
        "evaluate": evaluate,
        "metrics": [faithfulness, answer_relevancy, context_precision, context_recall],
    }


def run_local_eval(rows: Iterable[dict[str, str]]) -> list[dict]:
    """Fallback simples caso RAGAS não esteja instalado.

    Retorna métricas proxy baseadas em overlap lexical.
    """
    import re

    def tokenize(s: str) -> set:
        return set(re.findall(r"\w+", s.lower()))

    out: list[dict] = []
    for r in rows:
        gt = tokenize(r.get("ground_truth", ""))
        ans = tokenize(r.get("answer", ""))
        ctx = tokenize(" ".join(r.get("contexts", [])))
        jacc_ans_ctx = len(ans & ctx) / max(1, len(ans | ctx))
        recall_ctx = len(gt & ctx) / max(1, len(gt))
        out.append({"ans_ctx_overlap": jacc_ans_ctx, "ctx_recall_proxy": recall_ctx})
    return out


def evaluate_csv(csv_path: Path, pipeline: RAGPipeline | None = None) -> dict:
    import pandas as pd

    pipeline = pipeline or RAGPipeline()
    df = pd.read_csv(csv_path)

    results: list[EvalResult] = []
    eval_rows: list[dict] = []

    for _, row in df.iterrows():
        q = str(row["question"]) if "question" in row else str(row[0])
        out = pipeline.query(q)
        results.append(
            EvalResult(
                question=q,
                answer=out.text,
                latency_ms=out.latency_ms,
                provider=out.provider,
                aux={"citations": [d.text for d in out.citations]},
            )
        )
        eval_rows.append(
            {
                "question": q,
                "answer": out.text,
                "contexts": [d.text for d in out.citations],
                "ground_truth": row.get("ground_truth", ""),
            }
        )

    ragas_mod = _try_import_ragas()
    payload: dict = {
        "results": [r.__dict__ for r in results],
    }

    if ragas_mod:
        print("[green]RAGAS encontrado: executando métricas completas[/green]")
        from datasets import Dataset  # type: ignore

        ds = Dataset.from_dict(
            {
                "question": [r["question"] for r in eval_rows],
                "answer": [r["answer"] for r in eval_rows],
                "contexts": [r["contexts"] for r in eval_rows],
                "ground_truth": [r["ground_truth"] for r in eval_rows],
            }
        )
        ragas_res = ragas_mod["evaluate"](ds, metrics=ragas_mod["metrics"])  # type: ignore
        payload["ragas"] = ragas_res.to_pandas().to_dict(orient="list")  # type: ignore
    else:
        print("[yellow]RAGAS não encontrado: usando métricas locais (proxy)[/yellow]")
        payload["local_metrics"] = run_local_eval(eval_rows)

    return payload
