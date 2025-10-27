import argparse
from rag_qualis.pipeline import RAGPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True, help="Pergunta em linguagem natural")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    pipe = RAGPipeline()
    out = pipe.query(args.question, top_k=args.top_k)

    print("\n=== RESPOSTA ===\n")
    print(out.text)
    print("\n=== CITAÇÕES ===\n")
    for i, d in enumerate(out.citations, start=1):
        print(f"[{i}] {d.path}  (score={d.score:.3f})")


if __name__ == "__main__":
    main()
