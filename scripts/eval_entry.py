from pathlib import Path
from rag_qualis.eval import evaluate_csv

if __name__ == "__main__":
    res = evaluate_csv(Path("data/eval/sample_eval.csv"))
    print(res)
