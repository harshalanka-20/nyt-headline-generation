"""Display reported aggregate results without model inference or private data."""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "six_model_reported.csv"


def load_results():
    with RESULTS.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    rows = sorted(load_results(), key=lambda row: float(row["ROUGEL"]), reverse=True)
    print("Reported full-test results (not a fresh evaluation)")
    for row in rows:
        print(f"{row['Model']:24} ROUGE-L={float(row['ROUGEL']):.6f}  BERTScore F1={float(row['BERTScore_F1']):.6f}")


if __name__ == "__main__":
    main()
