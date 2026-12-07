"""Calculate missing-value statistics from the training split only."""
import pandas as pd
from src.data.data_preprocessing import ROOT
from src.models.evaluate_models import feature_columns


def main():
    raw = ROOT / "data/raw/train_transaction.csv"
    train = ROOT / "data/processed/train/processed_data.csv"
    columns = [c for c in pd.read_csv(raw, nrows=0).columns
               if c not in ("TransactionID", "TransactionDT", "isFraud")]
    missing = pd.Series(0, index=columns, dtype="int64")
    total = 0
    for chunk in pd.read_csv(train, usecols=columns, dtype=str,keep_default_na=False, chunksize=10_000):
        missing += chunk.apply(lambda column: column.str.strip().eq("").sum())
        total += len(chunk)
    if not total:
        raise ValueError("The training split is empty.")
    output = ROOT / "results/data_audit/training_column_audit.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"column": columns, "total_rows": total,
                  "missing_count": missing.to_numpy(),
                  "missing_percent": (100 * missing / total).to_numpy()}).to_csv(output, index=False)
    print("Training rows:", total)
    print("Training audit saved:", output)
    for name in ("small", "medium", "large"):
        numeric, categorical = feature_columns(name)
        print(f"{name}: {len(numeric)} numeric, {len(categorical)} categorical, 1 binary")


if __name__ == "__main__":
    main()
