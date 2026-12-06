from pathlib import Path
import pandas as pd
from src.models.evaluate_models import feature_columns

raw = 'data/raw/train_transaction.csv'
train = 'data/processed/train/processed_data.csv'
cols = [c for c in pd.read_csv(raw, nrows=0).columns
        if c not in ('TransactionID', 'TransactionDT', 'isFraud')]
missing = pd.Series(0, index=cols, dtype='int64')
total = 0
for chunk in pd.read_csv(train, usecols=cols, dtype=str,
                         keep_default_na=False, chunksize=10000):
    missing += chunk.apply(lambda c: c.str.strip(' ').eq('').sum())
    total += len(chunk)
pct = missing / total * 100
# Save training-only missing-value statistics.
output = Path("results/data_audit/training_column_audit.csv")
output.parent.mkdir(parents=True, exist_ok=True)

audit = pd.DataFrame({
    "column": cols,
    "total_rows": total,
    "missing_count": missing.to_numpy(),
    "missing_percent": pct.to_numpy(),
})

audit.to_csv(output, index=False)
print("Training audit saved:", output)
v_cols = {c for c in cols if c.startswith('V') and c[1:].isdigit()}
numeric, categorical = feature_columns('medium')
existing = set(numeric + categorical) & set(cols)
eligible = {c for c in cols if c not in v_cols and pct[c] <= 60}
print('Training rows:', total)
print('\nMEDIUM TRANSACTION FEATURES')
print('Existing:', len(existing))
print('Eligible:', len(eligible))
print('Remove:', sorted(existing - eligible))
print('Add:', sorted(eligible - existing))
numeric, _ = feature_columns('large')
existing_v = set(numeric) & v_cols
eligible_v = {c for c in v_cols if pct[c] <= 50}
print('\nV FEATURES')
print('Existing:', len(existing_v))
print('Eligible:', len(eligible_v))
print('Remove:', sorted(existing_v - eligible_v))
print('Add:', sorted(eligible_v - existing_v))
