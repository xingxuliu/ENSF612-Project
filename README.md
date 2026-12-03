# ENSF612 - Group 5 - Project
## Scalable Streaming Financial Fraud Detection Using Large-scale Data Analytics
This project uses the labeled IEEE-CIS Fraud Detection dataset for model development.

## Setup

Use Python 3.13 and JDK 17. From the repository root, create a virtual environment and install the project dependencies.
```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Select `.venv\Scripts\python.exe` as the project interpreter.

## Prepare the input files

The raw data is from the IEEE Computational Intelligence Society, IEEE-CIS Fraud Detection Dataset, Kaggle.
https://www.kaggle.com/competitions/ieee-fraud-detection/data

Extract `data/raw/IEEE-CIS Fraud Detection.zip` so the two CSVs are available at these paths.

- `data/raw/train_transaction.csv`
- `data/raw/train_identity.csv`

## Inspect or regenerate the processed data

Run the following command from the repository root to inspect the input tables and print the split statistics without exporting new files.
```
.\.venv\Scripts\python.exe -m src.data.data_preprocessing --inspect-only
```
To save file_summary.csv and column_audit.csv under results/data_audit/, run the following command.
```
.\.venv\Scripts\python.exe -m src.data.data_preprocessing --audit-only
```

To regenerate the output, move the existing directory `data/processed/` to a backup location before running:
```
.\.venv\Scripts\python.exe -m src.data.data_preprocessing
```

The script writes `processed_data.csv` under each of these directories:
- `data/processed/train/`
- `data/processed/validation/`
- `data/processed/test/`

To use the existing processed data, extract `processed_data.zip` inside each split directory.

## Streaming simulation, DGIM and Count-Min Sketch

See `docs/streaming.md` for the design and results and `docs/dgim.md` for the algorithm. Run from the repository root (on Windows, use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`):
```
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/python -m src.streaming.score_stream
.venv/bin/python -m src.streaming.stream_simulation
.venv/bin/python -m src.streaming.plot_streaming
```
`score_stream` requires the extracted processed CSVs and JDK 17. Results and figures are written to `results/streaming/`.

## Model evaluation and scalability experiments

See `docs/model_evaluation.md` and `docs/scalability.md`. Each script sets the Spark driver memory to 4 GB; run them one at a time on machines with 8 GB of RAM.
```
.venv/bin/python -m src.models.evaluate_models          # model selection on validation, final test evaluation (~40 min)
.venv/bin/python -m src.experiments.scalability         # 80 timed runs (~1 h 40 min)
.venv/bin/python -m src.experiments.plot_results        # figures in results/models/ and results/scalability/
```
