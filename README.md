# ENSF612 - Group 5 - Project
## Scalable Streaming Financial Fraud Detection Using Large-scale Data Analytics
This project uses the labeled IEEE-CIS Fraud Detection dataset for model development.

## Setup

Use Python 3.13 and JDK 17. From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure JDK 17 is installed and JAVA_HOME is configured.

If Spark encounters a local hostname or binding error on macOS/Linux, run:

```bash
export SPARK_LOCAL_IP=127.0.0.1
export SPARK_LOCAL_HOSTNAME=localhost
```

Run all subsequent commands from the repository root with the virtual environment activated.

## Prepare the input files

The raw data is from the IEEE Computational Intelligence Society, IEEE-CIS Fraud Detection Dataset, Kaggle.
https://www.kaggle.com/competitions/ieee-fraud-detection/data

Extract `data/raw/IEEE-CIS Fraud Detection.zip` so the two CSVs are available at these paths.

- `data/raw/train_transaction.csv`
- `data/raw/train_identity.csv`

## Inspect or regenerate the processed data

Run the following command from the repository root to inspect the input tables and print the split statistics without exporting new files.
```
python -m src.data.data_preprocessing --inspect-only
```
To save file_summary.csv and column_audit.csv under results/data_audit/, run the following command.
```
python -m src.data.data_preprocessing --audit-only
```

To regenerate the output, move the existing directory `data/processed/` to a backup location before running:
```
python -m src.data.data_preprocessing
```

The script writes `processed_data.csv` under each of these directories:
- `data/processed/train/`
- `data/processed/validation/`
- `data/processed/test/`

To use the existing processed data, extract `processed_data.zip` inside each split directory.

## Streaming simulation, DGIM and Count-Min Sketch

See `docs/streaming.md` for the design and results and `docs/dgim.md` for the algorithm.

With the processed CSVs extracted, run:

```bash
python -m src.streaming.score_stream
python -m unittest discover -s tests -t .
```

The integration tests require the generated scored streams, which are not tracked in Git. See `docs/integration_testing.md` for verification details.

To reproduce the streaming analytics results:

```bash
python -m src.streaming.stream_simulation
python -m src.streaming.plot_streaming
```

Results and figures are written to `results/streaming/`.

## Model evaluation and scalability experiments

See `docs/model_evaluation.md` and `docs/scalability.md`. Run Spark experiments one at a time on machines with 8 GB of RAM.

Generate the training-only feature audit before evaluating corrected feature configurations:

```bash
python -m src.experiments.check_training_features
```

Model evaluation:

```bash
# Corrected large-feature evaluation
python -m src.models.evaluate_models --feature-policy training_only --feature-sets large

# Historical feature configurations
python -m src.models.evaluate_models --feature-policy original

# Feature selection sensitivity
python -m src.experiments.feature_selection_sensitivity
```

Scalability and distributed streaming experiments:

```bash
python -m src.experiments.scalability
python -m src.streaming.distributed_count_min
python -m src.streaming.stream_scoring_latency
```

Generate figures from saved results without retraining:

```bash
python -m src.experiments.plot_results
python -m src.streaming.plot_streaming
python -m src.streaming.stream_scoring_latency --plot-only
```

The scalability and streaming experiments retain the original feature policy. Corrected model evaluation results are stored separately under `results/models/training_only/`.

Back up existing experimental results before rerunning experiments. Scalability results are appended, while other scripts may overwrite existing outputs. The feature selection sensitivity script requires its existing output CSV to be moved before rerunning.
