# ENSF612 Group 5 Project
## Scalable Streaming Financial Fraud Detection

This project evaluates fraud classification on IEEE-CIS transactions and studies
processing cost, approximate alert counts and sample-based missed-fraud estimates.
The group implements DGIM, Count-Min Sketch and reservoir sampling. Spark MLlib
provides logistic regression (LR) and gradient boosted trees (GBT).

## Setup

Use Python 3.13 and JDK 17. Create the environment from the project root:

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` on macOS/Linux, then install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Set `JAVA_HOME` to the JDK installation directory and add its `bin` directory to
`PATH`. `java -version` should report version 17. Use the activated environment's
`python` for every command below. If PowerShell blocks activation, use
`.\.venv\Scripts\python.exe` in place of `python`. Recreate `.venv` on each machine.

The workflow exports CSV through Python's standard library. It does not require
a Hadoop server, `HADOOP_HOME` or `winutils.exe`. Spark uses its bundled Hadoop
Java libraries internally. Native Spark model serialization is replaced by a
recorded model recipe and a checked training refit.

If Spark cannot resolve the local hostname, set `SPARK_LOCAL_IP=127.0.0.1` and
`SPARK_LOCAL_HOSTNAME=localhost` in the environment before running it.

## Data

Obtain the labeled training tables from the [IEEE-CIS competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data)
under its access conditions. Sign in, open the competition data page, accept
any required access conditions and download the training tables. Extract the
archive until the two labeled input CSVs are available at:

- `data/raw/train_transaction.csv`
- `data/raw/train_identity.csv`

Use these commands from the project root:

```bash
python -m src.data.data_preprocessing --audit-only
python -m src.data.data_preprocessing
python -m src.experiments.check_training_features
```

If processed data is supplied as ZIPs, extract `processed_data.zip` inside each
of `data/processed/train/`, `validation/` and `test/` instead of exporting again.
The preprocessing export refuses to replace an existing processed directory;
back it up before regeneration. Source-table audits can be regenerated.

The chronological 60/20/20 split keeps timestamp ties together. Medium and large
feature selection uses only the training audit. Imputation, categorical encoding,
class weights and classifier fitting use training data; model and threshold
selection use validation. Test labels are used for offline evaluation only.
See [data preparation](docs/data_preprocessing.md).

## Models and experiments

Initial validation comparisons:

```bash
python -m src.models.baseline_and_logistic_regression
python -m src.models.gradient_boosted_decision_trees
```

Full model comparison, local Spark scaling and selected-model scoring latency:

```bash
python -m src.models.evaluate_models
python -m src.experiments.scalability
python -m src.streaming.stream_scoring_latency
python -m src.experiments.plot_results
```

Run Spark experiments one at a time. The full model-comparison, scalability and selected-model latency jobs request
a 4 GiB driver heap; initial small-model scripts use Spark's default heap.
`scalability` runs 80 fresh-process measurements; move its existing CSV before a
new full run because it appends results. Other experiments replace their output
files. Hardware and software are recorded in `results/environment.json`.

## Streaming summaries and sampling

The monitoring experiments use fixed small-feature models, separately from the
validation-selected models in the latency experiment. Both use train-fitted
preprocessing and a threshold calibrated to approximately 5% of validation rows.

```bash
python -m src.streaming.score_stream
python -m src.streaming.stream_simulation
python -m src.streaming.distributed_count_min
python -m src.streaming.reservoir_simulation
python -m src.streaming.plot_streaming
```

The scored streams contain 118,108 transactions per model, ordered by
`(TransactionDT, TransactionID)`. They can be regenerated and are excluded from
version control. Sampling uses known labels to simulate an offline analyst audit.

## Comparing timings

All recorded experiments ran on the machine in `results/environment.json`, but
each throughput or time measures a different span of work. Compare timings within
one experiment, not across experiments:

- `evaluate_models`: test scoring time includes reading and parsing the test CSV,
  scoring, and collecting labels and scores to the driver.
- `score_stream`: test scoring time includes scoring, sorting by arrival order
  and collecting the stream to the driver; the input is cached.
- `scalability`: fit time covers the cached training input; scoring time covers
  transform plus a Spark aggregation, with no collection to the driver.
- `stream_scoring_latency`: micro-batches read cached slices; the one-shot
  reference includes reading the test CSV.
- `distributed_count_min`: exact time covers a Spark `groupBy` count collected to
  the driver; sketch time covers per-partition sketches and their tree reduction.
- DGIM, sequential Count-Min and reservoir sampling: per-update time of the Python
  update loop only, excluding scoring and file I/O.

## Verification

After generating the scored streams, run:

```bash
python -m unittest discover -s tests -t . -v
```

## Documentation

- [Baseline and LR](docs/baseline_and_logistic_regression.md)
- [Initial GBT](docs/gradient_boosted_decision_trees.md)
- [Model evaluation](docs/model_evaluation.md)
- [Scalability](docs/scalability.md)
- [Component interfaces](docs/component_interfaces.md)
- [DGIM](docs/dgim.md)
- [Streaming summaries](docs/streaming.md)
- [Scoring latency](docs/streaming_latency.md)
- [Reservoir sampling](docs/reservoir_sampling.md)
- [References](docs/references.md)
