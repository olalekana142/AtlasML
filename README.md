# AtlasML

A local-first fraud detection platform: not only a model that scores transactions, but the engineering a model needs before it can be trusted. Data contracts, reproducible experiments, quality gates, promotion and rollback, versioned serving, monitoring and automated retraining, all running on one machine with no cloud bill.

It is a portfolio project, not a production system. The [status table](#what-is-verified-and-what-is-not) says exactly which parts have been run and which have only been written.

Built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset: 590,540 card transactions, 3.5% of them fraudulent.

![Architecture](docs/architecture.png)

## What it does

```
raw CSVs ─► ingest ─► data contract ─► time split ─► features ─► 5 candidate models
                                                                      │
              ┌───────────────────────────────────────────────────────┘
              ▼
   pick the best on validation ─► score once on the test period ─► quality gates
              │
              ▼
   better than the current champion? ─► register + promote ─► FastAPI serves it
                                                                      │
   retrain ◄─ drift or performance drop? ◄─ monitoring ◄─ prediction log + labels
```

## Results on the real data

Every figure in this section comes from one of three sources: `artifacts/training/last_run.json`, `artifacts/monitoring/` (both written by the pipeline), or a one-off analysis of the registered model, which is marked where it is used.

### Model comparison

Five candidates, same features, judged on the validation period:

| Candidate | PR-AUC | ROC-AUC | Training time |
|---|---|---|---|
| Prior baseline (predicts the fraud rate) | 0.035 | 0.500 | under 1 s |
| Isolation Forest (never sees labels) | 0.191 | 0.777 | 1.5 min |
| Logistic regression | 0.483 | 0.881 | 2 min |
| XGBoost | 0.665 | 0.940 | 6 min |
| **LightGBM** (selected) | **0.673** | **0.941** | 2 min |

### The selected model on the test period

118,108 transactions from the final 20% of the timeline, of which 4,064 are fraud. No model was fitted, calibrated or given its threshold on these rows.

| Metric | LightGBM | Logistic regression |
|---|---|---|
| PR-AUC | 0.531 | 0.405 |
| ROC-AUC | 0.903 | 0.859 |
| Recall at 80% precision | 0.340 | 0.182 |
| Fraud cost saved, against reviewing nothing | 51.8% | 43.1% |

The model offers two very different ways of working, and the review workload is the difference between them:

| Operating point | Threshold | Transactions flagged | Fraud caught | Precision |
|---|---|---|---|---|
| High precision (at least 80% of alerts genuine) | 0.613 | 1,661 (1.4%) | 1,380 of 4,064 (34.0%) | 0.831 |
| Lowest expected cost (the one the API uses) | 0.074 | 11,601 (9.8%) | 2,874 of 4,064 (70.7%) | 0.248 |

The high-precision row is from the one-off analysis. The cost-based row is in `last_run.json`.

### How "cost saved" is calculated

The cost model is two numbers in [configs/training.yaml](configs/training.yaml), and both are assumptions, not measurements.

| Event | Cost |
|---|---|
| A fraud that is not flagged | Its full transaction amount |
| Any flagged transaction, fraud or not | 10.00 for a manual review |
| A flagged fraud | Assumed to be stopped completely: review cost only |
| A flagged legitimate transaction | Review cost only. Customer friction is not priced |

On the test period, with the threshold chosen on validation:

| | Amount |
|---|---|
| Reviews: 11,601 at 10.00 | 116,010 |
| Fraud missed: 1,190 transactions | 178,031 |
| **Total with the model** | **294,041** |
| Total if nothing is reviewed (all 4,064 frauds succeed) | 609,934 |
| **Saved** | **51.8%** |

The threshold is low and precision modest because the average fraud is about 150 and a review costs 10, so reviewing several legitimate transactions to stop one fraud pays. A different review cost moves the threshold. The calculation is in [metrics.py](src/atlasml/evaluation/metrics.py) and can be reproduced from predictions and the two config values.

### The gap between validation and test

PR-AUC is 0.673 on validation and 0.531 on test, a fall of 0.142. The obvious explanation is that fraud patterns drifted. A one-off check of that explanation did not support it:

| Possible cause | Evidence | Verdict |
|---|---|---|
| Fraud became rarer or more common | Fraud rate 3.52% in train, 3.49% in validation, 3.44% in test | No |
| The inputs changed | Validation against test: 0 of 25 monitored fields over the PSI limit, largest PSI 0.04, score PSI 0.005 | No |
| Steady decay as time passes | PR-AUC by quarter of the test period: 0.521, 0.557, 0.486, 0.565 | No |
| The validation score is flattering | Early stopping, model selection, calibration and the threshold all used the validation period | Likely a large part |
| The link between inputs and fraud changed (concept drift) | Measured with a train-only model: the per-score-bin fraud rate shifts 2.9× the within-validation noise floor, concentrated at the top (the most fraud-like decile falls from 28% to 22% fraud). No further drift within the test period | Yes, but modest |

So the honest reading is this. The validation number is biased upwards, because several decisions were tuned on it. That is the reason the test period exists, and 0.531 is the number to quote. Concept drift also contributes, but modestly: a train-only model's score means slightly less on test than on validation — the shift is 2.9 times the within-validation noise floor and sits at the top of the score range, where the most fraud-like decile falls from 28% to 22% fraud. That weakened top-end signal is exactly what pulls PR-AUC down. There is no further drift within the test period, matching the flat per-quarter numbers. So the fall is mostly the tuning bias with a smaller, real concept-drift component ([measure_concept_drift.py](scripts/measure_concept_drift.py), using [concept_drift.py](src/atlasml/evaluation/concept_drift.py)). The time-based split did its job either way: it produced a lower and more believable estimate than the one the model was tuned on.

0.53 is also well short of the competition's best scores, which rely on card-level history features this project leaves out on purpose (see [Limits](#limits-stated-plainly)).

## The retraining loop, run end to end

This sequence was run on the real data, with training on the host. Every number below came out of it.

| Step | What happened |
|---|---|
| 1. Train as if only the first 80% of the data existed | LightGBM passed all six gates and became **version 1** (no champion to beat) |
| 2. Replay 3,000 later transactions through the API | 0 of 25 monitored fields drifted, score PSI 0.004. No retraining |
| 3. Replay 5,000 with drift injected | Monitoring found 12 of 25 fields drifted, score PSI 2.07, and the share flagged rose from 11% to 43% |
| 4. The monitoring flow starts retraining on all the data | The new model beat the champion on a holdout neither had been fitted on. Promoted as **version 2** |
| 5. The API picks up version 2 | No restart. The next response was stamped `"model_version": "2"` |
| 6. Roll back, then forward again | One command each way; the API followed both times |
| 7. Replay 3,000 normal transactions against version 2 | No drift. Live PR-AUC 0.536, in line with the 0.531 measured in testing |

### Model lineage: who saw which rows

This is the question the promotion decision depends on. `TransactionDT` is in seconds; days are counted from the start of the data, which spans days 1 to 183.

| Rows, by position in time | Days | Version 1 | Version 2 |
|---|---|---|---|
| First 56% | 1 to 94 | Train | Train |
| 56% to 64% | 94 to 110 | Validation | Train |
| 64% to 70% | 110 to 121 | Its own test | Train |
| 70% to 80% | 121 to 141 | Its own test | Validation |
| Final 20% | 141 to 183 | **Never seen** | **Never seen** |

Exact boundaries (`train_end` / `validation_end` / `data_end`), as stored with each model version: version 1 is 8,121,466 / 9,466,279 / 12,192,842; version 2 is 10,437,996 / 12,192,842 / 15,811,131. Each version is tagged in the registry with these boundaries, its dataset SHA-256, its DVC dataset hash and the git commit it was trained at ([model_lineage.py](src/atlasml/lineage/model_lineage.py)); the two champions here were trained before DVC, so they carry a static note saying their exact Parquet predates versioning and is not recoverable.

Version 2's extra training data is the 56% to 80% span. That includes the period version 1 was originally tested on, which is what retraining means: labels that have since arrived become training data. It is also why the two models are **not** compared on version 1's old test period. They are compared on the final 20%, which neither model was fitted, calibrated or thresholded on:

| On the final 20% (118,108 rows) | Version 1 | Version 2 |
|---|---|---|
| PR-AUC | 0.473 | 0.531 |
| ROC-AUC | 0.878 | 0.903 |
| Expected cost per 1,000 transactions | 2,794 | 2,490 |

The pipeline enforces this. If a champion's data reaches into a candidate's test period, the comparison is refused and the champion stays ([training.py](src/atlasml/models/training.py), `champion_scorecard`; covered by an integration test).

Three caveats about that comparison:

- **The final 20% is untouched for fitting, but it is not single-use.** The dataset is static, so every full retrain is evaluated on the same last 20%. It was scored once before this demonstration (same model, same result to four decimals), and the replayed "live" traffic is sampled from it too. A real system gets a fresh later period with every retrain; this project cannot.
- **Version 2 has an advantage that is the point, not a flaw:** its training data ends at day 121 where version 1's ends at day 94, so it is closer in time to the holdout. The comparison shows that retraining on newer labels helped. It does not show that version 2 is a better algorithm.
- **One run, no confidence interval.** The difference of 0.058 is large against the promotion margin of 0.002, but its run-to-run and sampling variation has not been measured.

### What the drift experiment does and does not show

Four signals are monitored separately, because they mean different things:

| Signal | What it measures | Needs labels | In the drift run |
|---|---|---|---|
| Input drift | Has the distribution of the inputs changed? PSI per field against the model's reference sample | No | 12 of 25 fields over the limit |
| Prediction drift | Has the distribution of scores changed? | No | Score PSI 2.07 |
| Live performance | Is the model still right? PR-AUC on labelled predictions | Yes | 0.40 against 0.57 expected |
| Data quality | Are requests breaking the contract? Rejections, counted by the API | No | Not exercised: the altered requests were still valid |

Read these with care:

- **The share flagged (11% to 43%) is a symptom, not a diagnosis.** It is a change in the model's output. On its own it could come from a changed population, a changed threshold or a changed model. Here the cause is known only because the drift was injected.
- **What was injected is input drift**: amounts multiplied by five and eleven fields no longer sent. The link between a transaction and its label was not changed, so this is not concept drift.
- **The labels are real; the delay is not.** Labels come from the dataset and are posted to `/feedback` immediately. In production a chargeback takes weeks, and for much of that time only the first two signals exist.
- **The 0.40 is a constructed number.** It is PR-AUC on 5,000 transactions (189 fraud) whose inputs were deliberately damaged and whose true labels were kept. It shows the performance monitor reacts. It is not an estimate of anything real, and with 189 positives it is not a precise one.
- **Retraining did not fix the injected drift.** The altered transactions exist only as requests, never in the training table. Version 2 is better because it saw more recent history. What the run demonstrates is the mechanism: detect, trigger, retrain, compare fairly, promote, hot-swap, roll back.

The API scored about 430 transactions per second through the batch endpoint on a laptop.

## The nine practices, and where each one lives

| Practice | How it is implemented | Code |
|---|---|---|
| Data contracts | Pandera schema for the table (types, ranges, allowed category values, null-rate limits). Pydantic schema plus a per-model field check at the API, which rejects unknown fields instead of ignoring them. | [validation.py](src/atlasml/validation/validation.py), [schemas.py](src/atlasml/serving/schemas.py) |
| Reproducible experiments | Config in YAML, fixed seeds, the dataset's SHA-256 and the split boundaries logged with every MLflow run, pinned library versions. The data pipeline is versioned with DVC, and every generated dataset gets a lineage manifest. | [configs/](configs/), [training.py](src/atlasml/models/training.py), [dvc.yaml](dvc.yaml), [manifest.py](src/atlasml/lineage/manifest.py) |
| Model comparison | A do-nothing baseline, logistic regression, an Isolation Forest, LightGBM and XGBoost, on identical features and an identical validation period. | [candidates.py](src/atlasml/models/candidates.py) |
| Quality gates | Six absolute standards on the test period, including "must beat the simple baseline" and "must save money". A failing model is not even stored. | [gates.py](src/atlasml/evaluation/gates.py) |
| Model promotion | A candidate replaces the champion only if it is better on the same test rows. Promotion and rollback move registry aliases; nothing is copied or deleted. | [model_registry.py](src/atlasml/registry/model_registry.py) |
| Versioned inference | The API follows the registry's `champion` alias, hot-swaps without a restart, and stamps every response and log row with the model version. | [service.py](src/atlasml/serving/service.py), [app.py](src/atlasml/serving/app.py) |
| Monitoring | Every prediction is logged. Input drift and score drift (PSI), live performance once labels arrive, latency. Prometheus metrics, alert rules and a Grafana dashboard. | [monitoring/](src/atlasml/monitoring/), [monitoring/](monitoring/) |
| Automated retraining | A Prefect flow runs monitoring and starts the training flow when the rules trigger. The retrained model faces the same gates as any other. | [pipelines/](pipelines/) |
| Testing in CI | 126 tests: hand-checkable unit tests, plus integration tests that train, gate, promote, roll back, serve, monitor and survive failures on synthetic data. | [tests/](tests/), [ci.yml](.github/workflows/ci.yml) |

## Guarding against leakage

Fraud models most often fail by looking better in testing than they are. Four rules are enforced in code, not just written down:

1. **The split is by time and is fixed first.** Train on the earliest 70%, validate on the next 10%, test on the final 20%. Rows sharing a boundary timestamp stay on one side.
2. **Everything learned is learned from the training period only**: category codes, value frequencies, which columns go missing together. One `FeatureBuilder` object is fitted once and reused for validation, test and live requests, so training and serving cannot disagree.
3. **The test period is used once.** Candidates are compared on validation. Only the winner is scored on test, with its threshold already frozen.
4. **Every feature is available at prediction time.** Each one is computable from a single incoming transaction. There are no aggregates over other rows, because serving them correctly needs a feature store.

A fifth guard covers promotion: a champion is only compared with a challenger on rows the champion was never fitted on. If that is not possible, the comparison is skipped and the champion stays.

## Measuring what matters

Accuracy is not reported anywhere: a model that never flags anything scores 96.5% on this data.

| Metric | Why |
|---|---|
| PR-AUC | Ranking quality when the positive class is rare. Used to select the model. |
| ROC-AUC | For comparison with published results. |
| Precision, recall, F1 | At the chosen threshold. |
| Recall at 80% precision | "How much fraud can we catch if four in five alerts must be real?" |
| Expected cost | A missed fraud costs its amount. Every alert costs a 10.00 review. The decision threshold is the one that minimises this on the validation period. Worked through [above](#how-cost-saved-is-calculated). |

## Quick start

Requires Python 3.10+ and about 8 GB of free memory for full training.

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]" -c deployment/constraints.txt

pytest                                 # 126 tests, about a minute, no data needed
```

To run on the real data, download the competition files from Kaggle (you must accept the competition rules) and unzip them into `data/raw/`. Then:

```bash
python -m atlasml.data.ingestion       # join the CSVs into one Parquet table
python -m pipelines.training_flow      # validate, train 5 candidates, gate, promote (about 12 minutes)

uvicorn api.main:app --port 8000       # serve the champion: http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db    # browse the experiments
```

Score a transaction:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"TransactionDT": 86400, "TransactionAmt": 49.99, "ProductCD": "W", "card4": "visa"}'
```

```json
{"request_id": "8bfc1949-…", "transaction_id": null, "fraud_probability": 0.0621,
 "flagged": true, "decision": "review", "threshold": 0.0578, "model_version": "1"}
```

That transaction is flagged even though nothing in it looks alarming, because almost every field is blank, and in this data blank fields are a fraud signal. Send a field the model does not know and the request is refused instead of being quietly scored without it:

```json
{"detail": "Request rejected by the data contract.", "problems": ["unexpected fields: address1"]}
```

### The full loop

```bash
# Replay unseen transactions against the API, then report their true labels
python scripts/simulate_transactions.py --rows 3000

# Imitate an upstream change: amounts multiplied, several fields no longer sent
python scripts/simulate_transactions.py --rows 5000 --drift

# Monitor; if drift or a performance drop is found, retrain and re-gate
python -m pipelines.monitoring_flow

# Inspect or undo a promotion
python -m atlasml.registry.model_registry status
python -m atlasml.registry.model_registry rollback
```

### The supporting services in Docker

The supported layout on a laptop keeps the heavy step on the host and everything long-running in containers:

| Workload | Runs in |
|---|---|
| API, MLflow server, PostgreSQL, Prometheus, Grafana | Docker Compose |
| Monitoring job | Docker Compose (on demand) |
| Model training | Host Python environment, logging to the containerised MLflow |

```bash
docker compose up -d --build

# Train on the host against the stack (the API picks up the champion by itself)
MLFLOW_TRACKING_URI=http://localhost:5000 python -m pipelines.training_flow

# Send traffic, then run monitoring inside the stack
python scripts/simulate_transactions.py --rows 3000
docker compose --profile jobs run --rm monitor
```

| Service | Address |
|---|---|
| API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

**Why training is not containerised here.** Full training peaks at several gigabytes. The development machine has 15.5 GB in total and gives Docker 7.5 GB, shared with the rest of the stack. The one attempt to train inside the trainer container exhausted that and froze the Docker VM. Raising Docker's allowance would starve the host, so host training is the supported path. A `trainer` service still exists for machines with more memory; it is capped at 6 GB so that it fails alone, and it is **unverified**. To give it a chance of fitting, the container now caps model threads (`ATLASML_MAX_THREADS`, default 2) — each thread keeps its own working copy of the data, so fewer threads means less peak memory, at the cost of speed. The host leaves this unset and trains at the configured `n_jobs`, so its results are unchanged. Whether the cap is enough to fit 6 GB has not been retested, and the real memory peak has not been profiled.

The monitor container reports drift but does not start retraining (`--no-retrain`), for the same reason. Monitor-triggered retraining was verified on the host with `python -m pipelines.monitoring_flow`.

In Compose, MLflow and the prediction log use PostgreSQL. Outside it, both default to SQLite files, so nothing has to be running to train or test. The only difference is two environment variables: `MLFLOW_TRACKING_URI` and `DATABASE_URL`.

### Data versioning with DVC

Every training run already logs the SHA-256 of the table it read and its split boundaries, so any model can be traced to its data. On top of that, the data pipeline is versioned with [DVC](https://dvc.org), set up and run on this machine. DVC keeps the large data files out of git, stores a content hash of every input and output in `dvc.lock`, and can both reproduce a dataset from its raw sources and tell when anything has changed.

The one-time setup, step by step:

1. **Install DVC and initialise it.** DVC is a separate extra because it pulls in a large dependency tree.

   ```bash
   pip install -e ".[dvc]"
   dvc init
   ```

2. **Point DVC at local storage outside the repository**, so data objects never enter git and cannot be committed by accident.

   ```bash
   dvc remote add -d localstorage ../atlasml-dvc-storage
   ```

   This is versioning, not backup: the remote is a folder on the same disk.

3. **Version the raw inputs**, so the pipeline's entry point is pinned. DVC writes a small, git-tracked `*.dvc` pointer for each file and keeps the data itself out of git.

   ```bash
   dvc add data/raw/train_transaction.csv data/raw/train_identity.csv
   ```

4. **Reproduce the data pipeline from source and push the results.** `dvc repro` runs only the stages whose inputs changed and records every hash in `dvc.lock`.

   ```bash
   dvc repro ingest validate audit     # rebuild fraud_train.parquet from the raw CSVs
   dvc push                            # copy the cached outputs to the remote
   dvc status                         # "up to date" once everything is in sync
   ```

What this gives, and where it stops:

- **Reproducible from source.** `dvc repro` rebuilt `fraud_train.parquet` from the two raw CSVs, and `dvc status` reads clean afterwards. Re-running does nothing until an input, the code or a config actually changes.
- **Change detection is real.** Editing a stage's code or a config makes `dvc status` report that stage as changed, and `dvc repro` rebuilds just that stage and the ones downstream.
- **Clone-portable.** `dvc.lock` pins LF-normalised hashes, so a fresh clone or a Linux CI runner sees the pipeline as up to date rather than stale. (An earlier version pinned Windows CRLF hashes; that was found and fixed.)
- **Training is deliberately left out.** `dvc repro` is run only up to `audit`. The `train` stage promotes models in the MLflow registry, so it is run through the training flow, not reproduced blindly by DVC; `dvc.yaml` still declares it for completeness.
- **The remote is local.** GitHub-hosted CI runners cannot reach a folder on this disk, so the DVC pipeline is not yet exercised in CI. That needs a self-hosted runner or a reachable remote.

### Dataset lineage manifest

Each generated dataset gets a manifest that gathers its whole provenance into one auditable file, [artifacts/dataset_manifest.json](artifacts/dataset_manifest.json). The training flow writes it after validation, and it can also be produced directly:

```bash
python -m atlasml.lineage.manifest
```

It records the dataset's DVC output hash (read straight from `dvc.lock`), the DVC hashes and sizes of the raw inputs, the git commit and whether the working tree was dirty, the pipeline version, row and column counts, the class balance, a schema fingerprint, and the validation verdict by reference. Dataset *identity* (hashes, shape, schema fingerprint) is a pure function of the file's bytes; the generation timestamp and git commit live in a separate block, so two datasets can be compared on identity without that noise. The manifest describes a dataset only — it never touches the model registry, and it does not repoint the lineage of models already trained.

One honest gap it exposes: the exact Parquet the currently registered models were trained on predates this DVC setup and was overwritten when the pipeline was re-run, so it cannot be recovered or compared value-by-value. Versioning the data is what stops that from happening again.

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one transaction |
| `POST /predict/batch` | Score up to 1,000 |
| `POST /feedback` | Report true outcomes for earlier transactions |
| `GET /model` | Serving version, threshold, training data hash, test scorecard |
| `GET /model/schema` | Fields the serving model accepts |
| `GET /health` | Liveness and loaded version |
| `POST /admin/reload` | Check the registry for a new champion now |
| `GET /metrics` | Prometheus metrics |

## Repository layout

```
configs/            data, model, training and monitoring settings (YAML)
src/atlasml/
  data/             ingestion, loading, time-based splits
  validation/       the data contract
  features/         leakage-safe feature builder
  models/           candidates, the packaged FraudModel, the training pipeline
  evaluation/       metrics, cost model, quality gates, promotion rules
  tracking/         MLflow helpers
  registry/         champion / previous aliases, promote, rollback
  serving/          request schemas, model service, FastAPI app
  monitoring/       prediction log, drift, Prometheus metrics, monitoring job
pipelines/          Prefect flows: training, monitoring and retraining
api/                uvicorn entry point
scripts/            dataset profile and audit, transaction simulator, concept-drift measurement, model-lineage backfill
tests/              unit and integration tests
deployment/         Dockerfile, pinned versions, database init
monitoring/         Prometheus config and alerts, Grafana dashboard
docs/               project walkthrough and diagrams
```

The reasoning behind each decision is in [docs/project-walkthrough.md](docs/project-walkthrough.md).

## What is verified, and what is not

"Run" means it was executed on the real data and the output inspected. "Tested" means an automated test covers it.

| Capability | Evidence | Status |
|---|---|---|
| Ingestion, data contract, audit | Run on the full dataset; contract unit-tested | Verified |
| Leakage-safe features | Run; tests for train-only fitting and for a single request matching its batch row | Verified |
| Five-candidate training and comparison | Run several times; the full-data result reproduced to four decimals | Verified |
| Quality gates and promotion rules | Run; each rule unit-tested, including the refusal of an unfair comparison | Verified |
| MLflow tracking and registry | Run on SQLite and on a server backed by PostgreSQL | Verified |
| API: contract, versioned responses, hot-swap, rollback | Run locally and in Compose; 24 integration tests | Verified |
| Prediction log and feedback | Run on SQLite and PostgreSQL | Verified |
| Drift monitoring | Run on normal and injected traffic; PSI and the rules unit-tested | Verified, on simulated traffic |
| Monitor-triggered retraining | Run once on the host: trigger, retrain, compare, promote | Verified on the host only |
| Prometheus and Grafana | Stack run; scrape target up, nine alert rules loaded, dashboard provisioned | Verified to load. No alert was observed firing |
| Compose stack as a whole | Run with host-side training | Verified |
| Training inside the trainer container | One attempt out of memory; model threads can now be capped (`ATLASML_MAX_THREADS`, default 2 in the trainer) to lower peak memory, but the run was not retested | **Not verified** |
| Retraining started from the monitor container | Switched off | **Not verified** |
| GitHub Actions workflow | Repository pushed; CI runs Ruff and the unit tests on every push, green so far | Verified |
| DVC data pipeline | Initialised with a local remote; raw inputs versioned; ingest → validate → audit reproduced from source and pushed; change detection and a clone-portable lock confirmed. Train stage not DVC-reproduced, by design | Verified (data stages) |
| Dataset lineage manifest | Written by the training flow and runnable directly; unit-tested | Verified |
| Model→dataset lineage | Training tags each new version with its dataset hash, DVC hash, git commit and split boundaries; the two pre-DVC champions were backfilled with a static note; the tag builder is unit-tested | Verified |
| Concept drift, validation vs test | Measured on the real data with a train-only model: per-bin fraud-rate shift 2.9× the within-validation noise floor, concentrated in the top decile, with no further drift within test; the metric is unit-tested | Verified |
| Behaviour when MLflow is down or a model file is missing | The loaded model keeps serving; a missing new artifact is skipped; with no model yet, the caller gets a clean error. Integration-tested | Verified |
| A promotion interrupted halfway | Two alias updates that are not atomic. Tested: an interrupted promotion leaves the old champion in service and a retry completes it | Verified |
| Load, concurrency, long-running stability | Nothing beyond the simulator | **Not verified** |

## Limits, stated plainly

- **One dataset, replayed.** "Live traffic" is the held-out period sent by a simulator, and drift is injected on purpose. Real drift is slower and messier, and real labels are late.
- **The holdout is reused.** With a static dataset, every full retrain is judged on the same final 20%. See [model lineage](#model-lineage-who-saw-which-rows).
- **No cross-row features.** Card-level velocity features are what win this competition. They are left out because serving them correctly needs a feature store, and a leaky shortcut would undermine the point of the project.
- **Costs are assumptions.** The 10.00 review cost and "a missed fraud costs its amount" are stated in `configs/training.yaml`, not measured, and false alarms carry no customer cost.
- **No uncertainty estimates.** Metrics are single runs without confidence intervals.
- **Single node.** SQLite or one PostgreSQL container, one API process.
- **Alert rules fire in Prometheus only.** No Alertmanager is wired up.

## What comes next

In order, and none of it adds a new tool:

1. Make the DVC data pipeline runnable in CI — a self-hosted runner or a reachable remote — since the current remote is a folder on the development machine.
2. Confirm the trainer container fits a laptop. Model threads are now capped (`ATLASML_MAX_THREADS`), but the full run has not been retested against the 6 GB limit and the real memory peak has not been profiled. (Column projection buys little here: almost every column is a used feature, and the loader already stores them as 32-bit floats without a double copy.)

## Data and licence

The dataset belongs to its providers and is governed by the Kaggle competition rules. It is not included in this repository.
