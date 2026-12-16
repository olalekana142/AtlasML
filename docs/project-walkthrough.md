# AtlasML: project walkthrough

AtlasML is a local-first fraud detection platform. The goal is not only to train a model that finds fraud, but to build the engineering around it that a production system needs: data contracts, reproducible experiments, quality gates, model promotion, versioned serving, monitoring and automated retraining.

This document explains what has been built, the decisions behind it, and what it does not yet do. It is written so that someone who has never seen the repository can follow the reasoning.

**Status:** the platform runs end to end on the real data: ingestion, data contract, training of five candidates, quality gates, promotion, a versioned API, prediction logging, drift monitoring, automated retraining and rollback. Model results are in [section 8.6](#86-results) and the end-to-end demonstration in [section 10.1](#101-the-loop-demonstrated).

## Contents

1. [The problem](#1-the-problem)
2. [The dataset](#2-the-dataset)
3. [How success is measured](#3-how-success-is-measured)
4. [Architecture](#4-architecture)
5. [The data foundation](#5-the-data-foundation)
6. [What the data told us](#6-what-the-data-told-us)
7. [Guarding against leakage](#7-guarding-against-leakage)
8. [From data to a decision](#8-from-data-to-a-decision)
9. [Serving](#9-serving)
10. [Monitoring and automated retraining](#10-monitoring-and-automated-retraining)
11. [Tools and why each was chosen](#11-tools-and-why-each-was-chosen)
12. [Repository layout](#12-repository-layout)
13. [How to run it](#13-how-to-run-it)
14. [Testing](#14-testing)
15. [Limits and next steps](#15-limits-and-next-steps)

## 1. The problem

Given transaction and identity information, estimate the probability that a transaction is fraudulent, and make decisions that balance catching fraud against raising false alarms.

Technically this is binary classification. In practice it is a cost-sensitive decision problem with three properties that shape every design choice:

- **Fraud is rare.** About 3.5% of transactions are fraudulent. A model that labels everything "legitimate" is 96.5% accurate and useless.
- **Mistakes have different costs.** A missed fraud costs roughly the transaction amount. A false alarm costs a manual review and an annoyed customer.
- **Time matters.** Fraud patterns change. A model must be judged on transactions that happen *after* the ones it learned from, because that is how it will be used.

## 2. The dataset

We use the **IEEE-CIS Fraud Detection** dataset, provided through the Kaggle competition of the same name. It contains real e-commerce transactions.

| | |
|---|---|
| Transactions | 590,540 |
| Fraudulent | 20,663 (3.5%) |
| Time covered | 182 days |
| Columns after joining | 435 |
| Transactions with identity data | 144,233 (24.4%) |

It comes as two files: a transaction table (amount, card, address, and several hundred engineered features) and an identity table (device and network details) that exists for only about a quarter of transactions.

**Why this dataset.** We compared it with three alternatives:

| Dataset | Why it was not chosen |
|---|---|
| Credit Card Fraud (ULB) | Covers only two days and its features are anonymised by PCA, so there is no room for time-based validation or drift work |
| PaySim | Synthetic, and its balance columns leak the label |
| Sparkov | Synthetic, so the fraud patterns are simpler than real ones |

IEEE-CIS is the only one that makes every challenge on our list real: six months of data allows proper time-based splits and real drift, and the mix of card, address and device fields makes leakage prevention a real problem.

**The data is not in this repository.** It must be downloaded from Kaggle after accepting the competition rules, and placed in `data/raw/`. The competition's test files have no labels, so we do not evaluate on them; they are kept as a source of unlabelled traffic for the transaction simulator planned later.

## 3. How success is measured

| Metric | Why it matters |
|---|---|
| PR-AUC | Measures performance on the rare fraud class |
| ROC-AUC | Measures how well the model ranks transactions |
| Precision | Of the transactions flagged, how many are really fraud |
| Recall | Of the real fraud, how much is caught |
| F1 | Balance between precision and recall |
| Recall at fixed precision | Detection performance under an operational constraint |
| Expected cost | Estimated financial impact of missed fraud and false alarms |

Accuracy is not a primary metric, for the reason given above.

Two rules go with these metrics. First, the decision threshold is chosen on a validation period and then frozen before the test period is looked at. Second, because the objective is a *probability* and expected cost depends on it, the model's probabilities are calibrated and a calibration table is logged with every selected model.

## 4. Architecture

The model lifecycle the platform implements:

![Model lifecycle flow](pipeline-flow.svg)

In words: raw data is validated and turned into features. A training pipeline produces candidate models and logs every run. Each candidate is evaluated, and only one that meets the promotion criteria enters the model registry and is served through an API. Predictions are logged, monitored for drift, and drift can trigger retraining. CI/CD runs the tests and controls deployment.

A broader, layered view of the same idea is in [architecture.png](architecture.png).

## 5. The data foundation

```mermaid
flowchart TD
    A["train_transaction.csv"] --> C["DuckDB ingestion"]
    B["train_identity.csv"] --> C
    C --> D["Structural checks"]
    D --> E["LEFT JOIN on TransactionID"]
    E --> F["fraud_train.parquet"]
    F --> G["PyArrow batch reader"]
    G --> H["Pandera validation"]
    H --> I["Validation report"]
    F --> J["Profile: describes the data"]
    F --> K["Audit: judges the data"]
```

There are four pieces. Each one writes a JSON report, so every run leaves a record.

### 5.1 Ingestion

**File:** [`src/atlasml/data/ingestion.py`](../src/atlasml/data/ingestion.py)
**Output:** `data/processed/fraud_train.parquet` and `fraud_train.ingestion.json`

Ingestion turns the two raw CSV files into one trusted table that everything else reads.

| Decision | Reason |
|---|---|
| Use DuckDB, not pandas | The transaction file is about 650 MB of CSV with 394 columns. DuckDB streams it from disk under a memory limit and expresses the checks and the join as SQL |
| Check before writing | Structural checks run on the raw files first. Broken source data stops the run instead of producing a plausible-looking table |
| LEFT JOIN, not INNER JOIN | Only 24% of transactions have identity data. An inner join would silently discard the other 76% |
| Add a `_has_identity` flag | It separates "no identity record" from "identity record with empty fields", which turned out to matter (see section 6) |
| Read the whole CSV to infer types | Many columns are empty for thousands of rows; sampling only the top of the file would guess their types wrongly |
| Write to a temporary file, then rename | A crash mid-write can never leave a half-written table in place |
| Parquet with ZSTD compression | Columnar, typed, and about 58 MB on disk compared with about 680 MB of CSV |

The structural checks are: no duplicate transaction IDs in either file, no missing IDs, no missing or non-binary labels, and no missing or negative amounts or times. All passed.

### 5.2 Validation

**File:** [`src/atlasml/validation/validation.py`](../src/atlasml/validation/validation.py)
**Output:** `data/processed/fraud_train.validation.json`

Validation checks the Parquet table against a **data contract** written with Pandera.

It may look like a repeat of the ingestion checks, but the two answer different questions. Ingestion asks whether the *source files* are sound enough to join. Validation asks whether *the table the model reads* honours the contract. The same contract guards the table every time the training flow runs, and a matching one guards requests arriving at the API, where no ingestion step has run.

| Decision | Reason |
|---|---|
| Declare rules as a Pandera schema | Rules are written once, in one place, and are easy to read and test |
| Read in batches of 50,000 rows with PyArrow | Memory use stays flat however large the file grows |
| Read only the columns under contract | Faster, and the other columns are not needed for these checks |
| Collect all failures before reporting | Someone fixing the data sees every problem in one run |
| `strict=False` | The contract is being built up gradually; a column not yet listed is not an error |
| `coerce=False` | A wrong type should be reported, not silently converted |
| Exit with code 1 on failure | A pipeline or CI job can stop on a broken contract |

The contract has two kinds of rule:

- **Row rules.** The four core columns (`TransactionID`, `isFraud`, `TransactionDT`, `TransactionAmt`) must be present, non-null and in range. Five categorical fields with a small, stable vocabulary (`ProductCD`, `card4`, `card6`, `M4`, `DeviceType`) may only hold the values the model was built on.
- **Batch rules.** The share of missing values in a column, checked over the whole file against limits in `configs/data.yaml`. No single row can break this rule; a feed that silently stops populating a field does. The limits come from the audit: the observed rate plus headroom, for one representative column per missingness family.

### 5.3 Profile

**File:** [`scripts/profile_dataset.py`](../scripts/profile_dataset.py)
**Output:** `artifacts/data_profile.json`

The profile *describes* the data without judging it: for every column, its type, missing count, approximate number of distinct values, and (for numbers) minimum, maximum, mean and standard deviation. All of it is computed in a single pass over the file.

Distinct counts here are approximate by design, which is fast but a few percent off. We noticed this when the profile reported more distinct transaction IDs than there are rows. That is acceptable for a description, and it is the reason exact questions go to the audit.

### 5.4 Audit

**File:** [`scripts/audit_dataset.py`](../scripts/audit_dataset.py)
**Output:** `artifacts/data_audit.json`

The audit *judges* the data against explicit checks and thresholds. It answers seven questions:

1. Integrity: are IDs unique, labels binary, amounts and times sane? (exact counts)
2. Does a column's missingness depend on the fraud label?
3. Which columns are missing together, and which of those patterns are near-identical?
4. Which columns are constant or near-constant?
5. What do the categorical columns contain?
6. Is the `_has_identity` flag present and consistent?
7. Which columns need a manual feature review, and why?

| Principle | How it is enforced |
|---|---|
| No leakage from the future | Anything that uses the fraud label is computed on the earliest 80% of rows by time only |
| Exact, not approximate | Every count is exact |
| Reproducible | The report records a SHA-256 hash of the input and the full configuration, and contains no timestamps. Two runs on the same file produce byte-identical reports |
| Thresholds are configuration | Every cut-off is in one configuration block, can be overridden from a file, and is copied into the report |
| Usable as a gate | The script exits with code 1 if any check fails |
| The audit recommends, a person decides | Nothing is dropped automatically; columns are listed for review with the reason |

## 6. What the data told us

All 14 integrity and identity-flag checks passed. Beyond that, the audit produced findings that shaped how the features are built.

**Missing data is the dominant feature of this dataset.** 214 of the 435 columns are missing in at least half the rows. But the missingness is highly structured: the 69 distinct missing-value patterns collapse into 23 families of columns that are missing together. That means data-contract rules about allowed null rates can be written per family, not per column.

**Whether a field is filled in is itself a fraud signal.** Measured on the training period only:

| Columns | Missing for legitimate | Missing for fraud |
|---|---|---|
| Identity block (134 columns: `id_*`, device fields, `V167`–`V278`) | 76–80% | 45–58% |
| Billing address (`addr1`, `addr2`) | 10% | 37% |
| `M6` match flag | 29% | 58% |
| `M1`–`M3`, `D11`, `V1`–`V11` | about 50% | about 72% |

Fraud is *more* likely when identity data is present and *more* likely when the billing address is absent. The consequence: filling gaps with an average would erase real signal, so "this field was missing" indicators are kept as features.

**Other findings:**

- No column is constant. 30 are near-constant (one value covers at least 99% of non-null rows). They are flagged for review, not dropped, because a rare value can be exactly the fraud signal.
- Six categorical columns have too many values to one-hot encode, led by `DeviceInfo` with 1,786.
- 16 columns contain negative values (several of the `D` time-delta columns and some `id_` columns), which need to be understood before use.
- Label-dependent missingness affects 240 columns but only 14 families. Reporting it per family cut the manual review list from 273 columns to 63.

## 7. Guarding against leakage

Suppose we calculated the average transaction amount using the whole dataset and then split it into training and test sets. That average would contain information from the test period, which the model could not have known in real life. The evaluation would look better than real-world performance. This is **data leakage**, and in fraud detection it is the most common way to produce a model that looks excellent and fails in production.

Four rules prevent it, and each is enforced by code that has a test:

| Rule | Where it is enforced |
|---|---|
| Fix the time-based split before fitting any preprocessing | `data/splits.py` computes the boundaries first; everything downstream receives already-split tables |
| Learn imputations, encodings and other parameters from training data only | `FeatureBuilder.fit()` is called once, with the training period. A test changes later rows and checks that nothing learned moves |
| Keep the final test period untouched until the final evaluation | Candidates are compared on validation. Only the selected one is scored on test, with its threshold frozen |
| Use only features available at prediction time | Every feature is computed from one transaction. A test checks that a single JSON request produces the same features as that row inside a training batch |

**The split.** Rows are ordered by `TransactionDT` and cut 70 / 10 / 20 into train, validation and test (413,378 / 59,054 / 118,108 rows). The validation period has three jobs: stopping the boosted models early, calibrating probabilities, and choosing the decision threshold. The audit's label statistics used the earliest 80%, which is exactly train plus validation, so the test period influenced nothing.

## 8. From data to a decision

### 8.1 Features

`src/atlasml/features/builder.py` turns the 435 raw columns into 493 features:

- **Numeric columns** pass through. Missing stays missing: tree models handle it natively.
- **Categorical columns** become integer codes ordered by training frequency. Rare values share an "other" code, and so does a value never seen in training, so a new category cannot crash the API.
- **Frequency features** for high-cardinality fields such as `card1` and `DeviceInfo`: how common was this value in training?
- **Missing-value indicators**, one per group of columns that go missing together (54 groups). This is the audit's main finding put to work.
- **Time and amount**: hour of day, day of week, log amount, cents.

`_has_identity` was an open question in milestone 1: it is a strong signal, but is it available at prediction time? The answer was to stop using the stored column and derive the flag from whether any identity field is present in the request. It agrees with the stored column on 100% of rows, and it can never be unavailable.

What is deliberately absent: features that need other rows, such as "this card's spend in the last hour". They are the strongest features for this dataset, and computing them in a notebook is easy. Serving them correctly needs a feature store that answers the same question at request time. Without one they are a leak, so they are a later milestone.

### 8.2 Candidate models

| Candidate | Why it is there |
|---|---|
| Prior baseline | Predicts the fraud rate for everyone. Defines "no skill" |
| Logistic regression | The simple, explainable model. Anything more complex must beat it by a margin |
| Isolation Forest | An anomaly detector that never sees a label. Answers "is fraud just unusual transactions?" |
| LightGBM | Gradient-boosted trees, leaf-wise |
| XGBoost | Gradient-boosted trees, depth-wise |

All five use the same features and are judged on the same validation period. Fraud rows are up-weighted during training, which makes the model pay attention to them but distorts its probabilities, so the selected model's scores are mapped back to real probabilities with isotonic regression fitted on the validation period.

### 8.3 The decision threshold

A probability is not a decision. The threshold is chosen by cost: a missed fraud costs its amount, and every flagged transaction costs a 10.00 manual review. `choose_threshold` evaluates every possible cut-off in one sorted pass and takes the cheapest. Both cost figures are assumptions, written in `configs/training.yaml` so that changing them is a one-line diff.

### 8.4 Quality gates and promotion

Two questions, asked in order (`src/atlasml/evaluation/gates.py`):

1. **Is it good?** Six absolute standards on the test period: minimum PR-AUC, ROC-AUC and recall at 80% precision; a Brier score clearly better than guessing the base rate; a minimum PR-AUC lift over logistic regression; and a minimum share of fraud cost saved. A model that fails is rejected even if there is nothing to compare it with, and its files are not stored.
2. **Is it better?** If a champion exists, the candidate must beat its PR-AUC by a margin on the same test rows without costing more.

The comparison has a fairness guard. If the champion was fitted on data that reaches into the candidate's test period, it has seen the answers, so no comparison is made and the champion stays.

Both functions are pure: numbers in, verdict and reasons out. The verdict that is logged is the one that was acted on.

### 8.5 Tracking and the registry

Every candidate is an MLflow run with its parameters, split boundaries, dataset hash and validation scorecard. The selected run also carries the test scorecard, the gate verdicts, feature importances and the model.

A promoted model becomes a numbered version of one registered model. Two aliases, `champion` and `previous`, point at versions. Promotion and rollback only move the aliases, so both are instant and reversible. Each version travels with two extra artifacts:

- a **decision policy**: threshold, cost assumptions, time boundaries, test scorecard;
- a **reference sample**: 20,000 validation-period rows with the model's scores, which is what drift monitoring later compares live traffic against.

### 8.6 Results

On the validation period:

| Candidate | PR-AUC | ROC-AUC |
|---|---|---|
| Prior baseline | 0.035 | 0.500 |
| Isolation Forest | 0.191 | 0.777 |
| Logistic regression | 0.483 | 0.881 |
| XGBoost | 0.665 | 0.940 |
| LightGBM (selected) | 0.673 | 0.941 |

The Isolation Forest result answers its question: fraud is not simply "unusual transactions". An unsupervised detector finds some of it, but the labels carry most of the signal. LightGBM and XGBoost are close; LightGBM trains three times faster.

The selected model on the test period, 118,108 transactions:

| Metric | Value |
|---|---|
| PR-AUC | 0.531 (logistic regression: 0.405) |
| ROC-AUC | 0.903 |
| Recall at 80% precision | 0.340 |
| Threshold chosen by cost | 0.074 |
| Precision / recall at that threshold | 0.248 / 0.707 |
| Share of transactions flagged | 9.8% |
| Expected cost | 294,041 against 609,934 for reviewing nothing: 51.8% saved |

The threshold looks low and the precision modest, and that is the cost model speaking: with a review costing 10.00 and the average fraud costing about 150, it pays to review several legitimate transactions to catch one fraud. A different review cost would move the threshold, which is why it is a configuration value and not a constant.

PR-AUC falls from 0.673 on validation to 0.531 on test. The first explanation that comes to mind is drift, and a check did not support it: the fraud rate is steady across the three periods (3.52%, 3.49%, 3.44%), none of the 25 monitored fields drifted between validation and test, and PR-AUC does not decline steadily through the test period (0.521, 0.557, 0.486, 0.565 by quarter). The likelier main cause is that the validation score is flattering: early stopping, model selection, calibration and the threshold were all tuned on it. That is why the test period exists, and why 0.531 is the number to quote. Whether the relationship between inputs and fraud also changed has not been measured. The README sets out the evidence.

## 9. Serving

`src/atlasml/serving/` is a FastAPI application built by a factory function, so tests can construct it against a temporary registry and database.

**The contract at the front door has two layers.** Pydantic checks the core fields, their types and their allowed values. Then the request is checked against the *loaded model's* own list of inputs: an unknown field or a wrongly typed value is rejected with a 422 that names it. Rejecting unknown fields is deliberate. Ignoring them would hide the day an upstream system renames `addr1` to `address1` and the model starts scoring every transaction with a blank address.

**Versioned inference.** The service follows the `champion` alias. It checks the registry every 30 seconds and swaps the model in memory when the alias moves; no restart, no dropped request. Every response and every log row names the version that produced it. If the registry is unreachable, the model already loaded keeps serving.

**Logging.** Each prediction is written to a database after the response is sent, so logging never adds latency. If the log is down, predictions still succeed and a counter that has an alert rule goes up. True outcomes arrive later through `/feedback` and are stored separately, because in real life a chargeback can take weeks.

## 10. Monitoring and automated retraining

A monitoring run (`src/atlasml/monitoring/job.py`) asks four questions about the serving model:

| Question | Evidence | Available |
|---|---|---|
| Have the inputs drifted? | PSI per monitored field against the reference sample | Immediately |
| Have the scores drifted? | PSI of the score distribution | Immediately |
| Is it still accurate? | Live PR-AUC on labelled predictions against the test PR-AUC | When labels arrive |
| Is it fast enough? | p95 latency from the prediction log | Immediately |

The first two are early warnings and the third is the truth, which is why all three are checked. Missing values get their own PSI bucket, because in this data a change in how often a field is blank matters as much as a change in its values.

The retraining decision is made by a small NumPy implementation of PSI that is unit-tested. Evidently produces a detailed HTML report alongside it for a person to read; it never decides anything.

`pipelines/monitoring_flow.py` closes the loop: when the rules trigger, it starts the training flow. **Retraining is automatic; replacement is not.** The retrained model faces the same gates and the same champion comparison as any other. Drift is a reason to look, not a reason to ship.

For operations, the API exposes Prometheus metrics (requests, latency, contract rejections, score distribution, decisions, serving version, and the latest drift results). `monitoring/` holds nine alert rules and a Grafana dashboard.

### 10.1 The loop, demonstrated

The whole cycle was run on the real data. Every figure here came from that run.

**Step 1: an older model.** Training was run with `--as-of-fraction 0.8`, as if the last fifth of the data had not happened yet. LightGBM won on validation, passed all six gates on its own test period (PR-AUC 0.567) and became version 1.

**Step 2: normal traffic.** The simulator replayed 3,000 transactions from the period after version 1's data and reported their labels.

| | Result |
|---|---|
| Monitored fields drifted | 0 of 25 |
| Score PSI | 0.004 |
| Live PR-AUC | 0.49 against 0.57 expected (above the 80% floor) |
| Retraining | Not triggered |

**Step 3: drifted traffic.** 5,000 transactions were sent with amounts multiplied by five and eleven fields no longer populated, imitating an upstream change.

| | Result |
|---|---|
| Share flagged for review | 43%, up from 11% |
| Monitored fields drifted | 12 of 25 |
| Score PSI | 2.07 |
| Live PR-AUC | 0.40 against 0.57 expected |
| Retraining | Triggered, for all three reasons |

**Step 4: retraining and the promotion decision.** The monitoring flow started the training flow on all the data. The comparison that decided promotion was made on the same 118,108 test rows, which version 1 had never been fitted on:

| | Version 1 (champion) | Retrained candidate |
|---|---|---|
| PR-AUC | 0.473 | 0.531 |
| ROC-AUC | 0.878 | 0.903 |
| Expected cost per 1,000 transactions | 2,794 | 2,490 |

The candidate was promoted as version 2. An earlier full-data training run, made before the registry was reset for this demonstration, produced the same test scorecard to four decimal places, which is the reproducibility the fixed seeds and pinned versions are there for.

**Step 5: serving.** The running API noticed the alias had moved and loaded version 2 without a restart. Rolling back with `python -m atlasml.registry.model_registry rollback` put version 1 back in service, and a second rollback restored version 2.

**Step 6: the new champion in service.** 3,000 more normal transactions: no drift, score PSI 0.006, live PR-AUC 0.536 against 0.531 expected.

**What this demonstration does not show.** The retrained model learned from more data, not from the drifted traffic: the injected drift exists only in the requests, not in the training table. In a real system the drifted transactions and their labels would flow back into the training data, and whether retraining helps would depend on what changed. What the demonstration does show is the mechanism: detection, trigger, retraining, a fair comparison, promotion, hot-swap and rollback, each recorded.

## 11. Tools and why each was chosen

| Tool | Role | Why |
|---|---|---|
| Python 3.11 | Language | Standard for ML work |
| DuckDB | Ingestion, profiling, audit, sampling | SQL over files larger than comfortable for pandas, with no server |
| Parquet, PyArrow | Storage and batch reading | Columnar, typed, compact; streams in fixed-size batches |
| Pandera | Data contract for tables | Declarative schemas that can be tested and reused |
| pandas, NumPy | In-memory tables | What the models and Pandera consume |
| scikit-learn | Baselines, calibration, metrics | The common interface every candidate follows |
| LightGBM, XGBoost | Boosted-tree candidates | The strongest model family for tabular data with many missing values |
| MLflow | Experiment tracking, model registry | Runs, artifacts and versioned models in one place; a SQLite file locally, a server in Compose |
| Prefect | Orchestration | Flows are plain Python, run without a server, and can be scheduled later without changes |
| FastAPI, Pydantic | Serving | Typed request validation and generated API documentation |
| SQLAlchemy | Prediction log | The same code writes to SQLite on a laptop and PostgreSQL in Compose |
| PostgreSQL | Prediction log and MLflow store in Compose | A real database where several containers write at once |
| Evidently | Drift report for people | A detailed HTML report without building one |
| Prometheus, Grafana | Operational metrics, alerts, dashboard | The standard pairing; both run as containers |
| Docker Compose | Local deployment | The whole stack with one command |
| DVC | Dataset and pipeline versioning (optional) | Ties a model to the exact data without putting data in git |
| Pytest, Ruff, GitHub Actions | Tests, linting, CI | Fast feedback on every change |

Two choices that go against a default:

- **pandas is held below version 3.** Evidently 0.7 imports an internal pandas function that pandas 3 removed. The pin is in `pyproject.toml` with the reason.
- **MLflow and Prefect usage statistics are switched off** in `src/atlasml/__init__.py`. Local-first includes not sending anything out.

Everything runs locally. There are no recurring cloud costs.

## 12. Repository layout

```
atlasml/
├── configs/                 data.yaml, model.yaml, training.yaml, monitoring.yaml
├── data/
│   ├── raw/                 Kaggle CSV files (not in version control)
│   └── processed/           fraud_train.parquet and its reports
├── artifacts/               dataset profile and audit, training and monitoring reports
├── src/atlasml/
│   ├── config.py            Paths, config loading, where MLflow and the database are
│   ├── data/                ingestion.py, loading.py, splits.py
│   ├── validation/          validation.py (the data contract)
│   ├── features/            builder.py (leakage-safe feature builder)
│   ├── models/              candidates.py, fraud_model.py, training.py
│   ├── evaluation/          metrics.py, gates.py
│   ├── tracking/            experiments.py (MLflow helpers)
│   ├── registry/            model_registry.py (promote, rollback)
│   ├── serving/             schemas.py, service.py, app.py
│   └── monitoring/          store.py, drift.py, service_metrics.py, job.py
├── pipelines/               training_flow.py, monitoring_flow.py (Prefect)
├── api/                     main.py (uvicorn entry point)
├── scripts/                 profile_dataset.py, audit_dataset.py, simulate_transactions.py
├── tests/                   unit/ and integration/
├── deployment/              Dockerfile, constraints.txt, postgres/init.sql
├── monitoring/              prometheus/ (config, alerts), grafana/ (dashboard)
├── docs/                    This document and the diagrams
├── docker-compose.yml       The whole stack
├── dvc.yaml                 The pipeline as DVC stages (optional)
└── pyproject.toml           Dependencies and tool settings
```

Reusable logic lives in the `atlasml` package. Orchestration lives in `pipelines/`. One-off tools live in `scripts/`.

## 13. How to run it

```bash
# 1. Create an environment and install the project
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]" -c deployment/constraints.txt

# 2. Run the tests and the linter (no data needed)
pytest
ruff check .

# 3. Download the IEEE-CIS data from Kaggle and unzip it into data/raw/

# 4. Build the training table, then describe and audit it
python -m atlasml.data.ingestion
python scripts/profile_dataset.py
python scripts/audit_dataset.py

# 5. Validate, train, gate and promote
python -m pipelines.training_flow

# 6. Serve the champion and send it traffic
uvicorn api.main:app --port 8000
python scripts/simulate_transactions.py --rows 3000

# 7. Monitor, and retrain if the rules say so
python -m pipelines.monitoring_flow

# 8. Look at the experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Or bring up everything, with PostgreSQL, an MLflow server, Prometheus and Grafana:

```bash
docker compose up -d --build
```

## 14. Testing

The suite has 103 tests and needs neither the dataset nor any running service. It uses a 6,000-row synthetic table with the same column names and a learnable fraud signal, and writes to temporary folders.

- **Unit tests** check the pieces against cases small enough to verify by hand: the split never lets a later moment into an earlier period; the cost-chosen threshold is never beaten by another cut-off; each quality gate can reject a model on its own; PSI is zero for identical data and large when a field stops being populated.
- **Integration tests** follow a model through its life: trained, gated, promoted, challenged by a retrain that is no better (rejected), challenged unfairly (comparison refused), replaced, rolled back. Then through the API: a valid request gets a versioned decision, ten kinds of bad request get a 422, a promotion is picked up without a restart, and the monitoring job reads what the API logged.

`.github/workflows/ci.yml` runs the linter and both suites on every push and pull request, then builds the Docker image.

## 15. Limits and next steps

**What this project does not claim**

- "Live traffic" is the held-out test period replayed by a simulator, and the drift is injected. Real drift is slower and less tidy.
- The cost figures are assumptions, not measurements.
- Nothing is load-tested, and everything runs on a single node.
- Alert rules are evaluated by Prometheus but not delivered anywhere; there is no Alertmanager.
- The Compose stack was verified with training run from the host against it (API, MLflow, PostgreSQL, Prometheus, Grafana and the monitoring container all worked together). Full training inside the trainer container was not completed: the Docker VM on the development machine had 7.5 GB, which is too little. The CI workflow has not run, because the repository has not been pushed, and the DVC pipeline file was checked for its stage graph only.

**Worth doing next**

1. **A feature store for cross-row features** (card-level velocity and history), with point-in-time correctness. This is where most of the remaining model performance is.
2. **Delayed labels in the simulator**, so that performance monitoring is exercised the way it would behave with a weeks-long chargeback delay.
3. **Shadow deployment**: score live traffic with a candidate before promoting it.
4. **Hyperparameter search** inside the training flow, tracked as nested MLflow runs.
5. **Alert delivery** through Alertmanager.
