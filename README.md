# Fraud-Detection-CBA

Fraud teams trade false declines against missed fraud, usually without seeing what either one costs. This project trains fraud models of increasing sophistication on 24.9 million card transactions, compares them, and works towards the question that matters: **which model saves the most money?**

**This is V2.** Every model is trained twice, on raw transaction fields and on engineered history features, and a fourth model joins: an LSTM trained with focal loss. The dollar comparison comes in V3 (see [Roadmap](#roadmap)).

## Results

Test period: July 2018 to March 2020, about 3 million transactions that come after all the training data. "Headline" fraud leaves out two groups that single fields give away ([why](#which-fraud-counts)).

**Do engineered features help?** PR-AUC on headline fraud:

| Model | Raw | Engineered | Change |
|---|---:|---:|---:|
| Logistic regression | 0.275 | 0.284 | +0.009 |
| XGBoost | 0.513 | 0.601 | **+0.089** |
| LSTM | **0.618** | 0.600 | −0.019 |
| LSTM, focal loss | 0.473 | 0.528 | +0.055 |
| *Flagging at random* | *0.002* | | |

Every variant at its operating threshold, headline fraud:

| Model | Features | Recall | Precision | False alarms per catch | Caught at 5:1 | Training |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | raw | 81.1% | 0.78% | 127 | 46.5% | 26 s |
| | engineered | 81.3% | 1.28% | 77 | 50.3% | 60 s |
| XGBoost | raw | 82.9% | 2.81% | 35 | 61.3% | 3.6 min |
| | engineered | 77.4% | **7.58%** | **12** | 68.9% | 9.3 min |
| LSTM | raw | 83.0% | 4.99% | 19 | **72.8%** | 38 s (GPU) |
| | engineered | 77.9% | 6.49% | 14 | 70.8% | 49 s (GPU) |
| LSTM, focal loss | raw | 85.4% | 0.80% | 125 | 55.6% | 26 s (GPU) |
| | engineered | 79.4% | 2.64% | 37 | 61.3% | 51 s (GPU) |

- **Recall and precision** are measured at each variant's operating threshold, which was set on validation data to catch 80% of headline fraud. Test recall therefore isn't exactly 80%.
- **Caught at 5:1** is the dataset authors' benchmark: the share of fraud caught while allowing at most five false alarms per caught fraud. They report 76.1% for XGBoost with 46 engineered features and 85.0% for their best transformer.
- **Training time** excludes loading the data and scoring the test set. Logistic regression and XGBoost train on a laptop CPU (Ryzen 7 PRO 6850U), the LSTMs on an RTX 4070.

**Engineered features help the models that cannot see history.** XGBoost gains the most: its PR-AUC rises by 0.089 to match the LSTM, and it raises a third as many false alarms per catch as before. Logistic regression gains little, because a linear model gets little out of these features. Every model is more precise at its operating threshold with engineered features, though thresholds set on validation data catch a little less fraud on test.

**The LSTM does not gain.** It already reads the card's last 128 transactions, and on test the engineered version scores slightly lower (0.600 against 0.618), although on validation it scored higher (0.608 against 0.590). With one training run per variant and only 266 headline frauds in validation, the difference is within noise. **The hypothesis that engineered features improve PR-AUC for every model is therefore not confirmed for the LSTM.**

**Focal loss does worse than weighted cross-entropy** on both feature sets, at the same network, batch size and learning rate. Whether it is cheaper at its cost-optimal threshold is V3's question; on V2's measures it trails.

The raw LSTM (0.618) beats V1's (0.596). It has the same network, batch size and learning rate, retrained on a GPU with bfloat16 mixed precision. With one run each, that gap may be noise too.

<details>
<summary>The same variants on all fraud, easy cases included</summary>

| Model | Features | PR-AUC | Recall | Precision | Caught at 5:1 |
|---|---|---:|---:|---:|---:|
| Logistic regression | raw | 0.542 | 92.1% | 2.14% | 78.5% |
| | engineered | 0.584 | 92.1% | 3.47% | 82.2% |
| XGBoost | raw | 0.768 | 92.7% | 7.34% | 87.9% |
| | engineered | 0.800 | 89.1% | 18.77% | 90.1% |
| LSTM | raw | 0.831 | 92.1% | 12.48% | 90.8% |
| | engineered | 0.804 | 88.8% | 16.22% | 88.6% |
| LSTM, focal loss | raw | 0.678 | 93.2% | 2.10% | 81.1% |
| | engineered | 0.691 | 88.1% | 6.85% | 80.7% |

Same thresholds as above.

</details>

## Run it

You need Docker with Compose, and about 25 GB of free disk. The loaded database takes about 9 GB: 4.8 GB of transactions and 3.7 GB of engineered features.

First, create a `.env` file with a password for the database. There is no default, so nothing starts without it:

```bash
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)" > .env
```

Git ignores `.env`, so the password stays on your machine. [`.env.example`](.env.example) shows the format if you would rather write it by hand. Postgres only reads the password when it creates the database; [COMMANDS.md](COMMANDS.md#change-the-database-password) shows how to change it later.

Then start the app and load the data:

```bash
docker compose up -d --build                     # database, migrations, API, frontend
docker compose --profile load run --rm loader    # once: download and load the 24.9M transactions and their features
```

- App: <http://localhost:8080>
- API docs: <http://localhost:8000/docs>

The comparison pages work without loading the data, because trained models and their metrics are in `artifacts/`. Until then, though, `/predict` finds no history for the dataset's cards, and engineered variants return 503.

The loader downloads about 310 MB from a pinned dataset revision and checks every file's hash. It loads the transactions in one database transaction and commits only if the row and fraud counts of each split are right. It then computes every transaction's engineered features with the same code training uses, and stores them in a second transaction. Loading takes about 10 minutes. Running it again skips whatever is already done, so on a database loaded by V1 it only adds the features.

## API

| Endpoint | What it does |
|---|---|
| `GET /models` | Every model, with each feature set's topline metrics |
| `GET /models/{name}/metrics?feature_set=engineered&threshold=0.5&view=headline` | PR curve, confusion matrix, precision and recall, and the model's raw and engineered toplines side by side. Without `threshold`, uses the variant's operating threshold |
| `GET /compare?view=headline` | Every model's toplines on raw and on engineered features, and the change in PR-AUC |
| `POST /predict/{name}?feature_set=engineered` | Scores a transaction using its card's history |
| `GET /health` | Whether the API can reach its database, and whether engineered features are loaded |

- Models are `logistic-regression`, `xgboost`, `lstm` and `lstm-focal`.
- `feature_set` is `engineered` (the default) or `raw`, and `view` is `headline` (the default) or `all`.
- A variant with no artifacts is listed as `untrained`, and its other endpoints return 503.

```bash
curl -s localhost:8000/predict/xgboost -H 'Content-Type: application/json' -d '{
  "card": 0, "timestamp": "2020-03-04T12:30:00", "amount": 38.20,
  "use_chip": "Chip Transaction", "mcc": 5411, "merchant_id": "4060646732831064559",
  "merchant_city": "La Verne", "merchant_state": "CA"
}'
```

- **Scored transactions are saved**, in their own table, and become history for the card's next one. The dataset's rows never change. A card's first transaction comes back with `is_first_transaction: true`.
- **To score one transaction with several models**, or on both feature sets, send the `transaction_id` from the first answer with the later requests. Every variant then sees the same history and the same features. Reusing an ID for a different transaction returns 409.
- **`score` and `fraud_probability` are different numbers.** The threshold applies to `score`. Training counts each fraud about 233 times, which inflates scores; `fraud_probability` has that undone. Focal loss distorts scores in a way that can't be undone like that, so for `lstm-focal` it is calibrated on validation data instead (Platt scaling).
- **Engineered features are computed once per transaction.** The loader stores the dataset's, and a scored transaction gets its own when it is first saved, from the card's previous 30 days. Neither is recomputed later, so each holds what was known at the time: a dataset row's features never include transactions scored through the API.
- **Engineered variants return 503** if the features have not been loaded, or were stored by different feature code. `/health` says which.
- **Thresholds snap** to the nearest one with precomputed exact counts, returned as `threshold_used`. Every threshold with up to four decimals is exact.

There is no authentication or rate limiting, and Compose publishes ports on localhost only. Add both before exposing this publicly.

## How the models are compared

### Data

[CardHistory-Fraud](https://huggingface.co/datasets/toloka/CardHistory-Fraud) has 24,937,300 transactions on 6,139 cards from 1991 to 2020. It is IBM's simulated TabFormer data with realistic fraud patterns and legit look-alikes added by Toloka. The splits are used as published:

| Split | Period | Transactions | Fraud | Used for |
|---|---|---:|---:|---|
| Train | Before 2018, plus Jan–Jun 2018 for 80% of cards | 21,766,782 | 92,822 | Training |
| Validation | Jan–Jun 2018, the other 20% of cards | 165,592 | 796 | Early stopping, thresholds |
| Test | July 2018 onward | 3,004,926 | 12,122 | Reported results only |

### Which fraud counts

Models train on all fraud, but are ranked on **headline** fraud: 4,952 of the 12,122 test frauds. Following the dataset authors, it leaves out:

- **Attempts on a card the bank has already blocked** (3,811). They have already been declined.
- **IBM's original fraud** (3,359). 96% of it happens abroad in the test years, so one field finds it.

These rows are removed from the headline view entirely. They count as neither caught fraud nor false alarms.

### Models

| Model | What it sees |
|---|---|
| Logistic regression (PyTorch) | The current transaction |
| XGBoost | The current transaction |
| LSTM (PyTorch) | The card's last 128 transactions, the current one included, and the time between them |
| LSTM, focal loss | The same as the LSTM |

Every model is trained on two feature sets:

- **Raw:** amount, chip/swipe/online, merchant category, merchant, city, state, error code, hour and day of week.
- **Engineered:** the raw fields, plus 24 features of the card's recent past. The LSTMs get them at every step.

No model sees card or user IDs. Logistic regression, XGBoost and the LSTM weight fraud by the ratio of legit to fraud in the training split (about 233 to 1).

### Engineered features

| Features | Windows |
|---|---|
| Number of transactions, and total spend | 1, 6, 24, 48 and 168 hours |
| Velocity ratio: spend in the last hour against the average hour of the last 30 days | |
| Mean, median and standard deviation of amounts | 24 hours, 7 days, 30 days |
| Time of day and day of week as sine and cosine, so 23:59 sits next to 00:00 | |

A window covers the time before the transaction: one exactly an hour earlier counts in the 1-hour window, while the transaction itself, and any other in the same minute, never counts. Empty windows give 0. Counts, sums and amount statistics go through a signed log, then are standardized with statistics from the training split only.

### Focal loss

Focal loss scales each transaction's cross-entropy by how wrong the model still is, so confident correct answers contribute almost nothing. The focal LSTM uses gamma 2 and alpha 0.5. It does not use the 233-to-1 weighting: in a pilot, that weighting combined with focal loss collapsed training (validation PR-AUC under 0.01). The batch size and learning rate are the weighted LSTM's, so the loss is the only difference between the two.

### Avoiding leakage

- Category vocabularies and scaling are fitted on the training split only.
- A transaction's inputs never include anything later on the card. Tests change later transactions and check that earlier scores and features stay the same, and that a card's third transaction uses only the first two.
- Training, the loader and `/predict` use the same feature code. Tests check that all three give the same features, and that training and `/predict` give the same scores for the same transaction.
- **The feature table cannot drift unnoticed.** It records the version of the feature code that filled it, and the API refuses engineered scoring under a different version. `python -m fraud_cba.data.features verify` recomputes a sample of cards from the raw rows and compares them with what is stored.

### Limits

- **The data is synthetic.** Expect different absolute numbers on a real portfolio. Fraud is also more common here (0.42%) than the under 0.1% the authors give for real ones.
- **Validation has only 266 headline frauds**, so thresholds chosen on it are somewhat noisy. So is early stopping, which is judged on the same rows.
- **One training run per variant**, with no tuning beyond short pilots of learning rate and focal-loss settings. Differences of a few hundredths of PR-AUC may not survive another seed.
- **Train and validation overlap in time.** A fraud wave in early 2018 can touch cards in both, which may make validation slightly optimistic. The test period is strictly later.
- **Labels are immediate.** Real fraud is often confirmed weeks later; V2 does not model that delay.
- **Declined transactions count in the metrics, but will not cost anything in V3.** Any transaction with an error code is treated as declined, so no money moved. In the test period that is 25% of headline fraud attempts, but only 2.6% of their dollars. `curve.parquet` keeps approved and declined apart for V3.
- **The error code is an input**, so the models assume it is known when a transaction is scored.

## Development

You need [uv](https://docs.astral.sh/uv/) and Node 22.

```bash
cd backend
uv sync
uv run pre-commit install
uv run pytest tests/unit
uv run ruff check && uv run ruff format --check && uv run pyright
```

Integration tests need Postgres and a database whose name ends in `_test`, because they drop everything in it:

```bash
docker compose up -d --wait db
docker compose exec db createdb -U fraud fraud_test
source ../.env
TEST_DATABASE_URL="postgresql+psycopg://fraud:$POSTGRES_PASSWORD@localhost:5432/fraud_test" uv run pytest
```

Frontend, with the API running on port 8000:

```bash
cd frontend
npm ci
npm run dev
npm test
```

After changing the API, update the frontend's types:

```bash
cd backend && uv run python -m fraud_cba.api.export_schema > ../frontend/openapi.json
cd ../frontend && npm run types
```

### Train the models

Training runs on the host, not in Docker, and reads the dataset's parquet files directly. It needs about 11 GB of free memory. Engineered features are computed on the first run (about 20 seconds) and cached in `data/features/`.

```bash
cd backend
uv run python -m fraud_cba.training.train all                        # every model, both feature sets
uv run python -m fraud_cba.training.train xgboost --features raw     # or one variant
```

The default install is CPU-only, which is what Docker and CI use. To train the LSTMs on an NVIDIA GPU, install the CUDA build of PyTorch into a separate environment and train from there:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-cuda
uv sync --no-group cpu --group cu134
uv run --no-sync python -m fraud_cba.training.train all
```

On a CPU, each LSTM takes about 40 minutes instead of about a minute.

Each run writes weights, metrics and the threshold table to `artifacts/<model>/<feature set>/`, and every validation and test score to `runs/<model>/<feature set>/`. The score files are in the format the dataset's own [`evaluate.py`](https://github.com/Toloka/CardHistory-Fraud#evaluate-a-model) reads. Rebuild the API image to serve new artifacts.

`python -m fraud_cba.training.lstm_pilot` is a quick check that an LSTM converges, comparing learning rates (and for `--model lstm-focal`, focal-loss settings), with an estimate of how long full training would take on your machine.

### Layout

```
backend/src/fraud_cba/
  data/         download, Postgres loader, feature table, arrays for training
  features/     encoding, engineered features and history windows, shared by training and /predict
  models/       the four models behind one interface, and their losses
  training/     training command and LSTM pilot
  evaluation/   metrics, threshold tables, quality gate
  api/          FastAPI app
backend/migrations/   Alembic
frontend/             React, Vite, TypeScript
artifacts/            trained models and their metrics
```

### CI

Every push and pull request is linted, type checked and tested, including the Alembic migrations and integration tests on a real Postgres, and both images are built. Dependabot proposes dependency updates.

A `v*` tag also runs the quality gate, which rescores the validation split with the committed weights and fails if any variant's PR-AUC is below its minimum in `artifacts/minimums.json`. It also fails if the weights, encoders, feature scalers or feature code don't match what was evaluated. If everything passes, both images are published to the GitHub Container Registry.

## Roadmap

- **V1:** raw features, three models, metrics, predictions.
- **V2 (this version):** engineered history features for every model, stored in Postgres; an LSTM with focal loss; and a raw-versus-engineered comparison.
- **V3:** the cost-benefit page. Set the cost of fraud, manual review and customers lost to false declines, and see which model is cheapest at its best threshold.
- **Later:** a hosted demo on Render.

The hypothesis is that engineered features improve PR-AUC for every model, and that the LSTM with focal loss has the lowest total cost. V2 tests the first half: engineered features improve three of the four models, but not the LSTM. V3 tests the second.

## Attribution

The dataset is [CardHistory-Fraud](https://github.com/Toloka/CardHistory-Fraud) by Igor Tica and Oleg Zubkov, copyright 2026 Toloka AI BV, under the Apache License 2.0. It builds on [IBM's TabFormer](https://github.com/IBM/TabFormer) data, also Apache 2.0. This project is not affiliated with Toloka or IBM.
