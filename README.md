# Fraud-Detection-CBA

Fraud teams trade false declines against missed fraud, usually without seeing what either one costs. This project trains fraud models of increasing sophistication on 24.9 million card transactions, compares them, and works towards the question that matters: **which model saves the most money?**

**This is V1.** It compares three models on raw transaction data. The dollar comparison comes in V3 (see [Roadmap](#roadmap)).

## Results

Test period: July 2018 to March 2020, about 3 million transactions that come after all the training data. "Headline" fraud leaves out two groups that single fields give away ([why](#which-fraud-counts)).

| Model | PR-AUC | Recall | Precision | Caught at 5:1 | Training time |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.275 | 81.1% | 0.78% | 46.5% | 30 s |
| XGBoost | 0.513 | 82.9% | 2.81% | 61.3% | 3.5 min |
| **LSTM** | **0.596** | 80.9% | **3.74%** | **68.9%** | 36 min |
| *Flagging at random* | *0.002* | | *0.17%* | | |

- **Recall and precision** are measured at each model's operating threshold, which was set on validation data to catch 80% of headline fraud. Test recall therefore isn't exactly 80%.
- **Caught at 5:1** is the dataset authors' benchmark: the share of fraud caught while allowing at most five false alarms per caught fraud. They report 76.1% for XGBoost with 46 engineered features and 85.0% for their best transformer.
- **Training time** is on a laptop CPU (Ryzen 7 PRO 6850U), without loading the data or scoring the test set (about 10 more minutes for the LSTM). The LSTM shared the machine with other work for part of its run.

**The LSTM is best on headline fraud**, the kind that hides in a card's history. That is the expected direction, because it is the only V1 model that can see history. It is one training run per model, with no tuning beyond a short check of learning rates. On all fraud its lead shrinks: XGBoost matches it at 5:1 (87.9% against 87.8%).

**Catching 80% of this fraud is expensive with any of them.** At its operating threshold, the LSTM raises about 26 false alarms for each fraud it catches, XGBoost about 35 and logistic regression about 127. V3 will put a price on that.

<details>
<summary>The same models on all fraud, easy cases included</summary>

| Model | PR-AUC | Recall | Precision | Caught at 5:1 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.542 | 92.1% | 2.14% | 78.5% |
| XGBoost | 0.768 | 92.7% | 7.34% | 87.9% |
| LSTM | 0.799 | 90.6% | 9.62% | 87.8% |

Same thresholds as above.

</details>

## Run it

You need Docker with Compose, and about 20 GB of free disk (the loaded database takes about half).

First, create a `.env` file with a password for the database. There is no default, so nothing starts without it:

```bash
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)" > .env
```

Git ignores `.env`, so the password stays on your machine. [`.env.example`](.env.example) shows the format if you would rather write it by hand. Postgres only reads the password when it creates the database; [COMMANDS.md](COMMANDS.md#change-the-database-password) shows how to change it later.

Then start the app and load the data:

```bash
docker compose up -d --build                     # database, migrations, API, frontend
docker compose --profile load run --rm loader    # once: download and load the 24.9M transactions
```

- App: <http://localhost:8080>
- API docs: <http://localhost:8000/docs>

The comparison pages work without loading the data, because trained models and their metrics are in `artifacts/`. Until then, though, `/predict` finds no history for the dataset's cards.

The loader downloads about 310 MB from a pinned dataset revision and checks every file's hash. It loads everything in one database transaction and commits only if the row and fraud counts of each split are right. Running it again does nothing.

## API

| Endpoint | What it does |
|---|---|
| `GET /models` | Every model with its topline metrics |
| `GET /models/{name}/metrics?threshold=0.5&view=headline` | PR curve, confusion matrix, precision and recall. Without `threshold`, uses the model's operating threshold. `view` is `headline` or `all` |
| `POST /predict/{name}` | Scores a transaction using its card's history |
| `GET /health` | Whether the API can reach its database |

Models are `logistic-regression`, `xgboost` and `lstm`. A model with no artifacts is listed as `untrained`, and its other endpoints return 503.

```bash
curl -s localhost:8000/predict/xgboost -H 'Content-Type: application/json' -d '{
  "card": 0, "timestamp": "2020-03-04T12:30:00", "amount": 38.20,
  "use_chip": "Chip Transaction", "mcc": 5411, "merchant_id": "4060646732831064559",
  "merchant_city": "La Verne", "merchant_state": "CA"
}'
```

- **Scored transactions are saved**, in their own table, and become history for the card's next one. The dataset's rows never change. A card's first transaction comes back with `is_first_transaction: true`.
- **To score one transaction with several models**, send the `transaction_id` from the first answer with the later requests. Every model then sees the same history. Reusing an ID for a different transaction returns 409.
- **`score` and `fraud_probability` are different numbers.** The threshold applies to `score`. Training counts each fraud about 233 times, which inflates scores; `fraud_probability` has that undone.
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

All three read the same raw fields: amount, chip/swipe/online, merchant category, merchant, city, state, error code, hour and day of week. No model sees card or user IDs. All weight fraud by the ratio of legit to fraud in the training split (about 233 to 1).

The comparison is deliberately uneven: in V1 only the LSTM can use history. V2 gives every model engineered history features.

### Avoiding leakage

- Category vocabularies and scaling are fitted on the training split only.
- A transaction's inputs never include anything later on the card. Tests change later transactions and check that earlier scores stay the same.
- Training and `/predict` use the same feature code. Tests check that both give the same inputs and scores for the same transaction.

### Limits

- **The data is synthetic.** Expect different absolute numbers on a real portfolio. Fraud is also more common here (0.42%) than the under 0.1% the authors give for real ones.
- **Validation has only 266 headline frauds**, so thresholds chosen on it are somewhat noisy.
- **Train and validation overlap in time.** A fraud wave in early 2018 can touch cards in both, which may make validation slightly optimistic. The test period is strictly later.
- **Labels are immediate.** Real fraud is often confirmed weeks later; V1 does not model that delay.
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

Training runs on the host, not in Docker, and reads the dataset's parquet files directly. It needs about 8 GB of free memory. The default install is CPU-only; with a CUDA build of PyTorch, the LSTM uses the GPU.

```bash
cd backend
uv run python -m fraud_cba.training.train logistic-regression
uv run python -m fraud_cba.training.train xgboost
uv run python -m fraud_cba.training.train lstm
```

Each run writes weights, metrics and the threshold table to `artifacts/<model>/`, and every validation and test score to `runs/<model>/`. The score files are in the format the dataset's own [`evaluate.py`](https://github.com/Toloka/CardHistory-Fraud#evaluate-a-model) reads. Rebuild the API image to serve new artifacts.

`python -m fraud_cba.training.lstm_pilot` is a quick check that the LSTM converges, with an estimate of how long full training would take on your machine.

### Layout

```
backend/src/fraud_cba/
  data/         download, Postgres loader, arrays for training
  features/     encoding and history windows, shared by training and /predict
  models/       the three models behind one interface
  training/     training command and LSTM pilot
  evaluation/   metrics, threshold tables, quality gate
  api/          FastAPI app
backend/migrations/   Alembic
frontend/             React, Vite, TypeScript
artifacts/            trained models and their metrics
```

### CI

Every push and pull request is linted, type checked and tested, including the Alembic migrations and integration tests on a real Postgres, and both images are built. Dependabot proposes dependency updates.

A `v*` tag also runs the quality gate, which rescores the validation split with the committed weights and fails if any model's PR-AUC is below its minimum in `artifacts/minimums.json`. If everything passes, both images are published to the GitHub Container Registry.

## Roadmap

- **V1 (this version):** raw features, three models, metrics, predictions.
- **V2:** engineered history features for every model, an LSTM with focal loss, and a raw-versus-engineered comparison.
- **V3:** the cost-benefit page. Set the cost of fraud, manual review and customers lost to false declines, and see which model is cheapest at its best threshold.
- **Later:** a hosted demo on Render.

The hypothesis to test is that engineered features improve PR-AUC for every model, and that the LSTM with focal loss has the lowest total cost. V1 does not test it.

## Attribution

The dataset is [CardHistory-Fraud](https://github.com/Toloka/CardHistory-Fraud) by Igor Tica and Oleg Zubkov, copyright 2026 Toloka AI BV, under the Apache License 2.0. It builds on [IBM's TabFormer](https://github.com/IBM/TabFormer) data, also Apache 2.0. This project is not affiliated with Toloka or IBM.
