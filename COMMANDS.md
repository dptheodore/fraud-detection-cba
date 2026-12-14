# Commands

Run everything from the repository root unless a block starts with `cd`. The [README](README.md) explains what the project does and how the models are compared.

## Run the app

First time:

```bash
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)" > .env    # a password for the database; git ignores this file
docker compose up -d --build                     # build and start everything
docker compose --profile load run --rm loader    # load the 24.9M transactions (once)
```

After that:

| To | Run |
|---|---|
| Start | `docker compose up -d` |
| Stop, keep the data | `docker compose down` |
| See what is running | `docker compose ps` |
| Follow the API's log | `docker compose logs -f api` |
| Apply code or model changes | `docker compose up -d --build` |
| **Stop and delete the database** | `docker compose down -v` (you will have to load the data again) |

| Where | Address |
|---|---|
| App | <http://localhost:8080> |
| API docs, with a form to try each endpoint | <http://localhost:8000/docs> |
| Postgres | `localhost:5432`, user and database `fraud`, password in `.env` |

Do not run the first-time `echo` again once the database exists: it would replace the password the database was created with.

### Change the database password

Postgres only reads `.env` when it creates the database, so change the password in both places. Your data is kept.

```bash
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)" > .env
source .env
echo "ALTER USER fraud PASSWORD '$POSTGRES_PASSWORD'" | docker compose exec -T db psql -U fraud
docker compose up -d
```

## Use the API

```bash
curl -s localhost:8000/health
curl -s localhost:8000/models

# PR curve and confusion matrix: at the model's own threshold, then at one you choose
curl -s localhost:8000/models/xgboost/metrics
curl -s "localhost:8000/models/xgboost/metrics?threshold=0.5&view=all"
```

Score a transaction. It is saved and becomes part of the card's history:

```bash
curl -s localhost:8000/predict/xgboost -H 'Content-Type: application/json' -d '{
  "card": 900000, "timestamp": "2020-03-04T12:30:00", "amount": 38.20,
  "use_chip": "Chip Transaction", "mcc": 5411, "merchant_id": "4060646732831064559",
  "merchant_city": "La Verne", "merchant_state": "CA"
}'
```

- Models: `logistic-regression`, `xgboost`, `lstm`. Until a model is trained, its endpoints return 503.
- Views: `headline` (default) or `all`.
- To score the same transaction with another model, add the `transaction_id` from the first answer to the request.

## Look in the database

```bash
docker compose exec db psql -U fraud             # open a SQL prompt; \q leaves it
```

```sql
-- Rows and fraud per split (takes a while: it reads the whole table)
SELECT split, count(*), count(*) FILTER (WHERE is_fraud) AS fraud FROM transactions GROUP BY split;

-- A card's latest transactions
SELECT timestamp, amount, use_chip, merchant_city, errors, is_fraud
FROM transactions WHERE card = 0 ORDER BY timestamp DESC, row_id DESC LIMIT 20;

-- What has been scored through the API
SELECT t.card, t.timestamp, t.amount, p.model_name, p.score
FROM predictions p JOIN scored_transactions t USING (transaction_id)
ORDER BY p.created_at DESC LIMIT 10;
```

Forget everything scored through the API. The dataset's rows are not touched:

```bash
docker compose exec db psql -U fraud -c "TRUNCATE predictions, scored_transactions"
```

## Train the models

Training runs on your machine, not in Docker, and does not need the database. It downloads the dataset to `data/` the first time.

```bash
cd backend
uv sync                                                          # once
uv run python -m fraud_cba.training.train logistic-regression    # under a minute
uv run python -m fraud_cba.training.train xgboost                # about 4 minutes
uv run python -m fraud_cba.training.lstm_pilot                   # optional: does it converge, and how long will it take?
uv run python -m fraud_cba.training.train lstm                   # about 45 minutes, test scoring included
```

Times are for a Ryzen 7 PRO 6850U laptop.

Training **replaces** that model's files in `artifacts/<model>/`. To start using the new model:

```bash
docker compose up -d --build
```

### Check the results

```bash
cat artifacts/xgboost/metrics.json                               # metrics for both splits and views

cd backend
uv run python -m fraud_cba.evaluation.quality_gate               # is any model below its minimum?
```

After changing how metrics or threshold tables are computed, rebuild them from the scores the last training runs left in `runs/`. Nothing is trained or scored again:

```bash
cd backend
uv run python -m fraud_cba.evaluation.evaluate
```

Minimums are in `artifacts/minimums.json`. Every trained model needs one, or the check fails.

To score a model with the dataset authors' own script:

```bash
git clone https://github.com/Toloka/CardHistory-Fraud ../CardHistory-Fraud
cd backend
uv run python ../../CardHistory-Fraud/evaluate.py --data ../data/raw \
  --scores ../runs/xgboost/test.parquet --dev-scores ../runs/xgboost/validation.parquet
```

## Develop

Backend:

```bash
cd backend
uv sync
uv run pre-commit install                        # once, after cloning
uv run pytest tests/unit
uv run ruff check --fix && uv run ruff format
uv run pyright
```

Integration tests **drop everything** in the database they use, so they refuse any whose name does not end in `_test`:

```bash
docker compose up -d --wait db
docker compose exec db createdb -U fraud fraud_test              # once

cd backend
source ../.env
TEST_DATABASE_URL="postgresql+psycopg://fraud:$POSTGRES_PASSWORD@localhost:5432/fraud_test" uv run pytest
```

Run the API from source, reloading on changes. Stop the one in Docker first, because both use port 8000:

```bash
docker compose stop api
cd backend
uv run uvicorn fraud_cba.api.main:app --reload
```

Frontend, with an API on port 8000:

```bash
cd frontend
npm ci                                           # once
npm run dev                                      # prints the address to open
npm test
npm run build                                    # type check and production build
```

After changing the API's inputs or outputs, update the frontend's types:

```bash
cd backend
uv run python -m fraud_cba.api.export_schema > ../frontend/openapi.json
cd ../frontend
npm run types
```

### Change the database

Edit the tables in `backend/src/fraud_cba/db.py`, then:

```bash
cd backend
uv run alembic revision --autogenerate -m "what changed"         # read the generated file before applying it
uv run alembic upgrade head
uv run alembic check                                             # do the migrations match the tables?
```

`alembic downgrade base` drops every table, the loaded transactions included.

## Release

Pushing a version tag runs all checks and the quality gate, then publishes both images to the GitHub Container Registry:

```bash
git tag v1.0.0
git push origin v1.0.0
```

## If something goes wrong

| Problem | Try |
|---|---|
| `POSTGRES_PASSWORD is missing a value` or `is not set` | Create `.env`, as in the first-time steps |
| `password authentication failed for user "fraud"` | `.env` no longer matches the database. Run the last three commands under [Change the database password](#change-the-database-password) |
| `port is already allocated` | Something else uses 5432, 8000 or 8080. Stop it, or change the left-hand port in `compose.yaml` |
| The loader says `transactions already holds different data` | The table was filled by something else. `docker compose down -v`, then follow the first-time steps |
| Every card comes back as a first transaction | The data is not loaded. Run the loader |
| A newly trained model still shows as untrained | Rebuild: `docker compose up -d --build` |
| Training is killed | Not enough memory. Close other programs, or stop the app with `docker compose down` |
