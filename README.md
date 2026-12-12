# Recalibra

**A self-healing ML Ops platform.** Recalibra trains models, serves them over an API, watches
live traffic for drift, asks for a retrain when the model degrades, and only promotes a new
model after a human approves it, with one-click rollback.

[![CI](https://github.com/YOUR_GITHUB_USER/recalibra/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_GITHUB_USER/recalibra/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [The self-healing loop](#the-self-healing-loop)
4. [Dashboard guide (7 screens)](#dashboard-guide-7-screens)
5. [Quick start (local)](#quick-start-local)
6. [Docker](#docker)
7. [Cloud deployment](#cloud-deployment)
8. [Configuration reference](#configuration-reference)
9. [API overview](#api-overview)
10. [Project layout](#project-layout)
11. [Testing and CI](#testing-and-ci)
12. [Drift math](#drift-math)
13. [Security](#security)
14. [Limitations](#limitations)

---

## What it does

| Stage | What Recalibra does |
|---|---|
| **Ingest** | Reads CSV or XLSX, detects the encoding, delimiter and column types, validates the target, stores the data as Parquet. |
| **Baseline** | Records the training distribution (10 quantile bins per feature, categories, target and correlations). |
| **Train** | Trains 4 classifiers or 4 regressors with leakage-safe pipelines, stratified CV, optional Optuna tuning. |
| **Track** | Every candidate is an MLflow run with metrics, plots and a registered model version. |
| **Serve** | `/predict` uses the champion model, logs every prediction, and accepts ground-truth feedback. |
| **Monitor** | Background checks compute PSI, KS, chi-square, prediction drift and performance drift, then a health score from 0 to 100. |
| **Alert** | Rules raise deduplicated alerts (24 h window) for critical health, drifted features, unseen categories and performance drops. |
| **Retrain** | A challenger is trained on the new feedback and compared with the champion on the same holdout. |
| **Promote** | Gates check improvement, p95 latency and model size. A human confirms promotion. Rollback is one click. |
| **Explain** | SHAP contributions for any prediction, in plain English, plus a waterfall chart. |

---

## Architecture

```mermaid
flowchart LR
    subgraph Users
        B[Browser]
        S[Scripts / CI / clients]
    end

    subgraph UI["Dashboard (Streamlit :8501)"]
        P1[Upload & Overview]
        P2[Experiments]
        P3[Model Detail]
        P4[Live Monitor]
        P5[Alerts & Retrain]
        P6[Explain]
        P7[Traffic Simulator]
    end

    subgraph API["FastAPI :8000"]
        R[Routers + API key guard]
        SV[Serving<br/>champion, logging, feedback]
        DR[Drift engine<br/>PSI, KS, chi-square]
        HL[Health & alerts]
        RT[Retrain<br/>holdout, gates, promote, rollback]
        EX[SHAP explanations]
        SC[APScheduler<br/>drift every 10 min<br/>retrain sweep weekly]
        TR[Training<br/>CV, Optuna, plots]
    end

    subgraph Data
        PG[(PostgreSQL / Supabase<br/>9 tables)]
        ART[(artifacts/<br/>Parquet, baselines, plots)]
        ML[(MLflow store<br/>runs + registry)]
    end

    B --> UI
    S --> R
    UI -- HTTP + X-API-Key --> R
    R --> SV & DR & HL & RT & EX & TR
    SC --> DR & RT
    SV --> PG
    DR --> PG
    HL --> PG
    RT --> PG
    TR --> PG
    TR --> ML
    RT --> ML
    SV --> ML
    TR --> ART
    DR --> ART
```

Three processes run in production: the **API** (which also runs the scheduler), the **dashboard**,
and the **database** (managed Supabase PostgreSQL). MLflow and the artifacts live on disk, so
they need a persistent volume in the cloud.

---

## The self-healing loop

```mermaid
sequenceDiagram
    autonumber
    participant App as Client app
    participant API as Recalibra API
    participant DB as PostgreSQL
    participant Sched as Scheduler
    participant Human as Operator (dashboard)

    App->>API: POST /predict (champion v1)
    API->>DB: log prediction (input, output, latency)
    App->>API: POST /feedback (ground truth later)
    API->>DB: store label

    loop every 10 minutes
        Sched->>API: drift check
        API->>DB: read last 500 predictions
        API->>DB: store drift report + health score
        alt health < 60 or feature PSI > 0.25
            API->>DB: raise deduplicated alert
        end
    end

    Note over Sched,API: health critical + enough feedback
    Sched->>API: retrain sweep
    API->>DB: challenger v2 trained (holdout = newest 20% feedback)
    API->>DB: gates: improvement, p95 latency, size
    alt gates pass
        API-->>Human: decision = pending_confirmation
        Human->>API: POST /models/v2/promote (confirm = true)
        API->>DB: archive v1, make v2 champion
    else gates fail
        API->>DB: decision = rejected (champion stays)
    end
    Human->>API: POST /datasets/{id}/rollback (if needed)
    API->>DB: restore v1 champion
```

**Safety rules:** a scheduled job never promotes a model. It only creates a challenger that waits for
a human. A rejected challenger never replaces the champion. Every version is archived, not deleted,
so rollback is always possible.

---

## Dashboard guide (7 screens)

The dashboard uses a dark control-room theme. The sidebar lists the modules as pills, the top bar
has the dataset picker, search and system status, and the **Connection** expander sets the API URL and key.

| # | Screen | Use it to |
|---|---|---|
| 1 | **Upload & Overview** | Upload a CSV or XLSX, check the profile (kinds, missing values, warnings), target distribution and a 50-row preview. |
| 2 | **Experiments & Leaderboard** | Pick algorithms, CV folds and Optuna settings, start a background run, and watch the champion vs challenger leaderboard update live. |
| 3 | **Model Detail** | Read a version's KPIs (test metric, CV, p95 latency, size), hyper-parameters, validation/test metrics, lineage and feature importance. |
| 4 | **Live Monitor** | See the health gauge, penalty breakdown, health trend, per-feature PSI bars (0.10 amber, 0.25 red) and the live activity rail. Press *Run drift check now*. |
| 5 | **Alerts & Retrain** | Resolve active alerts, trigger a retrain, review challenger vs champion, tick the confirmation box to approve a promotion, or roll back. |
| 6 | **Explain a Prediction** | Pick a recent prediction or paste a request id, read the plain-English summary, and inspect the SHAP waterfall. |
| 7 | **Traffic Simulator** | Send normal or drifted traffic, set the feedback rate, turn on concept shift, or press *Run the full self-healing story*. |

**Try the story in 60 seconds:** upload a dataset (or use `make demo`), go to **Traffic Simulator**,
press *Run the full self-healing story*, then open **Live Monitor** to see health fall and recover, and
**Alerts & Retrain** to approve the challenger.

---

## Quick start (local)

**Requirements:** Python 3.11 (exactly), Git, and a PostgreSQL database. Supabase's free tier works well.

```bash
# 1. Clone and enter the project
git clone https://github.com/YOUR_GITHUB_USER/recalibra.git
cd recalibra

# 2. Create the environment (Python 3.11 is required)
python3.11 -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure secrets
cp .env.example .env                   # then edit DATABASE_URL
# Leave RECALIBRA_API_KEY empty for local use.

# 4. Create the tables (idempotent)
python -m scripts.init_db

# 5. Run the API (terminal 1)
uvicorn app.main:app --reload --port 8000
#    Swagger docs: http://127.0.0.1:8000/docs

# 6. Run the dashboard (terminal 2)
streamlit run ui/app.py --server.port 8501
#    Open http://localhost:8501

# 7. Optional: seed a demo model and run the story (terminal 3)
python -m scripts.train_cli --sample breast_cancer --no-tuning
python -m scripts.simulate_traffic --dataset-id 1 --demo
```

**Makefile shortcut** (Linux, macOS, WSL, or Git Bash):

```bash
make install       # pip install -r requirements.txt
make lint          # ruff check
make test-unit     # fast tests, no database
make test-int      # integration tests (needs DATABASE_URL)
make run-api       # terminal 1
make run-ui        # terminal 2
make demo DATASET=1
```

---

## Docker

One image runs either service. `RECALIBRA_SERVICE` decides which one: `api` (default) or `ui`.

```bash
cp .env.example .env                   # DATABASE_URL must be set
docker compose up --build -d           # or: make docker-up
docker compose ps                      # both services should become healthy
```

- Dashboard: <http://localhost:8501>
- API docs: <http://localhost:8000/docs>
- Stop: `docker compose down` (or `make docker-down`). Volumes are kept, so models survive restarts.

What the compose file does:

- `api` listens on 8000 and has a health check on `/healthz`. The dashboard waits until it is healthy.
- `ui` listens on 8501 and reaches the API at `http://api:8000` over the compose network.
- Named volumes `artifacts` and `mlruns` keep datasets, baselines, plots and the MLflow registry.
- Secrets come from `.env` at runtime. They are never copied into the image (`.dockerignore` blocks them).
- The image runs as a non-root user (uid 10001) with a slim Python 3.11 base.

Build only the image:

```bash
docker build -t recalibra:latest .
docker run --rm -p 8000:8000 --env-file .env -v recalibra-artifacts:/app/artifacts recalibra:latest
```

---

## Cloud deployment

Recalibra is two services plus a database. Here is a proven path with free or low-cost tiers.

```mermaid
flowchart LR
    GH[GitHub repo<br/>main branch] -->|push| CI[GitHub Actions<br/>ruff + unit tests]
    GH -->|auto deploy| API[Backend host<br/>Render / Railway / Fly.io<br/>FastAPI container]
    GH -->|auto deploy| UI[Frontend host<br/>Streamlit Community Cloud<br/>or same container host]
    API -->|DATABASE_URL| SB[(Supabase PostgreSQL)]
    UI -->|API_BASE_URL + RECALIBRA_API_KEY| API
    API --- VOL[(Persistent disk<br/>/app/artifacts, /app/mlruns)]
```

### Step 1: Prepare the database

1. Create a Supabase project. Go to **Project Settings → Database** and copy the connection string.
2. Change `postgresql://` to `postgresql+psycopg://` and keep `?sslmode=require`.
3. URL-encode special characters in the password (`@` becomes `%40`).
4. If the direct host gives "network is unreachable" (common on IPv4-only hosts), use the **Session pooler** string.
5. Run the table setup once from your machine: `python -m scripts.init_db`.

### Step 2: Push to GitHub

```bash
git add .
git commit -m "Recalibra: production build"
git push -u origin main
```

Confirm the **CI** workflow is green in the **Actions** tab. Never commit `.env`. It is already in `.gitignore`.

### Step 3: Deploy the API (backend host)

Example with **Render** (Railway and Fly.io work the same way):

1. **New → Web Service → connect the GitHub repo.**
2. Runtime: **Docker**. Render uses the `Dockerfile` automatically.
3. Health check path: `/healthz`.
4. Set environment variables:

   | Key | Value |
   |---|---|
   | `RECALIBRA_SERVICE` | `api` |
   | `DATABASE_URL` | your Supabase URL (`postgresql+psycopg://…?sslmode=require`) |
   | `RECALIBRA_API_KEY` | a long random value, for example `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
   | `CORS_ORIGINS` | your dashboard URL, for example `https://recalibra-ui.onrender.com` |
   | `APP_ENV` | `production` |
   | `LOG_FORMAT` | `json` |
   | `MLFLOW_TRACKING_URI` | `sqlite:////app/mlruns/mlflow.db` |
   | `ARTIFACTS_DIR` | `/app/artifacts` |

5. Add a **persistent disk** mounted at `/app/artifacts` and another at `/app/mlruns` (1 GB each is enough to start).
6. **Instances: keep exactly 1.** The scheduler runs inside the API process. Two instances would run every job twice.
7. Deploy. Your API is at `https://recalibra-api.onrender.com`. Check `https://…/healthz`, which should return `{"status":"ok"}` without a key.

### Step 4: Deploy the dashboard (frontend host)

**Option A: Streamlit Community Cloud (free)**

1. Go to <https://share.streamlit.io>, click **New app**, pick the repo, branch `main`, and main file `ui/app.py`.
2. In **Advanced settings → Secrets**, add (TOML format):

   ```toml
   API_BASE_URL = "https://recalibra-api.onrender.com"
   RECALIBRA_API_KEY = "the-same-key-as-the-api"
   ```

   Streamlit exposes secrets as environment variables, so `ui/api.py` reads them with no code change.
3. Set Python to **3.11** under advanced settings. The `streamlit==1.68.0` pin in `requirements.txt` applies.
4. Deploy. Copy the app URL and set it as `CORS_ORIGINS` on the API (Step 3).

**Option B: a second Docker service** (same image, different command)

| Key | Value |
|---|---|
| `RECALIBRA_SERVICE` | `ui` |
| `API_BASE_URL` | `https://recalibra-api.onrender.com` |
| `RECALIBRA_API_KEY` | same key as the API |

Expose port 8501. The health check path is `/_stcore/health`.

### Step 5: Verify the deployment

```bash
API=https://recalibra-api.onrender.com
KEY=your-api-key

curl -s $API/healthz                                    # {"status":"ok"}  (open)
curl -s -o /dev/null -w "%{http_code}\n" $API/system/status          # 401 (key required)
curl -s -H "X-API-Key: $KEY" $API/system/status          # database: ok, scheduler: running
```

Then open the dashboard, go to **Upload & Overview**, and upload a dataset. Keep the scheduler in mind: the
first drift check runs 10 minutes after startup.

### Operating notes

- **Rotate the key** by changing `RECALIBRA_API_KEY` on the API and the dashboard, then redeploy both.
- **Scale with care.** One API instance runs the scheduler and in-process training. Move training to a worker
  queue before you scale out (see [Limitations](#limitations)).
- **Logs** are JSON when `LOG_FORMAT=json`, which Render, Railway and Fly.io read natively.
- **Backups.** Supabase backs up the database. Back up the artifacts volume if you need old models.

---

## Configuration reference

All settings come from environment variables, or from `.env` locally. Full list in `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | (required) | `postgresql+psycopg://…?sslmode=require`. SQLite is not supported. |
| `APP_ENV` | `development` | `testing` disables the scheduler. `production` for deployments. |
| `LOG_FORMAT` | `console` | `console` locally, `json` in containers. |
| `RECALIBRA_API_KEY` | empty | Empty means open access. Set it to protect every route except `/healthz`. |
| `CORS_ORIGINS` | local Streamlit | Comma-separated dashboard origins allowed to call the API. |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Where the dashboard finds the API. |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow store. Use a persistent path in the cloud. |
| `ARTIFACTS_DIR` | `artifacts` | Parquet datasets, baselines and plots. |
| `MAX_UPLOAD_MB` | `50` | Upload size limit. |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` | `5` / `5` | SQLAlchemy connection pool. |

Tunable ML settings (thresholds, weights, CV folds, scheduler cadence) live in `configs/config.yaml`.
They are validated at startup, and unknown keys are rejected.

---

## API overview

Interactive docs at `/docs`. Protected routes need `X-API-Key` when a key is configured.

| Area | Routes |
|---|---|
| Datasets | `POST /datasets` (multipart upload), `GET /datasets`, `GET /datasets/{id}`, `GET /datasets/{id}/preview`, `POST /datasets/{id}/baseline`, `POST /datasets/{id}/rollback` |
| Training | `POST /experiments` (202, background), `GET /experiments`, `GET /leaderboard` |
| Models | `GET /models/{id}`, `POST /models/{id}/promote` (needs `confirm: true`) |
| Serving | `POST /predict`, `POST /predict/batch`, `POST /feedback` |
| Monitoring | `POST /monitor/{dataset_id}/check`, `GET /monitor/{dataset_id}/summary`, `/reports`, `/events` |
| Alerts & retrain | `GET /alerts`, `POST /alerts/{id}/resolve`, `POST /retrain` (202), `GET /retrain/jobs` |
| Explain | `GET /predictions/recent`, `GET /explain/{request_id}` |
| Simulator | `POST /simulator/traffic` |
| System | `GET /healthz` (open), `GET /system/status` |

Example call with a key:

```bash
curl -X POST "$API/predict" \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"dataset_id": 1, "features": {"mean radius": 14.1, "mean texture": 20.3}}'
```

---

## Project layout

```
recalibra/
├── app/
│   ├── main.py                 FastAPI app, routers, CORS, API-key guard, scheduler lifespan
│   ├── config.py               Settings (.env) and AppConfig (configs/config.yaml), validated
│   ├── security.py             X-API-Key dependency
│   ├── db/                     SQLAlchemy models (9 tables), session, enums
│   ├── routers/                HTTP routes (datasets, experiments, models, monitor, alerts, …)
│   ├── schemas/                Pydantic request and response models
│   └── services/
│       ├── ingestion.py        M1: read, validate, profile, store parquet
│       ├── preprocessing.py    M3: leakage checks, splits, pipelines
│       ├── baseline.py         M2: training-split fingerprint
│       ├── training.py         M4: CV, Optuna, evaluation, orchestration
│       ├── registry.py         M5: MLflow tracking and registry
│       ├── serving.py          M6: champion loading, scoring, logging, feedback
│       ├── drift.py            M7: PSI, KS, chi-square, prediction and performance drift
│       ├── health.py           M8: health score, status, alert rules, dedupe
│       ├── retrain.py          M9: holdout, gates, promote, rollback
│       ├── explain.py          M10: SHAP explanations
│       ├── scheduler.py        APScheduler jobs
│       ├── simulator.py        traffic simulator
│       └── queries.py          read-side queries for the dashboard
├── ui/                         Streamlit dashboard (theme, API client, charts, 7 pages)
├── scripts/                    init_db, train_cli, simulate_traffic
├── configs/config.yaml         tunable thresholds, weights, schedule
├── docker/entrypoint.sh        starts the API or the dashboard
├── Dockerfile · docker-compose.yml · Makefile
├── .github/workflows/ci.yml    lint + unit tests on push and pull requests to main
└── tests/                      unit (no DB), integration (real PostgreSQL), ui (AppTest)
```

---

## Testing and CI

| Suite | Command | Needs |
|---|---|---|
| Lint | `ruff check .` | nothing |
| Unit | `pytest tests/unit -q` | nothing (CI sets a dummy `DATABASE_URL`) |
| Integration | `pytest tests/integration -q` | a reachable PostgreSQL in `.env` |
| UI | `pytest tests/ui -q` | the API running on port 8000 |

CI (`.github/workflows/ci.yml`) runs ruff and the unit suite on every push and pull request to `main`.
Integration and UI tests stay local, because they need your database and a running server.

---

## Drift math

| Signal | Definition | Threshold |
|---|---|---|
| PSI | `Σ (actual% − expected%) · ln(actual% / expected%)` over 10 quantile bins from training. Zero shares become 0.0001. | warn 0.10, critical 0.25 |
| KS | `scipy.stats.ks_2samp(train sample, live sample)`. The reference sample is the training split. | p < 0.05 |
| Unseen categories | Share of live values not seen in training | warn above 5% |
| Prediction PSI | PSI on predicted scores against the validation distribution stored with the model | same as PSI |
| Performance | ROC-AUC drop, or relative RMSE increase, on labeled feedback | warn 0.05, critical 0.10 |

**Health score**

```
data_penalty = min(100, mean PSI of top-N features / 0.25 × 100)
pred_penalty = min(100, prediction PSI / 0.25 × 100)
perf_penalty = min(100, performance drop / 0.10 × 100)

health = 100 − (0.4 · data + 0.2 · prediction + 0.4 · performance)
```

Without labels, the performance weight is 0 and the others are re-normalized (0.67 and 0.33).
Status: `healthy` at 80 and above, `warning` from 60 to 80, `critical` below 60.

**Promotion gates:** challenger improvement ≥ 0.005 (absolute for ROC-AUC, relative for RMSE),
p95 latency < 100 ms, and model size < 50 MB. All three must pass, and a human must still confirm.

---

## Security

- **API key:** set `RECALIBRA_API_KEY` for any public deployment. Every route except `/healthz`
  then requires `X-API-Key`. Comparison is constant-time (`hmac.compare_digest`).
- **CORS:** only origins in `CORS_ORIGINS` may call the API from a browser.
- **Secrets:** `.env` is git-ignored and Docker-ignored. Use the host's secret store in production.
- **Models:** MLflow stores models with cloudpickle. Load only from a store you control.
- **Upload limits:** `MAX_UPLOAD_MB` caps file size. Parsing errors return 422, not 500.
- **Non-root container:** the image runs as uid 10001.

Report security issues privately, not in public issues.

---

## Limitations

- **Single process.** Training, retraining and the scheduler run inside the API process. For high load,
  move them to a queue (Celery, RQ or Arq) with a separate worker.
- **Ephemeral disks.** Some hosts wipe the filesystem on redeploy. Attach a persistent volume to
  `/app/artifacts` and `/app/mlruns`, or switch MLflow to a managed backend.
- **Feedback volume.** Retraining needs at least 50 labeled predictions. Concept-drift recovery improves with more feedback.
- **Linear models under concept drift.** A logistic challenger recovers less than a tree model on non-linear
  rule changes. Consider adding tree algorithms to retrain when accuracy matters most.
- **Multiclass retrain.** Retrain supports binary classification and regression. Multiclass
  retraining is planned.
- **Dashboard styling** uses Streamlit internal selectors. Pin the version (already pinned to 1.68.0).

---

## License

MIT (add a `LICENSE` file before publishing).
