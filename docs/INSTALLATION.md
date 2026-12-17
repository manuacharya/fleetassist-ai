
# FleetAssist AI — Installation Guide

This guide explains how to set up and run FleetAssist AI
using either a native Python environment or Docker Compose.

## 1. Prerequisites

- Python 3.12
- Git
- Gemini API key
- Internet connection for dependency installation and Gemini
- Docker Engine and Docker Compose (optional)

The application has been tested on Linux Mint with Python
3.12 and Docker.

## 2. Clone the Repository

```bash
git clone https://github.com/manuacharya/fleetassist-ai.git
cd fleetassist-ai
```

## 3. Create a Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

## 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

## 5. Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` in a text editor and replace the placeholder
with your Gemini API key.

Never commit your actual API key.

Gemini API availability, model access and usage limits
depend on the user's Google account and API configuration.

## 6. Initialize the Fleet Database

From the repository root, execute:

```bash
python database_setup.py
python database_seed.py
```

Expected sample records:

| Table | Records |
|---|---:|
| Trucks | 5 |
| Service records | 7 |
| Fuel records | 5 |

All fleet records are synthetic.

## 7. Initialize the Vector Database

```bash
python ingest_documents.py
```

This script:

- Loads the reference PDF documents.
- Splits documents into text chunks.
- Generates Gemini embeddings.
- Stores embeddings in persistent ChromaDB.

An active Gemini API key and internet connection are
required.

Running this script rebuilds the existing document collection.

## 8. Generate the Predictive Maintenance Model

```bash
python ml/save_model.py
```

The script trains the selected Logistic Regression model
using the included synthetic sensor dataset.

It also performs final evaluation, records the experiment
in local MLflow storage and saves the trained model.

Generated files:

- ml/models/maintenance_model.joblib
- ml/models/model_metadata.json
- MLflow experiment artifacts
- Model evaluation reports

The trained Joblib model is intentionally excluded from Git.

Regenerating the model may update the committed metadata
and evaluation reports.

Only load model artifacts generated locally or obtained
from a trusted source.

## 9. Run the Application

Choose either native execution or Docker Compose.

Do not run both execution methods simultaneously because
they use the same local ports.

### Option A — Native Execution

Terminal 1 — Backend:

```bash
source .venv/bin/activate
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Frontend:

```bash
source .venv/bin/activate
python -m streamlit run streamlit_app.py
```

Run both commands from the repository root.

Stop each server using Ctrl+C.

### Option B — Docker Compose

Complete the database, vector index and model initialization
steps before starting Docker.

Build the images:

```bash
docker compose build
```

Start the application:

```bash
docker compose up -d
```

Check container status:

```bash
docker compose ps
```

View backend logs:

```bash
docker compose logs --tail=80 backend
```

Stop the application:

```bash
docker compose down
```

Depending on your Docker permissions, you may need to
prefix Docker commands with sudo.

The database, vector store, conversation memory, logs
and trained model are stored outside the containers using
bind mounts.

The trained model directory is mounted read-only.

## 10. Application URLs

| Service | URL |
|---|---|
| Streamlit frontend | http://127.0.0.1:8501 |
| FastAPI backend | http://127.0.0.1:8000 |
| Swagger API documentation | http://127.0.0.1:8000/docs |
| Health endpoint | http://127.0.0.1:8000/health |
| Readiness endpoint | http://127.0.0.1:8000/ready |

The readiness endpoint checks the fleet database,
vector database, conversation memory and API key
configuration.

It does not verify live Gemini connectivity or
trained model availability.

## 11. Run Automated Tests

```bash
python -m pytest tests/ -v
```

Generate a coverage report:

```bash
python -m pytest tests/ \
  --cov=database \
  --cov=langgraph_app \
  --cov=api \
  --cov=agent_service \
  --cov=retrieval \
  --cov=prediction_service \
  --cov=prediction_schemas \
  --cov-report=term-missing
```

The test suite includes mocked components and can run
without live Gemini API calls.

If testing without a configured API key:

```bash
GEMINI_API_KEY=ci-placeholder-key python -m pytest tests/ -v
```

## 12. View MLflow Experiments (Optional)

After generating the model, execute:

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow_tracking/mlflow.db \
  --host 127.0.0.1 \
  --port 5000 \
  --workers 1
```

Open http://127.0.0.1:5000.

Stop the MLflow server using Ctrl+C.

## 13. Limitations

- All fleet and sensor data are synthetic.
- The reference documents are educational materials.
- The predictive maintenance model is not validated
  against real-world vehicle telemetry.
- The application is intended for local demonstration
  and portfolio purposes.
- Production authentication and authorization are
  not implemented.
- Maintenance predictions are not a substitute for
  professional vehicle inspections.
