
# 🚛 FleetAssist AI

### Intelligent Fleet Maintenance & Analytics Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-00897B)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2)
![Tests](https://img.shields.io/badge/Local_Tests-80_Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Educational_Prototype-orange)
[![CI](https://github.com/manuacharya/fleetassist-ai/actions/workflows/ci.yaml/badge.svg)](https://github.com/manuacharya/fleetassist-ai/actions/workflows/ci.yaml)
## Overview

FleetAssist AI is an end-to-end fleet maintenance and analytics
platform that integrates agentic AI, retrieval-augmented
generation (RAG), relational database analytics, conversational
memory and predictive maintenance machine learning.

The application enables fleet operators to interact with
maintenance documentation, retrieve vehicle service records,
analyze fleet performance and generate maintenance risk
predictions through a unified interface.

The project demonstrates the integration of artificial
intelligence, machine learning, data analytics, backend
engineering, frontend development and containerized deployment.

> This is an independent educational portfolio project.
> All fleet records, sensor readings and reference documents
> are synthetic. It is not affiliated with any truck manufacturer.

---

## Project Highlights

| Component | Achievement |
|---|---|
| Agentic AI | 7 integrated agent tools |
| RAG | Persistent multi-document vector database |
| Conversational memory | SQLite-backed independent sessions |
| Machine learning | 5 candidate classifiers evaluated |
| Training dataset | 10,000 synthetic sensor observations |
| ML input features | 11 vehicle and sensor features |
| Backend | 10 REST API endpoints |
| Frontend | 5 application pages |
| Automated testing | 80 locally passing tests |
| Deployment | Docker Compose |
| Experiment tracking | MLflow |
| Continuous integration | GitHub Actions workflow |

---

## Key Features

### 1. Fleet Analytics Dashboard

- Fleet availability and operational status.
- Total distance and fuel consumption.
- Vehicle-level fuel efficiency comparisons.
- Fleet status distribution.
- Downloadable fleet performance data.

![Fleet Dashboard](docs/screenshots/01_fleet_dashboard.png)

![Fleet Analytics](docs/screenshots/02_fleet_dashboard.png)

### 2. AI Maintenance Assistant

An AI assistant powered by Google Gemini, LangChain
and LangGraph.

- Natural language interaction.
- Dynamic tool selection and execution.
- Technical answers grounded in reference documents.
- Source filename and page-level citations.
- Persistent conversational sessions.
- Instructions to acknowledge insufficient information.
- Domain-specific response restrictions.

![RAG Assistant](docs/screenshots/02_ai_assistant.png)

### 3. Agentic Fleet Analytics

The assistant can retrieve and combine structured fleet
records using database-backed tools.

Example capabilities:

- Identify vehicles with low fuel efficiency.
- Retrieve vehicle maintenance history.
- Find vehicles by operational status.
- Compare fleet fuel performance.
- Combine database results with document retrieval.

![AI Fleet Analytics](docs/screenshots/03_ai_assistant_analytics.png)

### 4. Fleet Records Explorer

- Vehicle selection and identification.
- Current operational status.
- Latest service record.
- Complete maintenance history.
- SQLite-backed data retrieval.

![Fleet Records](docs/screenshots/04_fleet_records.png)

### 5. Predictive Maintenance

A binary classification model estimates whether maintenance
may be required within the next 30 days based on 11 vehicle
and sensor features.

The prediction service is accessible through:

- Streamlit predictive maintenance interface.
- FastAPI prediction endpoint.
- LangGraph agent tool.

![Predictive Maintenance](docs/screenshots/05_predictive_maintenance.png)

All predictions are educational demonstrations based
on synthetic training data.

### 6. System Health and API Documentation

The application includes health monitoring, dependency
readiness checks, structured API documentation and
persistent application logging.

- [System Status](docs/screenshots/06_system_status.png)
- [Swagger API Documentation](docs/screenshots/07_swagger_api.png)

---

## System Architecture

```mermaid
flowchart TD
    USER[User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]

    API --> AGENT[LangGraph Agent]
    API --> DB[(SQLite Fleet Database)]
    API --> ML[ML Prediction Service]

    AGENT <--> LLM[Google Gemini LLM]
    AGENT <--> MEMORY[(SQLite Conversation Memory)]
    AGENT --> TOOLS[Agent Tools]

    TOOLS --> DB
    TOOLS --> RAG[RAG Retrieval]
    TOOLS --> CALC[Fuel Efficiency Calculator]
    TOOLS --> ML

    RAG --> VECTOR[(ChromaDB)]
    RAG <--> EMB[Gemini Embeddings]

    ML --> MODEL[Logistic Regression Model]
```

The frontend and backend run as separate services and
communicate through REST APIs.

Docker Compose provides service orchestration and
persistent host bind mounts for runtime data.

For detailed architecture and workflow diagrams, see:

[System Architecture Documentation](docs/ARCHITECTURE.md)

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Artificial intelligence | Google Gemini, LangChain |
| Agent orchestration | LangGraph |
| Retrieval and embeddings | ChromaDB, Gemini Embeddings |
| Relational database | SQLite |
| Conversation memory | LangGraph SQLite Checkpointer |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow |
| Model persistence | Joblib |
| Data analysis | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Testing | Pytest, Pytest-cov |
| Containerization | Docker, Docker Compose |
| CI | GitHub Actions |
| Version control | Git |

---

## Agent Tools

| Tool | Function |
|---|---|
| `calculate_fuel_efficiency` | Calculate fuel efficiency |
| `get_service_record` | Retrieve latest service record |
| `search_manual` | Search maintenance reference documents |
| `get_maintenance_history` | Retrieve vehicle service history |
| `find_trucks_by_status` | Filter vehicles by operational status |
| `get_fuel_rankings` | Retrieve vehicle fuel efficiency rankings |
| `predict_truck_maintenance` | Generate predictive maintenance results |

The LangGraph workflow dynamically determines whether
tool execution is required.

Tool outputs are returned to the language model before
the final response is generated.

A recursion limit is used to prevent unbounded execution
loops.

---

## Retrieval-Augmented Generation

The RAG pipeline processes synthetic fleet operations
and maintenance reference documents.

### Configuration

| Parameter | Value |
|---|---|
| Reference documents | 2 PDFs |
| Document pages | 9 |
| Text chunks | 23 |
| Chunk size | 500 characters |
| Chunk overlap | 100 characters |
| Vector database | Persistent ChromaDB |
| Embedding model | gemini-embedding-001 |
| Retrieval candidates | Top 3 |
| Distance threshold | 0.75 |

### Retrieval Evaluation

A curated evaluation dataset containing 12 questions
was created to assess retrieval behavior, source relevance,
missing information and out-of-domain questions.

| Retrieval metric | Result |
|---|---:|
| Expected-source hit rate | 100% (9/9) |
| Mean retrieval precision | 70.37% |
| Mean retrieval recall | 100% |
| Mean reciprocal rank | 1.00 |
| Out-of-domain retrieval rejection | 2/2 |
| Average retrieval latency | 0.543 seconds |

These results represent a small synthetic evaluation
benchmark. They measure retrieval performance rather
than general answer accuracy.

Evaluation resources:

- [Evaluation Dataset](evaluation/rag_eval_dataset.json)
- [Retrieval Results](evaluation/retrieval_results.csv)
- [Answer Evaluation Results](evaluation/answer_results.csv)

---

## Predictive Maintenance Machine Learning

### Dataset

The project includes 10,000 generated sensor observations
with a binary maintenance requirement target.

The dataset contains the following features:

| Feature | Description |
|---|---|
| vehicle_age_years | Vehicle age |
| odometer_km | Total distance travelled |
| engine_temperature_c | Engine temperature |
| oil_pressure_kpa | Oil pressure |
| coolant_temperature_c | Coolant temperature |
| battery_voltage_v | Battery voltage |
| engine_vibration_mm_s | Engine vibration |
| dpf_pressure_kpa | DPF pressure |
| fuel_efficiency_kmpl | Fuel efficiency |
| days_since_service | Days since previous service |
| recent_fault_count | Recent recorded faults |

Target variable:

`maintenance_required_30d`

### Exploratory Data Analysis

Exploratory analysis includes:

- Target class distribution.
- Feature distributions.
- Correlation analysis.
- Feature relationships with the target.
- Maintenance requirement by vehicle age.
- Descriptive statistics.

![Correlation Heatmap](ml/reports/03_correlation_heatmap.png)

### Data Splitting

Stratified splitting was used to preserve the target
class distribution across datasets.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Test | 1,500 | 15% |

### Models Evaluated

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Logistic Regression was selected for the final
prediction service.

### Classification Threshold Optimization

Instead of relying on the default probability threshold
of 0.50, validation results were used to select an
operating threshold of 0.32.

| Validation metric | Threshold 0.50 | Threshold 0.32 |
|---|---:|---:|
| Accuracy | 78.20% | 77.27% |
| Precision | 70.46% | 61.44% |
| Recall | 54.39% | 76.99% |
| F1 score | 0.6139 | 0.6834 |

The lower threshold improved recall and F1 score at
the cost of additional false-positive classifications.

![Threshold Optimization](ml/reports/07_threshold_optimization.png)

### Final Held-Out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 74.67% |
| Precision | 57.91% |
| Recall | 74.42% |
| F1 score | 0.6514 |
| ROC AUC | 0.8489 |
| Average precision | 0.7370 |
| Classification threshold | 0.32 |

![Test Confusion Matrix](ml/reports/11_test_confusion_matrix.png)

The final model identified 355 of 477 maintenance-positive
test observations, with 122 false negatives.

These metrics demonstrate performance on generated data
and must not be interpreted as evidence of effectiveness
on real-world vehicle telemetry.

### MLflow Integration

MLflow is used for:

- Experiment tracking.
- Model parameter logging.
- Evaluation metric logging.
- Artifact storage.
- Model registration.
- Dataset fingerprinting.

The selected model is serialized using Joblib.

Model persistence is verified by comparing predictions
before and after serialization.

The locally generated model artifact and MLflow tracking
database are intentionally excluded from version control.

Additional resources:

- [Model Comparison](ml/reports/model_comparison.csv)
- [Threshold Comparison](ml/reports/threshold_comparison.csv)
- [Final Test Metrics](ml/reports/test_metrics.csv)
- [Model Metadata](ml/models/model_metadata.json)
- [Complete ML Reports](ml/reports/)

---

## REST API

The backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Backend health |
| GET | `/ready` | Dependency readiness |
| POST | `/chat` | Conversational AI |
| GET | `/fleet/summary` | Fleet KPIs |
| GET | `/fleet/fuel-efficiency` | Fuel efficiency rankings |
| GET | `/fleet/trucks` | Vehicles filtered by status |
| GET | `/fleet/trucks/{truck_id}/latest-service` | Latest service record |
| GET | `/fleet/trucks/{truck_id}/maintenance-history` | Maintenance history |
| POST | `/predict/maintenance` | ML prediction |

Interactive API documentation is available at:

`http://127.0.0.1:8000/docs`

---

## Testing and Quality Assurance

The application includes automated unit, integration
and mocked API tests.

| Test category | Passing tests |
|---|---:|
| Basic functionality | 3 |
| Database | 8 |
| Existing API | 14 |
| Mock agent | 6 |
| Existing agent tools | 9 |
| Prediction API | 18 |
| Prediction service | 10 |
| Prediction agent tool | 12 |
| **Total** | **80** |

All 80 tests passed in an isolated Docker environment
using a clean copy of the repository.

The test environment did not require a real Gemini API
key, an existing fleet database or a trained model artifact.

### Local Test Execution

```bash
GEMINI_API_KEY=ci-placeholder-key python -m pytest tests/ -v
```

### Continuous Integration

A GitHub Actions workflow is configured to:

1. Check out the repository.
2. Configure Python 3.12.
3. Install dependencies.
4. Check dependency compatibility.
5. Run automated tests.
6. Generate a coverage report.

---

## Application Observability

The application includes structured logging with
rotating log files.

Logged events include:

- Agent request latency.
- LLM invocation latency.
- Tool execution latency.
- Vector retrieval latency.
- Retrieved and accepted document counts.
- API request status.
- Application errors.

### Example Local Docker Measurements

| Operation | Observed latency |
|---|---:|
| Predictive maintenance tool | 9 ms |
| Maintenance history tool | 8 ms |
| Fuel rankings tool | 3 ms |
| Vector retrieval | 703 ms |
| Complete compound AI request | 15.197 s |
| Complete ML agent request | 31.620 s |

These measurements are individual observations from
local end-to-end testing, not comprehensive benchmarks
or guaranteed response times.

---

## Installation and Usage

### Prerequisites

- Python 3.12
- Git
- Gemini API key
- Internet connection
- Docker and Docker Compose (optional)

### Quick Setup

From the cloned repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip check

cp .env.example .env
```

Configure your Gemini API key inside `.env`.

Initialize the required resources:

```bash
python database_setup.py
python database_seed.py
python ingest_documents.py
python ml/save_model.py
```

### Run with Docker

```bash
docker compose build
docker compose up -d
```

Open the frontend at:

`http://127.0.0.1:8501`

Stop the application:

```bash
docker compose down
```

Depending on your Docker configuration, commands may
require sudo.

For detailed native execution, Docker configuration,
model regeneration, testing and MLflow instructions,
see:

[Complete Installation Guide](docs/INSTALLATION.md)

---

## Repository Structure

```text
fleetassist-ai/
├── .github/workflows/
│   └── ci.yaml
├── .streamlit/
│   └── config.toml
├── data/
│   ├── fleet_operations.pdf
│   ├── truck_maintenance.pdf
│   └── truck_sensor_data.csv
├── docs/
│   ├── screenshots/
│   ├── ARCHITECTURE.md
│   └── INSTALLATION.md
├── evaluation/
│   ├── rag_eval_dataset.json
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   └── evaluation reports
├── ml/
│   ├── models/
│   ├── reports/
│   ├── generate_dataset.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── track_experiments.py
│   └── save_model.py
├── tests/
├── api.py
├── api_client.py
├── agent_service.py
├── database.py
├── database_setup.py
├── database_seed.py
├── ingest_documents.py
├── langgraph_app.py
├── retrieval.py
├── logging_config.py
├── prediction_schemas.py
├── prediction_service.py
├── predictive_maintenance_page.py
├── streamlit_app.py
├── Dockerfile.backend
├── Dockerfile.frontend
├── compose.yaml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Earlier development prototypes are also retained to
demonstrate the evolution of the project.

---

## Development Roadmap

| Version | Milestone |
|---|---|
| V1 | Python LLM chatbot |
| V2 | LangChain RAG pipeline |
| V3 | Tool-calling AI agent |
| V4 | LangGraph orchestration |
| V5 | Git and SQLite integration |
| V6 | Persistent RAG and conversational memory |
| V7 | FastAPI backend |
| V8 | Streamlit frontend |
| V9 | Automated testing, evaluation and observability |
| V10 | Docker and GitHub Actions |
| V11 | Predictive maintenance ML and MLflow |
| V12 | Documentation and portfolio release |

---

## Limitations

- All fleet records and sensor observations are synthetic.
- Reference documents are educational and are not official
  manufacturer maintenance manuals.
- ML performance has not been validated on real vehicle data.
- LLM-generated answers may contain inaccuracies.
- Gemini connectivity and usage limits affect availability.
- Production authentication and authorization are not implemented.
- Agent requests are serialized within the application.
- Readiness checks do not verify live Gemini connectivity
  or trained model availability.
- Model probabilities should not be treated as calibrated
  real-world maintenance risk estimates.
- The application is designed for local demonstration rather
  than production deployment.

---

## Future Enhancements

Potential extensions include:

- Power BI fleet analytics dashboard.
- Real-world telemetry integration.
- Automated data ingestion pipelines.
- Role-based access control.
- Model drift and performance monitoring.
- Improved dependency management.
- Cloud deployment and horizontal scaling.
- Expanded RAG evaluation datasets.

These are proposed enhancements, not implemented features.

---

## Disclaimer

FleetAssist AI is an independent educational software
engineering, data analytics and artificial intelligence
portfolio project.

It must not be used to make safety-critical vehicle
maintenance decisions or replace professional inspection.

---

## License

This project is released under the MIT License.

See the [LICENSE](LICENSE) file for details.

---