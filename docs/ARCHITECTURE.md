
# FleetAssist AI — System Architecture

## 1. Architecture Overview

FleetAssist AI combines agentic artificial intelligence,
retrieval-augmented generation, relational database analytics
and machine learning within a containerized application.

The system separates presentation, API, orchestration,
data access and machine learning responsibilities.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]
    API --> LG[LangGraph Agent]
    API --> DB[(SQLite Fleet Database)]
    API --> ML[Prediction Service]
    LG <--> LLM[Gemini LLM]
    LG --> T[Agent Tools]
    LG <--> MEM[(SQLite Conversation Memory)]
    T --> RAG[RAG Retrieval]
    T --> DB
    T --> CALC[Fuel Efficiency Calculator]
    T --> ML
    RAG --> CH[(ChromaDB Vector Store)]
    RAG <--> EMB[Gemini Embeddings]
    ML --> MODEL[Logistic Regression Model]
```

## 2. Technology Stack

| Layer | Technology |
|---|---|
| Programming language | Python 3.12 |
| Large language model | Google Gemini |
| LLM integration | LangChain |
| Agent orchestration | LangGraph |
| Embeddings | Gemini Embeddings |
| Vector database | ChromaDB |
| Relational database | SQLite |
| Conversation persistence | LangGraph SQLite Checkpointer |
| Backend API | FastAPI, Uvicorn |
| Input validation | Pydantic |
| Frontend | Streamlit |
| Data visualization | Plotly, Matplotlib, Seaborn |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow |
| Model serialization | Joblib |
| Containerization | Docker, Docker Compose |
| Automated testing | Pytest, Pytest-cov |
| Continuous integration | GitHub Actions |
| Version control | Git |

## 3. LangGraph Agent Workflow

The agent determines whether a user request requires
external tools or can be answered directly.

Tool execution results are returned to the LLM before
the final response is generated.

```mermaid
flowchart TD
    START([Start]) --> INPUT[User Message]
    INPUT --> AGENT[Agent Node]
    AGENT --> LLM[Gemini LLM]
    LLM --> DECISION{Tool calls required?}
    DECISION -->|Yes| TOOLS[Tools Node]
    TOOLS --> RESULT[Tool Results]
    RESULT --> AGENT
    DECISION -->|No| RESPONSE[Final Response]
    RESPONSE --> END([End])
```

The workflow uses a recursion limit to prevent
unbounded tool execution loops.

Conversation state is persisted using an SQLite
checkpointer and independent session identifiers.

### Available Agent Tools

| Tool | Purpose |
|---|---|
| calculate_fuel_efficiency | Calculate distance per litre |
| get_service_record | Retrieve latest service record |
| search_manual | Search reference documents |
| get_maintenance_history | Retrieve service history |
| find_trucks_by_status | Filter fleet vehicles |
| get_fuel_rankings | Compare fleet fuel efficiency |
| predict_truck_maintenance | Generate ML predictions |

## 4. Retrieval-Augmented Generation Pipeline

### Document Ingestion

```mermaid
flowchart LR
    PDF[Reference PDFs] --> LOAD[PDF Text Extraction]
    LOAD --> SPLIT[Text Chunking]
    SPLIT --> EMB[Gemini Embeddings]
    EMB --> STORE[(Persistent ChromaDB)]
```

Configuration:

- Chunk size: 500 characters
- Chunk overlap: 100 characters
- Embedding model: models/gemini-embedding-001
- Source filename and page metadata retained
- Persistent local vector storage

### Retrieval and Answer Generation

```mermaid
flowchart TD
    Q[User Question] --> EMB[Generate Query Embedding]
    EMB --> SEARCH[Vector Similarity Search]
    STORE[(ChromaDB)] --> SEARCH
    SEARCH --> TOP[Top 3 Candidates]
    TOP --> FILTER{Pass distance threshold?}
    FILTER -->|Yes| CONTEXT[Relevant Context]
    FILTER -->|No| EMPTY[No relevant evidence]
    CONTEXT --> LLM[Gemini LLM]
    EMPTY --> LLM
    LLM --> ANSWER[Grounded Answer or Insufficient Evidence]
```

Retrieval uses a configurable distance threshold of 0.75.

Technical answers are instructed to reference source
documents and page numbers. Missing information should
be acknowledged rather than invented.

These safeguards reduce unsupported answers but do not
guarantee complete factual accuracy.

## 5. Predictive Maintenance ML Pipeline

```mermaid
flowchart TD
    DATA[Synthetic Sensor Dataset - 10000 Records]
    DATA --> EDA[Exploratory Data Analysis]
    DATA --> PRE[Data Preprocessing]
    PRE --> SPLIT[Stratified Data Split]
    SPLIT --> TRAIN[Training - 7000]
    SPLIT --> VAL[Validation - 1500]
    SPLIT --> TEST[Test - 1500]
    TRAIN --> MODELS[Train Candidate Models]
    MODELS --> EVAL[Validation Evaluation]
    VAL --> EVAL
    EVAL --> THRESH[Threshold Optimization]
    THRESH --> FINAL[Selected Logistic Regression]
    FINAL --> HOLDOUT[Held-out Test Evaluation]
    TEST --> HOLDOUT
    HOLDOUT --> MLFLOW[MLflow Tracking]
    HOLDOUT --> JOBLIB[Joblib Model Artifact]
    JOBLIB --> SERVE[Prediction Service]
    SERVE --> API[FastAPI Endpoint]
    SERVE --> AGENT[LangGraph Tool]
```

### Models Evaluated

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

### Final Model

- Algorithm: Logistic Regression
- Input features: 11
- Prediction horizon: 30 days
- Classification threshold: 0.32
- Random state: 42
- Training data: Synthetic

### Held-out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 74.67% |
| Precision | 57.91% |
| Recall | 74.42% |
| F1 score | 0.6514 |
| ROC AUC | 0.8489 |
| Average precision | 0.7370 |

The classification threshold was selected using
validation data before evaluating the held-out test set.

These results describe performance on synthetic data,
not real-world predictive maintenance capability.

## 6. Docker Deployment Architecture

```mermaid
flowchart TD
    USER[Browser]

    subgraph HOST[Local Host]
        USER

        subgraph DOCKER[Docker Compose Network]
            FRONT[Streamlit Container - Port 8501]
            BACK[FastAPI Container - Port 8000]
            FRONT --> BACK
        end

        DATA[(Fleet and Conversation Databases)]
        CHROMA[(Persistent Vector Store)]
        MODEL[Trained Model - Read Only]
        LOGS[Application Logs]
    end

    USER --> FRONT
    BACK --> DATA
    BACK --> CHROMA
    BACK --> MODEL
    BACK --> LOGS
    BACK <--> GEMINI[Google Gemini API]
```

The backend and frontend run in separate containers
connected through a Docker Compose network.

Host bind mounts preserve runtime data when containers
are stopped or replaced.

The trained model directory is mounted read-only.

Both published application ports are restricted to
localhost for local demonstration.

## 7. Testing and Continuous Integration

```mermaid
flowchart TD
    PUSH[Git Push or Pull Request]
    PUSH --> CHECKOUT[Checkout Repository]
    CHECKOUT --> PYTHON[Configure Python 3.12]
    PYTHON --> DEPS[Install Dependencies]
    DEPS --> CHECK[Dependency Compatibility Check]
    CHECK --> TEST[Run Pytest Suite]
    TEST --> COVERAGE[Generate Coverage Report]
```

The automated test suite includes:

- Database queries and fleet analytics
- API endpoints
- Input validation
- Agent session handling
- Tool invocation
- Predictive maintenance service
- Classification threshold boundary cases
- Missing model and error handling

All 80 tests passed in an isolated local Docker test
environment without a real Gemini API key or an existing
trained model artifact.

Remote GitHub Actions execution must be verified
after repository publication.

## 8. Application Observability

The application records:

- Agent request execution time
- LLM invocation latency
- Tool execution latency
- Retrieval latency
- Number of retrieved and accepted documents
- API request status
- Runtime errors

Logs are persisted using rotating log files.

## 9. Architectural Limitations

- The application is a local educational prototype.
- Fleet records, sensor readings and reference manuals
  are synthetic.
- No manufacturer-certified maintenance recommendations
  are provided.
- Authentication and authorization are not implemented.
- Agent requests are serialized using an application lock.
- Conversation history is stored locally.
- Readiness checks do not verify live Gemini connectivity
  or trained model availability.
- ML predictions require all 11 sensor input features.
- Real-world model validation and drift monitoring
  are not implemented.
- Cloud deployment and horizontal scaling are outside
  the current project scope.
