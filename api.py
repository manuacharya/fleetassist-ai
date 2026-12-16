from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from uuid import uuid4, UUID
from contextlib import asynccontextmanager
import logging
from database import get_fleet_summary
from langgraph.errors import GraphRecursionError
import os
from database import get_connection
from retrieval import vector_store
from agent_service import (
    ask_agent,
    initialize_agent,
    shutdown_agent,
    check_memory
)
from database import (
    get_latest_service,
    get_service_history,
    get_trucks_by_status,
    get_fleet_fuel_efficiency
)
from prediction_service import predict_maintenance

from prediction_schemas import (
    MaintenancePredictionRequest,
    MaintenancePredictionResponse
)

logger = logging.getLogger(__name__)


# Application lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_agent()

    try:

        yield

    finally:

        shutdown_agent()


app = FastAPI(
    title="Truck Maintenance AI Assistant",
    version="1.0.0",
    lifespan=lifespan
)


# Request model
class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question for the AI assistant"
    )

    session_id: UUID | None = None

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value):

        if isinstance(value, str):
            return value.strip()

        return value


# Response model
class ChatResponse(BaseModel):

    session_id: UUID
    question: str
    answer: str


@app.get("/")
def home():

    return {
        "message": "Truck Maintenance AI Assistant API"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    session_id = request.session_id or uuid4()

    try:

        answer = ask_agent(
            question=request.question,
            session_id=str(session_id)
        )

        return ChatResponse(
            session_id=session_id,
            question=request.question,
            answer=answer
        )

    except GraphRecursionError:

        raise HTTPException(
            status_code=500,
            detail="Agent execution limit reached. Start a new session."
        )

    except Exception:

        logger.exception("Agent execution failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question."
        )

    
# Fleet analytics endpoints

@app.get("/fleet/fuel-efficiency", tags=["Fleet Analytics"])
def fuel_efficiency():

    return get_fleet_fuel_efficiency()


@app.get("/fleet/trucks", tags=["Fleet Analytics"])
def trucks_by_status(status: str):

    return get_trucks_by_status(status)


@app.get(
    "/fleet/trucks/{truck_id}/latest-service",
    tags=["Fleet Analytics"]
)
def latest_service(truck_id: str):

    record = get_latest_service(truck_id)

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="No service record found."
        )

    return record


@app.get(
    "/fleet/trucks/{truck_id}/maintenance-history",
    tags=["Fleet Analytics"]
)
def maintenance_history(truck_id: str):

    records = get_service_history(truck_id)

    return records

@app.get("/fleet/summary", tags=["Fleet Analytics"])
def fleet_summary():

    return get_fleet_summary()

@app.get("/ready", tags=["System"])
def readiness_check():

    checks = {}

    # Fleet database check
    try:

        conn = get_connection()

        try:
            conn.execute("SELECT COUNT(*) FROM trucks").fetchone()
            checks["fleet_database"] = "ready"

        finally:
            conn.close()

    except Exception:
        checks["fleet_database"] = "unavailable"

    # Vector database check
    try:

        chunk_count = len(vector_store.get()["ids"])

        checks["vector_database"] = (
            "ready" if chunk_count > 0 else "empty"
        )

    except Exception:
        checks["vector_database"] = "unavailable"

    # Conversation memory check
    try:

        checks["conversation_memory"] = (
            "ready"
            if check_memory()
            else "unavailable"
        )

    except Exception:

        checks["conversation_memory"] = "unavailable"

    # Gemini configuration check
    checks["gemini_api_key"] = (
        "configured"
        if os.getenv("GEMINI_API_KEY")
        else "missing"
    )

    is_ready = all(
        status in ["ready", "configured"]
        for status in checks.values()
    )

    result = {
        "status": "ready" if is_ready else "not_ready",
        "checks": checks
    }

    if not is_ready:

        raise HTTPException(
            status_code=503,
            detail=result
        )

    return result


@app.post(
    "/predict/maintenance",
    response_model=MaintenancePredictionResponse,
    tags=["Predictive Maintenance"]
)
def maintenance_prediction(
    request: MaintenancePredictionRequest
):

    try:

        result = predict_maintenance(
            request.model_dump()
        )

        return result

    except FileNotFoundError:

        raise HTTPException(
            status_code=503,
            detail="Maintenance model unavailable."
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except Exception:

        logger.exception(
            "Maintenance prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Maintenance prediction failed."
        )
