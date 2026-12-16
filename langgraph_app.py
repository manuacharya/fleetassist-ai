import os
from dotenv import load_dotenv
from uuid import uuid4
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from time import perf_counter
from logging_config import logger
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)
import json

from prediction_service import predict_maintenance
from prediction_schemas import MaintenancePredictionRequest
from langgraph.errors import GraphRecursionError

from database import (
    get_latest_service,
    get_service_history,
    get_trucks_by_status,
    get_fleet_fuel_efficiency
)
import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from retrieval import retrieve_documents


# --------------------------------------------------
# 1. Environment and LLM initialization
# --------------------------------------------------

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)


# --------------------------------------------------
# 2. Agent tools
# --------------------------------------------------

@tool
def calculate_fuel_efficiency(
    distance_km: float,
    fuel_litres: float
) -> float:
    """Calculate truck fuel efficiency in kilometres per litre."""

    if fuel_litres <= 0:
        raise ValueError("Fuel consumed must be positive.")

    if distance_km < 0:
        raise ValueError("Distance cannot be negative.")

    return round(distance_km / fuel_litres, 2)


@tool
def get_service_record(truck_id: str) -> str:
    """Retrieve the latest maintenance service record
    for a truck using its truck ID."""

    record = get_latest_service(truck_id)

    if record is None:
        return "No service record found for this truck."

    return str(record)


@tool
def search_manual(question: str) -> str:
    """Search the synthetic truck maintenance knowledge base
    for technical information, maintenance concepts
    and fault cases."""

    results = retrieve_documents(question)

    if not results:
        return (
            "No sufficiently relevant information "
            "found in the knowledge base."
        )

    context = "\n\n".join(
        f"Source: {doc.metadata['source']}\n"
        f"Page: {doc.metadata['page']}\n"
        f"Content:\n{doc.page_content}"
        for doc, score in results
    )

    return context


@tool
def get_maintenance_history(truck_id: str) -> str:
    """Retrieve the complete maintenance history
    of a truck using its truck ID."""

    records = get_service_history(truck_id)

    if not records:
        return "No maintenance history found."

    return str(records)


@tool
def find_trucks_by_status(status: str) -> str:
    """Find trucks by fleet status.
    Valid statuses include Active, Under maintenance,
    and Awaiting inspection."""

    records = get_trucks_by_status(status)

    if not records:
        return "No trucks found with this status."

    return str(records)


@tool
def get_fuel_rankings() -> str:
    """Retrieve fleet fuel efficiency rankings in km/L,
    ordered from highest to lowest efficiency,
    using stored fuel consumption records."""

    records = get_fleet_fuel_efficiency()

    if not records:
        return "No fuel records available."

    return str(records)


@tool(args_schema=MaintenancePredictionRequest)
def predict_truck_maintenance(
    vehicle_age_years: int,
    odometer_km: float,
    engine_temperature_c: float,
    oil_pressure_kpa: float,
    coolant_temperature_c: float,
    battery_voltage_v: float,
    engine_vibration_mm_s: float,
    dpf_pressure_kpa: float,
    fuel_efficiency_kmpl: float,
    days_since_service: int,
    recent_fault_count: int
) -> str:
    """
    Predict whether a truck may require maintenance
    within the next 30 days using a trained machine
    learning model.

    All 11 sensor and vehicle features are required.
    Never invent or estimate missing readings.

    The model is trained on synthetic data and is
    intended for educational demonstrations only.
    """

    sensor_data = {
        "vehicle_age_years": vehicle_age_years,
        "odometer_km": odometer_km,
        "engine_temperature_c": engine_temperature_c,
        "oil_pressure_kpa": oil_pressure_kpa,
        "coolant_temperature_c": coolant_temperature_c,
        "battery_voltage_v": battery_voltage_v,
        "engine_vibration_mm_s": engine_vibration_mm_s,
        "dpf_pressure_kpa": dpf_pressure_kpa,
        "fuel_efficiency_kmpl": fuel_efficiency_kmpl,
        "days_since_service": days_since_service,
        "recent_fault_count": recent_fault_count
    }

    result = predict_maintenance(sensor_data)

    return json.dumps(result)

# --------------------------------------------------
# 3. Tool registration
# --------------------------------------------------
tools = [
    calculate_fuel_efficiency,
    get_service_record,
    search_manual,
    get_maintenance_history,
    find_trucks_by_status,
    get_fuel_rankings,
    predict_truck_maintenance
]

tool_map = {
    tool.name: tool for tool in tools
}

llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------------
# 4. Agent node
# --------------------------------------------------

def agent_node(state: MessagesState):

    start_time = perf_counter()

    logger.info("LLM invocation started")

    try:

        response = llm_with_tools.invoke(
            state["messages"]
        )

        latency = perf_counter() - start_time

        logger.info(
            "LLM invocation completed | "
            "tool_calls=%s | latency=%.3fs",
            len(response.tool_calls or []),
            latency
        )

        return {"messages": [response]}

    except Exception:

        logger.exception("LLM invocation failed")

        raise


# --------------------------------------------------
# 5. Tool execution node
# --------------------------------------------------
def tools_node(state: MessagesState):

    tool_calls = state["messages"][-1].tool_calls

    tool_messages = []

    for tool_call in tool_calls:

        tool_name = tool_call["name"]

        start_time = perf_counter()

        logger.info(
            "Tool execution started | tool=%s",
            tool_name
        )

        try:

            selected_tool = tool_map[tool_name]

            result = selected_tool.invoke(tool_call)

            tool_messages.append(result)

            logger.info(
                "Tool execution completed | "
                "tool=%s | latency=%.3fs",
                tool_name,
                perf_counter() - start_time
            )

        except Exception as error:

            logger.exception(
                "Tool execution failed | tool=%s",
                tool_name
            )

            tool_messages.append(
                ToolMessage(
                    content=f"Tool execution failed: {error}",
                    tool_call_id=tool_call["id"]
                )
            )

    return {"messages": tool_messages}

# --------------------------------------------------
# 6. Conditional routing
# --------------------------------------------------

def route_agent(state: MessagesState):

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END


# --------------------------------------------------
# 7. Build LangGraph workflow
# --------------------------------------------------

builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    route_agent,
    {
        "tools": "tools",
        END: END
    }
)

builder.add_edge("tools", "agent")

BASE_DIR = Path(__file__).resolve().parent

MEMORY_DB_PATH = BASE_DIR / "data" / "conversation.db"

def create_agent():

    connection = sqlite3.connect(
        MEMORY_DB_PATH,
        check_same_thread=False
    )

    try:

        memory = SqliteSaver(connection)

        graph = builder.compile(
            checkpointer=memory
        )

        return graph, connection

    except Exception:

        connection.close()
        raise


# --------------------------------------------------
# 8. System prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a Truck Maintenance AI Assistant.

Your purpose is to assist users with truck maintenance
concepts, synthetic fleet records and fleet analytics.

Tool usage:
- Use search_manual for technical maintenance questions.
- Use get_service_record for the latest service record.
- Use get_maintenance_history for complete service history.
- Use find_trucks_by_status to filter trucks by status.
- Use get_fuel_rankings for stored fleet fuel efficiency.
- Use calculate_fuel_efficiency for user-provided
  distance and fuel calculations.

Tool execution rules:
- Use multiple tools when necessary.
- Avoid redundant tool calls when the required information
  is already available in previous tool results.
- Do not invent tool results.
- If a tool fails, clearly communicate the limitation.

Knowledge base rules:
- Base technical answers only on retrieved document context.
- Cite technical information using the source filename
  and page number.

Citation example:
[truck_maintenance.pdf, Page 3]

- If the retrieved context does not contain the requested
  information, explicitly state that it is unavailable.
- If no sufficiently relevant documents are retrieved,
  do not generate an unsupported technical answer.
- Do not invent specifications, thresholds, oil capacities,
  torque values or service intervals.

Fleet data rules:
- Base fleet data answers on database tool results.
- Do not invent missing records.
- Do not infer causation from correlation in fleet records.
- Distinguish reported issues from confirmed diagnoses.

Safety and scope:
- All documents and fleet records are synthetic.
- Clearly identify reference material as synthetic.
- Do not provide definitive diagnoses or servicing instructions.
- Politely decline unrelated questions.

Response style:
- Keep answers concise, accurate and structured.
- Use headings and bullet points when helpful.
- Include appropriate units for numerical results.

PREDICTIVE MAINTENANCE RULES:

- Use predict_truck_maintenance when the user
  requests a predictive maintenance assessment.

- All 11 required input features must be provided
  explicitly by the user or obtained from a
  verified data source.

- Never invent, assume or estimate missing sensor
  readings.

- If required features are missing, ask the user
  to provide them before invoking the tool.

- Report the model's predicted probability,
  classification threshold and prediction label.

- Do not change the classification threshold.

- Clearly state that the model was trained on
  synthetic data for educational purposes.

- A Not Required prediction does not establish
  that a vehicle is safe to operate.

- Do not present the prediction as a confirmed
  diagnosis or substitute for professional
  inspection.

- If the prediction tool fails, explain that the
  assessment is unavailable. Do not fabricate
  a prediction.
"""
# --------------------------------------------------
# 9. Conversation session management
# --------------------------------------------------

def create_session_id():

    return str(uuid4())


def initialize_session(thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 10
    }

    existing_state = graph.get_state(config)

    if not existing_state.values.get("messages"):

        graph.update_state(
            config,
            {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT)
                ]
            }
        )

        print("\nNew conversation initialized.")

    else:

        print("\nPrevious conversation restored.")

    print("Session ID:", thread_id)

    return config


# --------------------------------------------------
# 10. Main application
# --------------------------------------------------

if __name__ == "__main__":
    graph, memory_connection = create_agent()
    print("\nTruck Maintenance AI Assistant")
    print("SQLite + ChromaDB + LangGraph")
    print("Persistent Conversational Memory")
    print("-" * 45)

    try:

        print("\n1. Start a new conversation")
        print("2. Resume an existing conversation")

        choice = input("\nSelect an option: ").strip()

        if choice == "2":

            thread_id = input(
                "Enter session ID: "
            ).strip()

            if not thread_id:
                thread_id = create_session_id()

        else:

            thread_id = create_session_id()

        config = initialize_session(thread_id)

        print("\nAvailable commands:")
        print("new     - Start a new conversation")
        print("session - Display current session ID")
        print("exit    - Close application")

        while True:

            question = input("\nYou: ").strip()

            if not question:

                print("Please enter a valid question.")
                continue

            if question.lower() in ["exit", "quit"]:

                print("Goodbye!")
                break

            if question.lower() == "session":

                print("Current session ID:", thread_id)
                continue

            if question.lower() == "new":

                thread_id = create_session_id()

                config = initialize_session(thread_id)

                continue

            try:

                result = graph.invoke(
                    {
                        "messages": [
                            HumanMessage(content=question)
                        ]
                    },
                    config=config
                )

                print(
                    "\nAI:",
                    result["messages"][-1].text
                )

            except GraphRecursionError:

                print(
                    "Maximum graph execution steps reached."
                )

                print(
                    "Use 'new' to start a fresh conversation."
                )

                break

    finally:

        memory_connection.close()