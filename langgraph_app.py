import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages import ToolMessage
from langgraph.graph import (
    StateGraph, MessagesState, START, END
)
from langgraph.errors import GraphRecursionError
from database import (
    get_latest_service,
    get_service_history,
    get_trucks_by_status,
    get_fleet_fuel_efficiency
)


load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)

reader = PdfReader("data/truck_maintenance.pdf")

documents = []

for i, page in enumerate(reader.pages):
    documents.append(Document(
        page_content=page.extract_text(),
        metadata={
            "source": "truck_maintenance.pdf",
            "page": i + 1
        }
    ))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=os.getenv("GEMINI_API_KEY")
)

vector_store = InMemoryVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings
)

print("Vector store ready.")

@tool
def calculate_fuel_efficiency(
    distance_km: float,
    fuel_litres: float
) -> float:
    """Calculate truck fuel efficiency in kilometres per litre."""

    if fuel_litres <= 0:
        raise ValueError("Fuel consumed must be positive.")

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
    """Search the synthetic truck maintenance reference for
    technical information, maintenance concepts and fault cases."""

    results = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        f"Page {doc.metadata['page']}:\n{doc.page_content}"
        for doc in results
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

tools = [
    calculate_fuel_efficiency,
    get_service_record,
    search_manual,
    get_maintenance_history,
    find_trucks_by_status,
    get_fuel_rankings
]

tool_map = {
    tool.name: tool for tool in tools
}

llm_with_tools = llm.bind_tools(tools)

def agent_node(state: MessagesState):

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {"messages": [response]}

def tools_node(state: MessagesState):

    last_message = state["messages"][-1]

    results = []

    for tool_call in last_message.tool_calls:

        print("\nSelected tool:", tool_call["name"])
        print("Arguments:", tool_call["args"])

        try:
            selected_tool = tool_map[tool_call["name"]]

            tool_result = selected_tool.invoke(tool_call)

        except Exception as e:
            tool_result = ToolMessage(
                content=f"Tool execution failed: {str(e)}",
                tool_call_id=tool_call["id"]
            )

        print("Tool result:", tool_result.content)

        results.append(tool_result)

    return {"messages": results}

def route_agent(state: MessagesState):

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END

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

graph = builder.compile()

print(graph.get_graph().draw_mermaid())

question = input("\nYou: ")

messages = [
    SystemMessage(content="""
    You are a Truck Maintenance AI Assistant.

    Tool usage:
    - Use search_manual for technical maintenance questions.
    - Use get_service_record for the latest service record.
    - Use get_maintenance_history for complete service history.
    - Use find_trucks_by_status to filter trucks by status.
    - Use get_fuel_rankings for stored fleet fuel efficiency.
    - Use calculate_fuel_efficiency for user-provided
    distance and fuel calculations.

    Use multiple tools when necessary.

    Base technical answers on retrieved document context.
    Cite relevant document page numbers.
    Base fleet data answers on database tool results.
    Do not invent missing information.
    Politely decline unrelated questions.

    All documents and fleet records are synthetic.
    Do not provide definitive diagnoses or servicing instructions.
    Keep answers concise and structured.
    """),
    HumanMessage(content=question)
]
try:
    result = graph.invoke(
        {"messages": messages},
        config={"recursion_limit": 10}
    )
    print("\n--- Graph State ---")

    for message in result["messages"]:
        print(type(message).__name__)

    print("\nAI:", result["messages"][-1].text)

except GraphRecursionError:
    print("Maximum graph execution steps reached.")