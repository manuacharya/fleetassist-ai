from threading import Lock

from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph_app import create_agent, SYSTEM_PROMPT


agent_lock = Lock()

graph = None
memory_connection = None


def initialize_agent():

    global graph, memory_connection

    with agent_lock:

        if graph is None:

            graph, memory_connection = create_agent()


def shutdown_agent():

    global graph, memory_connection

    with agent_lock:

        if memory_connection is not None:

            memory_connection.close()

        graph = None
        memory_connection = None


def check_memory():

    with agent_lock:

        if memory_connection is None:
            return False

        memory_connection.execute(
            "SELECT 1"
        ).fetchone()

        return True


def ask_agent(question: str, session_id: str) -> str:

    config = {
        "configurable": {
            "thread_id": session_id
        },
        "recursion_limit": 10
    }

    with agent_lock:

        if graph is None:

            raise RuntimeError(
                "Agent has not been initialized."
            )

        existing_state = graph.get_state(config)

        if not existing_state.values.get("messages"):

            graph.update_state(
                config,
                {
                    "messages": [
                        SystemMessage(
                            content=SYSTEM_PROMPT
                        )
                    ]
                }
            )

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config=config
        )

        return result["messages"][-1].text