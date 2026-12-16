from threading import Lock
from time import perf_counter
from logging_config import logger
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

    start_time = perf_counter()

    logger.info(
        "Agent request started | session_id=%s",
        session_id
    )

    config = {
        "configurable": {
            "thread_id": session_id
        },
        "recursion_limit": 10
    }

    try:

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

            answer = result["messages"][-1].text

        logger.info(
            "Agent request completed | "
            "session_id=%s | latency=%.3fs",
            session_id,
            perf_counter() - start_time
        )

        return answer

    except Exception:

        logger.exception(
            "Agent request failed | "
            "session_id=%s | latency=%.3fs",
            session_id,
            perf_counter() - start_time
        )

        raise