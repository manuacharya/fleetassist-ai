from uuid import uuid4

from agent_service import (
    ask_agent,
    initialize_agent,
    shutdown_agent
)


if __name__ == "__main__":

    session_id = str(uuid4())

    initialize_agent()

    try:

        print("Session ID:", session_id)

        answer = ask_agent(
            "Which truck has the lowest fuel efficiency?",
            session_id
        )

        print("\nAnswer 1:", answer)

        answer = ask_agent(
            "What is its maintenance history?",
            session_id
        )

        print("\nAnswer 2:", answer)

    finally:

        shutdown_agent()