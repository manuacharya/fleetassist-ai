from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    number: int


def add_five(state: State):
    return {"number": state["number"] + 5}


def multiply_two(state: State):
    return {"number": state["number"] * 2}


builder = StateGraph(State)

builder.add_node("add", add_five)
builder.add_node("multiply", multiply_two)

builder.add_edge(START, "add")
builder.add_edge("add", "multiply")
builder.add_edge("multiply", END)

graph = builder.compile()

result = graph.invoke({"number": 10})

print(result)