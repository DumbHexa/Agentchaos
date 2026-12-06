from typing import TypedDict


class GraphState(TypedDict):
    events: list[str]


def branch_a(state):
    return {"events": state["events"] + ["a"]}


def branch_b(state):
    return {"events": state["events"] + ["b"]}
