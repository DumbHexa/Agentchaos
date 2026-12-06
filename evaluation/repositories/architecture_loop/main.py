from langgraph.graph import END


def route(state):
    if state.get("done"):
        return END
    return "work"


def work(state):
    return {"attempts": state.get("attempts", 0) + 1}
