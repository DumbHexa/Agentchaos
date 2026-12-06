ALLOWED_ACTIONS = {"status": lambda: "ok"}


def run_agent_tool(action):
    return ALLOWED_ACTIONS[action]()
