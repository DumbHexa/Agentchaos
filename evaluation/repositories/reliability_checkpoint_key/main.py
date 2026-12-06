from uuid import uuid4


def create_order_node(state, service):
    key = str(uuid4())
    return {"order_id": service.create(key, state["items"])}
