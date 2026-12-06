import operator
from typing import Annotated, TypedDict


class GraphState(TypedDict):
    events: Annotated[list[str], operator.add]
