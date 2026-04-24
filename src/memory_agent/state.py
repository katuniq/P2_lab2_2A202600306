from __future__ import annotations

from typing import Any, Literal, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class Episode(TypedDict, total=False):
    summary: str
    outcome: str
    tags: list[str]


class MemoryState(TypedDict):
    messages: list[Message]
    user_profile: dict[str, str]
    episodes: list[Episode]
    semantic_hits: list[str]
    memory_budget: int
    intent: str
    memory_trace: list[dict[str, Any]]

