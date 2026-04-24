from __future__ import annotations

import re
from dataclasses import dataclass


PREFERENCE_KEYS = {
    "name": ["my name is", "call me"],
    "allergy": ["allergic to", "allergy", "allergic"],
    "favorite_food": ["favorite food", "love eating", "i like to eat"],
    "timezone": ["my timezone is", "i live in"],
}


def infer_intent(query: str) -> str:
    lowered = query.lower()
    if any(
        phrase in lowered
        for phrase in [
            "remember",
            "prefer",
            "favorite",
            "allergic",
            "what is my name",
            "what am i allergic to",
            "summarize what you know about me",
        ]
    ):
        return "profile"
    if any(
        phrase in lowered
        for phrase in [
            "last time",
            "previously",
            "what did we do",
            "earlier",
            "what did we debug",
            "what did we fix",
            "remind me what we fixed",
        ]
    ):
        return "episodic"
    if any(phrase in lowered for phrase in ["faq", "how do i", "what is the policy", "docker", "redis", "chromadb"]):
        return "semantic"
    return "mixed"


def extract_profile_updates(query: str) -> dict[str, str]:
    lowered = query.lower()
    updates: dict[str, str] = {}

    def capture(pattern: str) -> str | None:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if not match:
            return None
        return match.group(1).strip(" .")

    name = capture(r"my name is\s+(.+)$") or capture(r"call me\s+(.+)$")
    if name:
        updates["name"] = name

    allergy = capture(r"allergic to\s+(.+)$")
    if allergy:
        updates["allergy"] = allergy

    favorite_food = capture(r"favorite food is\s+(.+)$")
    if favorite_food:
        updates["favorite_food"] = favorite_food

    timezone = capture(r"i live in\s+(.+)$")
    if timezone:
        updates["timezone"] = timezone

    return updates


@dataclass
class MemoryRouter:
    def route(self, query: str) -> str:
        return infer_intent(query)
