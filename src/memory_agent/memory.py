from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


def rough_token_count(text: str) -> int:
    return max(1, math.ceil(len(text.split()) * 1.3))


def normalize_text(text: str) -> str:
    return text.strip()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


@dataclass
class ConversationBufferMemory:
    max_messages: int = 12
    messages: list[dict[str, str]] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": normalize_text(content)})
        self.messages = self.messages[-self.max_messages :]

    def get_recent(self) -> list[dict[str, str]]:
        return list(self.messages)

    def trim_to_budget(self, budget: int) -> list[dict[str, str]]:
        kept: list[dict[str, str]] = []
        running = 0
        for message in reversed(self.messages):
            cost = rough_token_count(message["content"])
            if running + cost > budget:
                continue
            kept.append(message)
            running += cost
        kept.reverse()
        self.messages = kept
        return kept


@dataclass
class JsonProfileMemory:
    path: Path
    facts: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.load()

    def load(self) -> None:
        if self.path.exists():
            self.facts = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        ensure_parent(self.path)
        self.path.write_text(
            json.dumps(self.facts, indent=2, ensure_ascii=True), encoding="utf-8"
        )

    def update_fact(self, key: str, value: str) -> None:
        self.facts[key] = value
        self.save()

    def get_all(self) -> dict[str, str]:
        return dict(self.facts)


@dataclass
class JsonEpisodeMemory:
    path: Path
    episodes: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.load()

    def load(self) -> None:
        if self.path.exists():
            self.episodes = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        ensure_parent(self.path)
        self.path.write_text(
            json.dumps(self.episodes, indent=2, ensure_ascii=True), encoding="utf-8"
        )

    def add(self, summary: str, outcome: str, tags: list[str]) -> None:
        self.episodes.append(
            {"summary": normalize_text(summary), "outcome": outcome, "tags": tags}
        )
        self.episodes = self.episodes[-30:]
        self.save()

    def search(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        query_tokens = set(TOKEN_RE.findall(query.lower()))
        ranked = []
        for episode in self.episodes:
            text = " ".join(
                [episode.get("summary", ""), episode.get("outcome", "")]
                + episode.get("tags", [])
            ).lower()
            score = len(query_tokens.intersection(TOKEN_RE.findall(text)))
            ranked.append((score, episode))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in ranked[:limit] if item[0] > 0]


@dataclass
class SemanticMemory:
    path: Path
    documents: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.load()

    def load(self) -> None:
        if self.path.exists():
            self.documents = json.loads(self.path.read_text(encoding="utf-8"))

    def add_document(self, text: str, metadata: dict[str, str]) -> None:
        self.documents.append({"text": normalize_text(text), **metadata})
        ensure_parent(self.path)
        self.path.write_text(
            json.dumps(self.documents, indent=2, ensure_ascii=True), encoding="utf-8"
        )

    def search(self, query: str, limit: int = 3) -> list[str]:
        query_counter = Counter(TOKEN_RE.findall(query.lower()))
        ranked: list[tuple[float, str]] = []
        for document in self.documents:
            text = document["text"]
            doc_counter = Counter(TOKEN_RE.findall(text.lower()))
            overlap = sum((query_counter & doc_counter).values())
            norm = math.sqrt(sum(v * v for v in doc_counter.values())) or 1.0
            score = overlap / norm
            ranked.append((score, text))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [text for score, text in ranked[:limit] if score > 0]

