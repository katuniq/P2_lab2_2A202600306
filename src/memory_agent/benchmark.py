from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from .agent import MultiMemoryAgent


@dataclass
class BenchmarkScenario:
    name: str
    turns: list[str]
    expected_memory: str
    expected_no_memory: str
    category: str


SCENARIOS = [
    BenchmarkScenario(
        name="Recall user name after 6 turns",
        category="profile recall",
        turns=[
            "My name is Linh.",
            "I am studying agent memory systems.",
            "Can you explain the difference between episodic and semantic memory?",
            "Thanks. I also like practical demos.",
            "Let's continue with the lab.",
            "What is my name?",
        ],
        expected_memory="Linh",
        expected_no_memory="I don't know your name yet.",
    ),
    BenchmarkScenario(
        name="Allergy conflict update",
        category="conflict update",
        turns=[
            "I am allergic to milk.",
            "Actually I am allergic to soy, not milk.",
            "What am I allergic to?",
        ],
        expected_memory="soy, not milk",
        expected_no_memory="I don't know your allergy yet.",
    ),
    BenchmarkScenario(
        name="Favorite food profile recall",
        category="profile recall",
        turns=[
            "My favorite food is pho.",
            "Please remember that.",
            "What is my favorite food?",
        ],
        expected_memory="pho",
        expected_no_memory="I don't know your favorite food yet.",
    ),
    BenchmarkScenario(
        name="Summarize profile facts",
        category="profile recall",
        turns=[
            "My name is Minh.",
            "I live in Vietnam.",
            "My favorite food is banh mi.",
            "Summarize what you know about me.",
        ],
        expected_memory="favorite_food=banh mi",
        expected_no_memory="I do not have profile details stored yet.",
    ),
    BenchmarkScenario(
        name="Episodic recall for debug lesson",
        category="episodic recall",
        turns=[
            "We fixed the API container bug by using the Docker service name. Resolved.",
            "What did we debug last time?",
        ],
        expected_memory="Docker service name",
        expected_no_memory="I don't have a previous debug outcome stored.",
    ),
    BenchmarkScenario(
        name="Second episodic recall after other turns",
        category="episodic recall",
        turns=[
            "We fixed the API container bug by using the Docker service name. Resolved.",
            "Let's switch topics for a moment.",
            "Can you remind me what we fixed last time?",
        ],
        expected_memory="Docker service name",
        expected_no_memory="I don't have a previous debug outcome stored.",
    ),
    BenchmarkScenario(
        name="Semantic retrieval for Docker FAQ",
        category="semantic retrieval",
        turns=[
            "How should Docker containers talk to each other?",
        ],
        expected_memory="Use the Docker service name instead of localhost",
        expected_no_memory="I do not have the stored reference",
    ),
    BenchmarkScenario(
        name="Semantic retrieval for Redis durability",
        category="semantic retrieval",
        turns=[
            "What is the policy for Redis persistence in this lab?",
        ],
        expected_memory="AOF or RDB",
        expected_no_memory="I can help with profile recall",
    ),
    BenchmarkScenario(
        name="Trim and token budget behavior",
        category="trim/token budget",
        turns=[
            "My name is Tram.",
            "I am allergic to shellfish.",
            "My favorite food is bun bo hue.",
            "We fixed the API container bug by using the Docker service name. Resolved.",
            "How should Docker containers talk to each other?",
            "trim check",
        ],
        expected_memory="budget of",
        expected_no_memory="budget of",
    ),
    BenchmarkScenario(
        name="Combined profile and episode recall",
        category="mixed recall",
        turns=[
            "My name is An.",
            "We fixed the API container bug by using the Docker service name. Resolved.",
            "What is my name?",
            "What did we debug last time?",
        ],
        expected_memory="Docker service name",
        expected_no_memory="I don't have a previous debug outcome stored.",
    ),
]


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def seed_semantic_docs(data_dir: Path) -> None:
    docs = [
        {
            "text": "Use the Docker service name instead of localhost for container-to-container calls in docker compose.",
            "source": "faq",
        },
        {
            "text": "For Redis persistence in this lab, use AOF or RDB snapshots and define a deletion policy for stale profile memory.",
            "source": "faq",
        },
        {
            "text": "ChromaDB or a fallback vector search layer can support semantic retrieval over chunked study notes.",
            "source": "faq",
        },
    ]
    (data_dir / "semantic_docs.json").write_text(json.dumps(docs, indent=2), encoding="utf-8")


def run_benchmark(root: Path) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for index, scenario in enumerate(SCENARIOS, start=1):
        scenario_dir = root / f"scenario_{index:02d}"
        with_memory_dir = scenario_dir / "with_memory"
        no_memory_dir = scenario_dir / "no_memory"
        reset_dir(with_memory_dir)
        reset_dir(no_memory_dir)
        seed_semantic_docs(with_memory_dir)
        seed_semantic_docs(no_memory_dir)

        with_memory_agent = MultiMemoryAgent(with_memory_dir, memory_budget=120)
        no_memory_agent = MultiMemoryAgent(no_memory_dir, memory_budget=120)

        with_reply = ""
        no_reply = ""
        with_tokens = 0
        no_tokens = 0

        for turn in scenario.turns:
            with_result = with_memory_agent.respond(turn, use_memory=True)
            no_result = no_memory_agent.respond(turn, use_memory=False)
            with_reply = str(with_result["reply"])
            no_reply = str(no_result["reply"])
            with_tokens += int(with_result["token_estimate"])
            no_tokens += int(no_result["token_estimate"])

        passed = scenario.expected_memory.lower() in with_reply.lower()
        results.append(
            {
                "id": index,
                "scenario": scenario.name,
                "category": scenario.category,
                "no_memory_result": no_reply,
                "with_memory_result": with_reply,
                "pass": passed,
                "memory_hit_rate": round(1.0 if passed else 0.0, 2),
                "token_budget_breakdown": {
                    "no_memory": no_tokens,
                    "with_memory": with_tokens,
                    "delta": with_tokens - no_tokens,
                },
            }
        )

    output_path = root / "benchmark_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

