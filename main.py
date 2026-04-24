from __future__ import annotations

import json
from pathlib import Path

from src.memory_agent.agent import MultiMemoryAgent
from src.memory_agent.benchmark import reset_dir, run_benchmark, seed_semantic_docs


def ensure_seed_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / "semantic_docs.json").exists():
        seed_semantic_docs(data_dir)


def demo() -> None:
    project_root = Path(__file__).parent
    data_dir = project_root / "data" / "demo"
    reset_dir(data_dir)
    ensure_seed_data(data_dir)
    agent = MultiMemoryAgent(data_dir, memory_budget=120)

    turns = [
        "My name is Linh.",
        "I am allergic to milk.",
        "Actually I am allergic to soy, not milk.",
        "We fixed the API container bug by using the Docker service name. Resolved.",
        "What am I allergic to?",
        "What did we debug last time?",
        "How should Docker containers talk to each other?",
    ]

    transcript = []
    for turn in turns:
        result = agent.respond(turn, use_memory=True)
        transcript.append({"user": turn, "assistant": result["reply"], "state": result["state"]})

    print(json.dumps(transcript, indent=2))


def benchmark() -> None:
    project_root = Path(__file__).parent
    results_dir = project_root / "artifacts"
    results_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(results_dir)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    demo()
