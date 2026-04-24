from __future__ import annotations

import json
import os
from pathlib import Path

from src.memory_agent.agent import MultiMemoryAgent
from src.memory_agent.benchmark import reset_dir, run_benchmark, seed_semantic_docs


def load_env_file(project_root: Path) -> None:
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def ensure_seed_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / "semantic_docs.json").exists():
        seed_semantic_docs(data_dir)


def demo() -> None:
    project_root = Path(__file__).parent
    load_env_file(project_root)
    data_dir = project_root / "data" / "demo"
    reset_dir(data_dir)
    ensure_seed_data(data_dir)
    use_openai = os.getenv("USE_OPENAI", "0").lower() in {"1", "true", "yes"}
    agent = MultiMemoryAgent(
        data_dir,
        memory_budget=120,
        use_openai=use_openai,
        openai_model=os.getenv("OPENAI_MODEL"),
    )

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
    load_env_file(project_root)
    results_dir = project_root / "artifacts"
    results_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(results_dir)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    demo()
