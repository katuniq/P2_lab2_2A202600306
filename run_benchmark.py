from __future__ import annotations

import json
from pathlib import Path

from src.memory_agent.benchmark import run_benchmark


if __name__ == "__main__":
    root = Path(__file__).parent / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(root)
    print(json.dumps(results, indent=2))

