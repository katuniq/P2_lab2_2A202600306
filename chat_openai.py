from __future__ import annotations

from pathlib import Path

from main import ensure_seed_data, load_env_file
from src.memory_agent.agent import MultiMemoryAgent


def main() -> None:
    project_root = Path(__file__).parent
    load_env_file(project_root)
    data_dir = project_root / "data" / "openai_chat"
    ensure_seed_data(data_dir)
    agent = MultiMemoryAgent(
        data_dir,
        memory_budget=160,
        use_openai=True,
    )

    print("OpenAI-backed memory agent. Type 'exit' to stop.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        result = agent.respond(user_input, use_memory=True)
        print(f"Agent: {result['reply']}")


if __name__ == "__main__":
    main()
