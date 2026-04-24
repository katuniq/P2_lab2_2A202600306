from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .memory import (
    ConversationBufferMemory,
    JsonEpisodeMemory,
    JsonProfileMemory,
    SemanticMemory,
    rough_token_count,
)
from .router import MemoryRouter, extract_profile_updates
from .state import MemoryState


PRIORITY_ORDER = ["short_term", "semantic", "episodic", "profile"]


@dataclass
class MultiMemoryAgent:
    data_dir: Path
    memory_budget: int = 180
    use_openai: bool = False
    openai_model: str | None = None

    def __post_init__(self) -> None:
        self.router = MemoryRouter()
        self.short_term = ConversationBufferMemory(max_messages=12)
        self.profile = JsonProfileMemory(self.data_dir / "profile.json")
        self.episodic = JsonEpisodeMemory(self.data_dir / "episodes.json")
        self.semantic = SemanticMemory(self.data_dir / "semantic_docs.json")
        self._openai_client = None
        if self.use_openai:
            self._openai_client = self._build_openai_client()

    def retrieve_memory(self, user_input: str) -> MemoryState:
        intent = self.router.route(user_input)
        recent_messages = self.short_term.get_recent()
        recent_cost = sum(rough_token_count(item["content"]) for item in recent_messages)
        profile = self.profile.get_all()
        episodes = self.episodic.search(user_input) if intent in {"episodic", "mixed"} else []
        semantic_hits = self.semantic.search(user_input) if intent in {"semantic", "mixed"} else []
        if intent == "profile":
            profile = self.profile.get_all()
        elif intent == "episodic":
            profile = {key: value for key, value in self.profile.get_all().items() if key == "name"}
        elif intent == "semantic":
            profile = {}

        state: MemoryState = {
            "messages": recent_messages,
            "user_profile": profile,
            "episodes": episodes,
            "semantic_hits": semantic_hits,
            "memory_budget": self.memory_budget,
            "intent": intent,
            "memory_trace": [],
        }
        state["memory_trace"].append(
            {
                "stage": "retrieve",
                "intent": intent,
                "recent_cost": recent_cost,
                "profile_keys": list(profile.keys()),
                "episode_hits": len(episodes),
                "semantic_hits": len(semantic_hits),
            }
        )
        return self._apply_priority_eviction(state)

    def _apply_priority_eviction(self, state: MemoryState) -> MemoryState:
        sections = {
            "short_term": sum(rough_token_count(item["content"]) for item in state["messages"]),
            "semantic": sum(rough_token_count(item) for item in state["semantic_hits"]),
            "episodic": sum(
                rough_token_count(item.get("summary", "")) + rough_token_count(item.get("outcome", ""))
                for item in state["episodes"]
            ),
            "profile": sum(rough_token_count(f"{key}: {value}") for key, value in state["user_profile"].items()),
        }
        total = sum(sections.values())
        while total > state["memory_budget"]:
            for section in PRIORITY_ORDER:
                if total <= state["memory_budget"]:
                    break
                changed = False
                while total > state["memory_budget"]:
                    if section == "short_term" and state["messages"]:
                        state["messages"] = state["messages"][1:]
                        changed = True
                    elif section == "semantic" and state["semantic_hits"]:
                        state["semantic_hits"] = state["semantic_hits"][:-1]
                        changed = True
                    elif section == "episodic" and state["episodes"]:
                        state["episodes"] = state["episodes"][:-1]
                        changed = True
                    elif section == "profile" and state["user_profile"]:
                        key_to_remove = next(iter(state["user_profile"]))
                        state["user_profile"].pop(key_to_remove)
                        changed = True
                    else:
                        break
                    sections = {
                        "short_term": sum(rough_token_count(item["content"]) for item in state["messages"]),
                        "semantic": sum(rough_token_count(item) for item in state["semantic_hits"]),
                        "episodic": sum(
                            rough_token_count(item.get("summary", "")) + rough_token_count(item.get("outcome", ""))
                            for item in state["episodes"]
                        ),
                        "profile": sum(
                            rough_token_count(f"{key}: {value}") for key, value in state["user_profile"].items()
                        ),
                    }
                    total = sum(sections.values())
                if changed:
                    break
        state["memory_trace"].append({"stage": "eviction", "sections": sections, "total": total})
        return state

    def build_prompt(self, state: MemoryState, user_input: str) -> str:
        profile_section = (
            "\n".join(f"- {key}: {value}" for key, value in state["user_profile"].items()) or "- none"
        )
        episode_section = (
            "\n".join(f"- {item['summary']} -> {item['outcome']}" for item in state["episodes"]) or "- none"
        )
        semantic_section = "\n".join(f"- {item}" for item in state["semantic_hits"]) or "- none"
        recent_section = (
            "\n".join(f"- {item['role']}: {item['content']}" for item in state["messages"]) or "- none"
        )
        return (
            "You are a study assistant with structured memory.\n"
            f"Intent: {state['intent']}\n"
            "Profile Memory:\n"
            f"{profile_section}\n"
            "Episodic Memory:\n"
            f"{episode_section}\n"
            "Semantic Memory:\n"
            f"{semantic_section}\n"
            "Recent Conversation:\n"
            f"{recent_section}\n"
            f"Current User Input: {user_input}"
        )

    def respond(self, user_input: str, use_memory: bool = True) -> dict[str, object]:
        self.short_term.add("user", user_input)
        state = self.retrieve_memory(user_input) if use_memory else {
            "messages": self.short_term.get_recent()[-4:],
            "user_profile": {},
            "episodes": [],
            "semantic_hits": [],
            "memory_budget": self.memory_budget,
            "intent": "none",
            "memory_trace": [{"stage": "retrieve", "intent": "none"}],
        }
        prompt = self.build_prompt(state, user_input)
        reply = self._generate_response(user_input, state, prompt, use_memory=use_memory)
        self.short_term.add("assistant", reply)
        self._save_memories(user_input, reply)
        return {
            "reply": reply,
            "prompt": prompt,
            "state": state,
            "token_estimate": rough_token_count(prompt) + rough_token_count(reply),
        }

    def _generate_response(
        self, user_input: str, state: MemoryState, prompt: str, use_memory: bool
    ) -> str:
        if self._openai_client is not None:
            try:
                return self._generate_openai_response(prompt)
            except Exception:
                # Fall back to deterministic logic so the lab still runs offline.
                pass

        lowered = user_input.lower()
        profile = state["user_profile"]
        if "what is my name" in lowered:
            return profile.get("name", "I don't know your name yet.")
        if "what am i allergic to" in lowered:
            return profile.get("allergy", "I don't know your allergy yet.")
        if "what is my favorite food" in lowered:
            return profile.get("favorite_food", "I don't know your favorite food yet.")
        if "what did we fix last time" in lowered or "what did we debug last time" in lowered:
            if state["episodes"]:
                return state["episodes"][0]["outcome"]
            return "I don't have a previous debug outcome stored."
        if "can you remind me what we fixed last time" in lowered:
            if state["episodes"]:
                return state["episodes"][0]["outcome"]
            return "I don't have a previous debug outcome stored."
        if "how should docker containers talk to each other" in lowered:
            if use_memory and state["semantic_hits"]:
                return state["semantic_hits"][0]
            return "Containers usually communicate over the network, but I do not have the stored reference."
        if "what is the policy for redis persistence" in lowered:
            if use_memory and state["semantic_hits"]:
                return state["semantic_hits"][0]
            return "I can help with profile recall, past outcomes, and semantic FAQ retrieval."
        if "summarize what you know about me" in lowered:
            if not profile:
                return "I do not have profile details stored yet."
            summary = ", ".join(f"{key}={value}" for key, value in sorted(profile.items()))
            return f"I know these profile facts: {summary}."
        if "complete task" in lowered or "done with" in lowered or "resolved" in lowered:
            if "docker service name" in lowered:
                return "Use the Docker service name instead of localhost for container-to-container calls."
            return "Noted. I recorded the outcome for future recall."
        if "trim check" in lowered:
            return (
                f"I kept the most important memory within a budget of {state['memory_budget']} tokens "
                f"and used {state['memory_trace'][-1].get('total', 0)} estimated tokens."
            )
        return "I can help with profile recall, past outcomes, and semantic FAQ retrieval."

    def _build_openai_client(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            from openai import OpenAI
        except ImportError:
            return None
        return OpenAI(api_key=api_key)

    def _generate_openai_response(self, prompt: str) -> str:
        if self._openai_client is None:
            raise RuntimeError("OpenAI client is not configured.")
        model = self.openai_model or os.getenv("OPENAI_MODEL") or "gpt-5.4-mini"
        response = self._openai_client.responses.create(
            model=model,
            input=prompt,
        )
        text = getattr(response, "output_text", "")
        if text:
            return text.strip()
        raise RuntimeError("OpenAI response did not include output_text.")

    def _save_memories(self, user_input: str, reply: str) -> None:
        updates = extract_profile_updates(user_input)
        for key, value in updates.items():
            self.profile.update_fact(key, value)

        lowered = user_input.lower()
        if any(token in lowered for token in ["resolved", "complete task", "done with", "fixed"]):
            self.episodic.add(
                summary=user_input,
                outcome=reply,
                tags=["task", "outcome"],
            )
        if "docker service name" in lowered:
            self.episodic.add(
                summary="Debugged Docker hostname resolution issue",
                outcome="Use the Docker service name instead of localhost for container-to-container calls.",
                tags=["docker", "networking", "debug"],
            )
