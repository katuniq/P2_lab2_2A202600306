# Multi-Memory Agent for Lab #17

This submission implements a LangGraph-style multi-memory agent with four separate memory backends:

- Short-term memory: `ConversationBufferMemory`
- Long-term profile memory: JSON key-value store
- Episodic memory: JSON episode log
- Semantic memory: document store with keyword/vector-style fallback retrieval

## Project structure

- `src/memory_agent/state.py`: `MemoryState` definition
- `src/memory_agent/memory.py`: memory backends and token estimation
- `src/memory_agent/router.py`: memory router and profile extraction
- `src/memory_agent/agent.py`: retrieval, prompt injection, save/update logic, eviction
- `src/memory_agent/benchmark.py`: 10 benchmark scenarios
- `main.py`: demo run
- `run_benchmark.py`: benchmark runner
- `BENCHMARK.md`: benchmark summary for grading

## LangGraph-style architecture

The solution uses the same separation that the rubric expects:

1. `MemoryState` stores messages, profile memory, episodes, semantic hits, memory budget, and trace metadata.
2. `retrieve_memory(state)` behavior is implemented by `MultiMemoryAgent.retrieve_memory`.
3. `MemoryRouter` chooses a route based on query intent: profile, episodic, semantic, or mixed.
4. `build_prompt` injects explicit sections for profile, episodic, semantic, and recent conversation.
5. `_apply_priority_eviction` trims memory to a token budget using priority-based eviction.

## Save/update and conflict handling

- Profile facts are extracted from user utterances and persisted in `profile.json`.
- New profile facts overwrite older facts with the same key, so the latest correction wins.
- Episodic memory is written when a task has a clear outcome such as `resolved`, `complete task`, or `fixed`.
- Semantic memory is seeded from a small FAQ-like corpus stored in `semantic_docs.json`.

Mandatory rubric example:

- Input: `I am allergic to milk.`
- Correction: `Actually I am allergic to soy, not milk.`
- Stored profile result: `allergy = soy, not milk`

## How to run

```bash
python main.py
python run_benchmark.py
```

## Do we need a real API-backed agent?

No for the rubric core. The guidance accepts a LangGraph skeleton and simplified backends as long as the memory architecture, routing, prompt injection, updates, and benchmark are correct.

This repo now also supports an optional real OpenAI generation path using `.env`:

```bash
python chat_openai.py
```

Expected `.env` keys:

- `OPENAI_API_KEY`
- `OPENAI_MODEL=gpt-5.4-mini` or another supported Responses API model
- Optional: `USE_OPENAI=true` if you want `python main.py` to use the real model path

Notes:

- `run_benchmark.py` stays deterministic and does not require network access.
- If the OpenAI package is missing or the API call fails, the code falls back to the local rule-based responder.

## Privacy and limitations

### Privacy risks

- Long-term profile memory is the most sensitive backend because it stores durable user facts such as name, allergy, and location.
- Episodic memory can also become sensitive because task outcomes may capture work history or personal events.
- A real deployment should include explicit consent, TTL policies, scoped retention, and deletion across every backend.

### Deletion requirements

If a user asks to delete memory, the system must clear:

- `profile.json`
- `episodes.json`
- semantic documents derived from user-uploaded knowledge, if any

### Current limitations

- This project uses a lightweight LangGraph-style skeleton instead of the full `langgraph` runtime.
- Semantic retrieval uses a keyword/vector-style fallback rather than a production embedding model.
- Token counting is estimated from word count and should be replaced by model-specific tokenization in production.
- Conflict handling is rule-based and would be more robust with structured LLM extraction plus validation.
