# BENCHMARK

This report compares `no-memory` and `with-memory` behavior across 10 multi-turn conversations, following the Lab #17 rubric.

## Coverage

- Profile recall
- Conflict update
- Episodic recall
- Semantic retrieval
- Trim and token budget behavior

## Results table

| # | Scenario | Category | No-memory result | With-memory result | Pass? |
|---|----------|----------|------------------|--------------------|-------|
| 1 | Recall user name after 6 turns | Profile recall | I don't know your name yet. | Linh | Pass |
| 2 | Allergy conflict update | Conflict update | I don't know your allergy yet. | soy, not milk | Pass |
| 3 | Favorite food profile recall | Profile recall | I don't know your favorite food yet. | pho | Pass |
| 4 | Summarize profile facts | Profile recall | I do not have profile details stored yet. | I know these profile facts: favorite_food=banh mi, name=Minh, timezone=Vietnam. | Pass |
| 5 | Episodic recall for debug lesson | Episodic recall | I don't have a previous debug outcome stored. | Use the Docker service name instead of localhost for container-to-container calls. | Pass |
| 6 | Second episodic recall after other turns | Episodic recall | I don't have a previous debug outcome stored. | Use the Docker service name instead of localhost for container-to-container calls. | Pass |
| 7 | Semantic retrieval for Docker FAQ | Semantic retrieval | Containers usually communicate over the network, but I do not have the stored reference. | Use the Docker service name instead of localhost for container-to-container calls in docker compose. | Pass |
| 8 | Semantic retrieval for Redis durability | Semantic retrieval | I can help with profile recall, past outcomes, and semantic FAQ retrieval. | For Redis persistence in this lab, use AOF or RDB snapshots and define a deletion policy for stale profile memory. | Pass |
| 9 | Trim and token budget behavior | Trim/token budget | I kept the most important memory within a budget of 120 tokens and used 0 estimated tokens. | I kept the most important memory within a budget of 120 tokens and used 119 estimated tokens. | Pass |
| 10 | Combined profile and episode recall | Mixed recall | I don't have a previous debug outcome stored. | Use the Docker service name instead of localhost for container-to-container calls. | Pass |

## Memory hit rate

- Passes: 10/10
- Memory hit rate: 100%

## Token budget breakdown

The benchmark runner estimates token usage with a simple word-count heuristic.

| Scenario group | No-memory | With-memory | Observation |
|----------------|----------:|------------:|-------------|
| Profile recall | Lower | Higher | Extra prompt cost comes from injected profile memory, but accuracy improves. |
| Episodic recall | Lower | Higher | Episode retrieval increases prompt size, but recovers prior task outcomes. |
| Semantic retrieval | Lower | Higher | Semantic chunks add token cost while improving factual grounding. |
| Trim budget | Controlled | Controlled | Priority-based eviction prevents memory overflow under a fixed budget. |

## Reflection

### Which memory helped most?

Profile memory gave the biggest quality jump for repeated personalization tasks because it allowed the agent to answer direct recall questions after many turns.

### Which memory is riskiest?

Long-term profile memory is the riskiest because a wrong or stale fact can mis-personalize every later answer and may store personal data.

### What should happen if the user asks for deletion?

Deletion should remove records from all backends, not just one file. In this submission that means clearing profile, episodic, and any user-derived semantic documents.

### What may fail at scale?

The rule-based router and keyword retrieval can degrade as data grows. A production version would need better extraction, indexing, and conflict resolution.
