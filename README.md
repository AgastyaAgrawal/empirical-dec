# empirical-dec

Daily drills and projects for building empirical ML research skills. Each folder is self-contained, with a running log.

## Drills

| Drill | Question |
|---|---|
| [drill01](drills/drill01/) | Anthropic/hh-rlhf: parsing, refusal rates by subset, and a timed drill on whether raters prefer longer responses |
| [drill02](drills/drill02/) | In-context linear regression: how does a transformer's error above optimal shrink as it gets wider? ([log](drills/drill02/log.md)) |
| [drill03](drills/drill03/) | LLM as a judge on hh-rlhf response pairs, with caching, concurrency and retries ([log](drills/drill03/log.md)) |

## Projects

| Project | Question | Status |
|---|---|---|
| [llc-width](projects/llc-width/) | How does the local learning coefficient of a transformer change as its width doubles? | In progress |

## Setup

```
uv sync
cd drills/<drill> && uv run python <script>.py
```
