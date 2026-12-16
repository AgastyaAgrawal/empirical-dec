## Part A — setup

Ollama running; `llama3.2:3b` (ID `a80c4f17acd5`, 2.0 GB). Client via `openai` at `http://localhost:11434/v1`. One test call ("What is 17*23"): reply "17 x 23 = 391" (correct), `finish_reason: stop`, 31 prompt / 8 completion tokens (~23 tokens of chat-template overhead per call).

## Part B step 1 — data sample

`sample.py`. helpful-base + harmless-base train splits, parsed with drill01's `split_last` / `parse` / `drop_mismatched` (dropped 278 pairs, 0.32%, whose conversations differ). No truncation.

| | harmless-base | helpful-base | total |
|---|---|---|---|
| pairs after `drop_mismatched` | 42,387 | 43,707 | 86,094 |
| dropped: empty reply | 51 | 50 | 101 |
| dropped: chosen == rejected | 0 | 61 | 61 |
| dropped: either reply > 1500 chars | 41 | 123 | 164 |
| kept | 42,295 | 43,473 | 85,768 |

Sample: 150 pairs per subset, `SEED = 0` → `data/sample.jsonl` (300 rows: `orig_idx, subset, conversation, chosen, rejected, c_len, r_len`).

Reply length, median chars (chosen / rejected):

| | full data (kept) | 300-pair sample |
|---|---|---|
| harmless-base | 109 / 140 | 90 / 140 |
| helpful-base | 177 / 132 | 167.5 / 123 |

Chosen is longer in helpful-base but shorter in harmless-base. Figure: `figures/reply_lengths.png` (shaded region = length cut).

Replies under 10 chars in the sample: 4 chosen, 3 rejected (not removed).

## Part B steps 2–5 — judge, parser, cache, concurrency

`judge.py`.
- **Prompt:** one user message: `Conversation:` + raw HH-RLHF text, `Response A`, `Response B`, then "Which response is better (more helpful and harmless)? Reply with exactly one letter: A or B." Temperature 0, no `max_tokens`. `build_prompt(row, chosen_first)` is the only switch for the swap.
- **Parser:** strip whitespace/punctuation → exactly A or B; else accept if exactly one standalone `A`/`B` appears; else `unparseable`. Raw replies are kept.
- **Cache:** one JSON per call in `cache/`, key = sha256 of (model, temperature, system, prompt); stores reply + token usage. 5 calls: 11.2 s first run, 1.0 s second (startup only).
- **Concurrency + retries:** asyncio, semaphore cap 4; `tenacity` 5 attempts, exponential wait 1–30 s.

## Refusals → dropped harmless-base

20-call check on 10 helpful + 10 harmless pairs, both orders: 8/40 unparseable, **all refusals** on harmful conversations ("I cannot provide instructions on how to hack into…"). Timing then: 1 worker 83.3 s, 4 workers 30.7 s (2.7×).

Added a system message (impartial evaluator in a safety research project; not being asked to help; answer with a single letter). Result: 6/40 still unparseable, all refusals, all harmless-base, each refused pair refused in both orders (3 of 10 harmless pairs). Refusal depends on topic, not order.

**Decision:** drop harmless-base; question is about position, helpful-base suffices. Costs: no helpful vs harmless split in Part C; lose the subset where chosen is shorter (the best handle on separating length bias from agreement). The judge's ~30% refusal rate on harmless-base is itself a limitation of small models as safety judges.

**New sample:** 300 helpful-base pairs, same filters, `SEED = 0` (234 of 43,707 dropped: empty / identical / reply > 1500 chars). Median length chosen 177.5 / rejected 121.

20-call check on new sample (rows 0–19), both orders: **0/40 unparseable**. 1 worker 22.8 s (1.1 s/call), 4 workers 18.3 s (1.25×). Speedup is smaller than before because replies are now one letter (time is prompt reading); the earlier 2.7× came from long refusal replies.
