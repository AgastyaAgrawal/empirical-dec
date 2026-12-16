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
