# Day 01: Anthropic/hh-rlhf

Script: `day01.py` (run from this folder). Figure: `figures/refusal.png`.

## Log

Dropped 312/160,800 rows where the chosen/rejected prefixes differ. One respone continued past its turn and invented further human turns on its own. 200 on the rejected side, and 112 on the chosen side. Impact on rates <= 0.19 pp, below the CI width. 
