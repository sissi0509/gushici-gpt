"""Judge round 9 (12-05, rough): the model-size comparison. Poems only (a0) vs mix -> poem fine-tune (a2),
at 10k and 50k poems, for three sizes trained the same way with fp16 mixed precision: xs (4 x 256, ~9M),
s (6 x 384, 19M), l (12 x 768, ~102M).

Same design as round 8 (judge/round8.py builds and scores it): free poems = 50 per model + 50 random real
poems, blind, files of 50, one fresh judge per file (judge/PROMPT.md). 藏头诗 (acrostic poems) by head:
the 50 heads of seed base 2000; each group shows the 12 models' poems for one head, scored and ranked 1-12,
5 heads per judge (judge/PROMPT.md + judge/PROMPT_GROUPED.md).

Usage (from the repo root):
    .venv/bin/python -m judge.round9 build    -> judge/round9/, judge/acrostic_r9g/
    .venv/bin/python -m judge.round9 taste    -> both tables (after the judges wrote scores/)
"""
import sys
from pathlib import Path

from judge import round8

FREE_MODELS = tuple(f"{r}-{k}-{s}" for s in ("xs", "s", "l") for k in ("10k", "50k") for r in ("a0", "a2"))
ACROSTIC_MODELS = FREE_MODELS
CFG = {"out": Path("judge/round9"), "out_g": Path("judge/acrostic_r9g"), "seed": 9,
       "free_prefix": "V", "id_prefix": "W", "group_prefix": "X"}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        round8.build(CFG, FREE_MODELS, ACROSTIC_MODELS)
    else:
        round8.taste(CFG)
