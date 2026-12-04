"""Judge round 8 (12-04, rough): Phase A (scarce poems: 10k / 50k) + the large-model test (Qwen2.5-7B).

Free poems: 50 per model from its 500-poem set + 50 random real poems (not curated), blind, files of 50,
one fresh judge per file, rubric judge/PROMPT.md. 藏头诗 (acrostic poems), judged by head: the 50 heads of
seed base 2000 (round A); each group shows the 9 models' poems for one head (shuffled), scored and ranked 1–9;
5 heads per judge. Rubric judge/PROMPT.md + judge/PROMPT_GROUPED.md (groups of 9 instead of 8).
Our models' poems: checkpoints/<run>/t5_samples_batched.jsonl, judge/acrostic/poems_<run>.jsonl;
large-model poems: llm/out/<name>/{free.jsonl, acrostic_s2000.jsonl}.

Usage (from the repo root):
    .venv/bin/python -m judge.round8 build    -> judge/round8/{testset.jsonl, blind_batchNN.txt},
                                                 judge/acrostic_r8g/{testset.jsonl, blind_batchNN.txt}
    .venv/bin/python -m judge.round8 taste    -> both tables (after the judges wrote scores/)
"""
import json
import statistics
import sys
from pathlib import Path

FREE_MODELS = ("a0-10k", "a1-10k", "a2pre-10k", "a2-10k", "a0-50k", "a1-50k", "a2pre-50k", "a2-50k",
               "qwen7b-before", "q7b-poems", "q7b-prose-poems")
ACROSTIC_MODELS = ("a0-10k", "a1-10k", "a2-10k", "a0-50k", "a1-50k", "a2-50k",
                   "qwen7b-before", "q7b-poems", "q7b-prose-poems")
N = 50
# where a round writes, its shuffle seed and id letters (round 9 reuses build/taste with its own CFG)
CFG = {"out": Path("judge/round8"), "out_g": Path("judge/acrostic_r8g"), "seed": 8,
       "free_prefix": "R", "id_prefix": "T", "group_prefix": "U"}


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def free_poems(run, root="."):
    root = Path(root)
    own = root / f"checkpoints/{run}/t5_samples_batched.jsonl"
    return [r["poem"] for r in read(own if own.exists() else root / f"llm/out/{run}/free.jsonl")]


def acrostic_rows(runs, root="."):
    root = Path(root)
    rows = []
    for run in runs:
        own = root / f"judge/acrostic/poems_{run}.jsonl"
        for r in read(own if own.exists() else root / f"llm/out/{run}/acrostic_s2000.jsonl"):
            rows.append({"id": f"A{len(rows) + 1:04d}", "model": run, "style": r["style"], "head": r["head"],
                         "seed": r["seed"], "poem": r["poem"], "round": "A"})
    return rows


def build(cfg=CFG, free_models=FREE_MODELS, acrostic_models=ACROSTIC_MODELS):
    from judge import acrostic_grouped as G
    from judge.make_testset import blind_text, build_testset
    from judge.round5 import split_batches
    from split import load_split
    from tokenizer import poem_to_text
    train, _, _ = load_split()
    groups = {"real": [poem_to_text(p).strip() for p in train if not p["curated"]]}
    groups.update({run: free_poems(run) for run in free_models})
    OUT, OUT_G = cfg["out"], cfg["out_g"]
    items = [{**it, "id": cfg["free_prefix"] + it["id"][1:].zfill(4)}
             for it in build_testset(groups, n=N, seed=cfg["seed"])]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores").mkdir(exist_ok=True)
    (OUT / "testset.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    for k, b in enumerate(split_batches(items), 1):
        (OUT / f"blind_batch{k:02d}.txt").write_text(blind_text(b), encoding="utf-8")
    print(f"free: {len(items)} poems, {len(groups)} groups -> {OUT}")
    testset, files = G.build(acrostic_rows(acrostic_models), seed=cfg["seed"], per_file=5,
                             id_prefix=cfg["id_prefix"], group_prefix=cfg["group_prefix"])
    OUT_G.mkdir(parents=True, exist_ok=True)
    (OUT_G / "scores").mkdir(exist_ok=True)
    (OUT_G / "testset.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in testset),
                                         encoding="utf-8")
    for k, fg in enumerate(files, 1):
        (OUT_G / f"blind_batch{k:02d}.txt").write_text(G.blind_text(fg), encoding="utf-8")
    print(f"藏头诗: {len(testset)} poems, {len({r['group'] for r in testset})} heads, {len(files)} files -> {OUT_G}")


def taste(cfg=CFG):
    from judge import acrostic_grouped as G
    from judge.analyze import overall
    from judge.round5 import taste_rows
    OUT, OUT_G = cfg["out"], cfg["out_g"]
    key = read(OUT / "testset.jsonl")
    scores = [s for f in sorted((OUT / "scores").glob("*.jsonl")) for s in read(f)]
    assert len(scores) == len(key), f"{len(scores)} scores for {len(key)} poems"
    print("Free poems\n\n| group | n | **taste** | sense | coherence | imagery | feeling | nonsense (sense ≤ 3) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in taste_rows(key, scores):
        print(f"| {r['source']} | {r['n']} | **{r['overall']:.2f} ± {r['se']:.2f}** | {r['sense']:.2f} | "
              f"{r['coherence']:.2f} | {r['imagery']:.2f} | {r['feeling']:.2f} | {r['nonsense']} |")
    key = read(OUT_G / "testset.jsonl")
    scores, reasons = G.read_scores(sorted((OUT_G / "scores").glob("*.jsonl")))
    assert len(scores) == len(key), f"{len(scores)} scores for {len(key)} poems"
    by_id = {s["id"]: s for s in scores}
    ranks = {i: s["rank"] for i, s in by_id.items()}
    print(f"\n藏头诗 by head ({len(reasons)} ranking reasons)\n\n| model | **average rank** (1 = best) | wins (of 50) | "
          "taste | nonsense |\n|---|---|---|---|---|")
    for t in G.rank_table(key, ranks):
        ids = [k["id"] for k in key if k["model"] == t["model"]]
        g = [overall(by_id[i]) for i in ids]
        print(f"| {t['model']} | **{t['rank']:.2f} ± {t['se']:.2f}** | {t['wins']:.1f} | "
              f"{statistics.mean(g):.2f} ± {statistics.stdev(g) / len(g) ** 0.5:.2f} | "
              f"{sum(by_id[i]['sense'] <= 3 for i in ids)} |")
    pos = G.position_ranks(key, ranks)
    print("\n| position in group | " + " | ".join(str(p) for p in pos) + " |\n|---|" + "---|" * len(pos))
    print("| average rank | " + " | ".join(f"{v:.2f}" for v in pos.values()) + " |")


if __name__ == "__main__":
    {"build": build, "taste": taste}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
