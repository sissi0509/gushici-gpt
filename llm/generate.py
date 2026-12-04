"""Poems from a large pretrained model (e.g. Qwen2.5-7B base), with the same seeds and heads as our own models.

Free poems: seeds 1001-1005 x 100 (score_samples.SEEDS). 藏头诗 (acrostic poems): the 50 heads of
judge/acrostic/heads.json, seed bases 2000 / 3000 / 4000 (head i gets base + i). Pages: llm/prompt.py.
Page D (collection title, 8 numbered examples) by default. Free poems may use only Chinese tokens, ，。 and line
breaks (our model's alphabet). Sampling: temperature 1.0, no top-k / top-p, like our models. Runs on the cluster GPU.

Usage (from the repo root):
    .venv/bin/python -m llm.generate --model /scratch/$USER/models/Qwen2.5-7B --name qwen7b-before --smoke
    .venv/bin/python -m llm.generate --model /scratch/$USER/models/Qwen2.5-7B --name qwen7b-before
    -> llm/out/<name>/{free.jsonl, acrostic_s<base>.jsonl, summary.md}
"""
import argparse
import json
import random
import time
from pathlib import Path

from llm import prompt as P

SEEDS = (1001, 1002, 1003, 1004, 1005)       # = score_samples.SEEDS
SEED_BASES = (2000, 3000, 4000)              # = judge acrostic rounds A, B, C
TEMPERATURE = 1.0


def free_poems(pool, seeds, n, complete, seed_hook=lambda s: None, variant=P.VARIANTS["A"]):
    """complete(list of pages) -> list of continuations. Pages depend only on the seed."""
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        pages = [P.free_page(pool, rng, variant) for _ in range(n)]
        seed_hook(seed)
        for page, raw in zip(pages, complete(pages)):
            poem = P.cut_poem(raw)
            rows.append({"seed": seed, "poem": poem, "copied_from_page": P.copied_from_page(poem, page),
                         "raw": raw[:200]})
    return rows


def acrostic_poems(pool, heads, seed_base, next_char_for, name, seed_hook=lambda s: None, variant=P.VARIANTS["A"]):
    """next_char_for(page) -> next_char(poem so far) -> one character. Head i: page and sampling seed = base + i."""
    rows = []
    for i, h in enumerate(heads):
        page = P.acrostic_page(pool, random.Random(seed_base + i), variant)
        seed_hook(seed_base + i)
        poem = P.acrostic(h["head"], next_char_for(page))
        rows.append({"model": name, **h, "seed": seed_base, "poem": poem,
                     "copied_from_page": P.copied_from_page(poem, page)})
    return rows


class LLM:
    """A causal LM from transformers, fp16 on the GPU (V100: no bf16)."""

    def __init__(self, path, adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map="cuda").eval()
        if adapter:                                 # a LoRA adapter from llm/lora.py, merged into the weights
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().half().eval()
            print(f"LoRA adapter merged: {adapter}", flush=True)
        allowed = P.single_char_ids(lambda i: self.tok.decode([i]), len(self.tok))
        self.mask = torch.full((self.model.config.vocab_size,), float("-inf"), device="cuda")
        self.mask[allowed] = 0.0
        print(f"single-character Chinese tokens: {len(allowed):,} of {len(self.tok):,}", flush=True)
        chinese = P.chinese_only_ids(lambda i: self.tok.decode([i]), len(self.tok)) + [self.tok.eos_token_id]
        self.free_mask = torch.full((self.model.config.vocab_size,), float("-inf"), device="cuda")
        self.free_mask[chinese] = 0.0
        print(f"Chinese-only tokens for free poems: {len(chinese):,}", flush=True)

    def seed(self, s):
        self.torch.manual_seed(s)

    def complete(self, pages, max_new_tokens=120, batch=50):
        """Free poems: only Chinese tokens, ，。 and line breaks can be sampled (free_mask)."""
        from transformers import LogitsProcessor, LogitsProcessorList
        mask = self.free_mask

        class OnlyChinese(LogitsProcessor):
            def __call__(self, input_ids, scores):
                return scores + mask[:scores.shape[-1]].to(scores.dtype)

        out = []
        with self.torch.no_grad():
            for i in range(0, len(pages), batch):
                enc = self.tok(pages[i:i + batch], return_tensors="pt", padding=True).to("cuda")
                gen = self.model.generate(**enc, do_sample=True, temperature=TEMPERATURE, top_k=0, top_p=1.0,
                                          max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                                          logits_processor=LogitsProcessorList([OnlyChinese()]))
                out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def next_char_for(self, page):
        def next_char(so_far):
            ids = self.tok(page + so_far, return_tensors="pt")["input_ids"].to("cuda")
            with self.torch.no_grad():
                logits = self.model(ids).logits[0, -1].float() / TEMPERATURE
            probs = self.torch.softmax(logits + self.mask[:logits.shape[0]], dim=-1)
            return self.tok.decode([int(self.torch.multinomial(probs, 1))])
        return next_char


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local model folder (e.g. /scratch/$USER/models/Qwen2.5-7B)")
    ap.add_argument("--name", required=True, help="output folder name: llm/out/<name>/")
    ap.add_argument("--smoke", action="store_true", help="10 free poems (seed 1001) + 10 藏头诗 (first 10 heads, base 2000)")
    ap.add_argument("--variants", nargs="+", default=["D"], choices=sorted(P.VARIANTS),
                    help="page variants (llm/prompt.py); several -> one subfolder each, the model loaded once")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (llm/out/<run>/adapter): the 'after' poems")
    ap.add_argument("-n", type=int, default=None, help="free poems per seed (default 10 with --smoke, else 100)")
    args = ap.parse_args()

    from split import load_split
    train, _, _ = load_split()                       # data/split: the same split as our models (v1/v6)
    pool = P.example_pool(train)
    heads = json.loads(Path("judge/acrostic/heads.json").read_text(encoding="utf-8"))
    seeds, n, bases = (SEEDS[:1], 10, SEED_BASES[:1]) if args.smoke else (SEEDS, 100, SEED_BASES)
    n = args.n or n
    if args.smoke:
        heads = heads[:10]
    print("example pool:", {f: len(v) for f, v in pool.items()}, flush=True)
    t = time.time()
    llm = LLM(args.model, args.adapter)
    print(f"model loaded in {time.time() - t:.0f}s", flush=True)
    for v in args.variants:
        out = Path("llm/out") / args.name / (f"page{v}" if len(args.variants) > 1 else "")
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== page variant {v}: {P.VARIANTS[v]}", flush=True)
        run(llm, pool, heads, seeds, n, bases, out, args.name, P.VARIANTS[v])


def run(llm, pool, heads, seeds, n, bases, out, name, variant):
    from score_samples import HEADER, row, summarize

    t = time.time()
    free = free_poems(pool, seeds, n, llm.complete, seed_hook=llm.seed, variant=variant)
    write(out / "free.jsonl", free)
    print(f"free poems: {len(free)} in {time.time() - t:.0f}s", flush=True)

    lines = []
    for base in bases:
        t = time.time()
        acro = acrostic_poems(pool, heads, base, llm.next_char_for, name, seed_hook=llm.seed, variant=variant)
        write(out / f"acrostic_s{base}.jsonl", acro)
        lines.append(f"藏头诗 base {base}: {len(acro)} poems, copied from own page: "
                     f"{sum(r['copied_from_page'] for r in acro)} lines")
        print(f"{lines[-1]}  ({time.time() - t:.0f}s)", flush=True)

    summary = [HEADER, row(name, [summarize([r["poem"] for r in free if r["seed"] == s]) for s in seeds]), "",
               f"free poems copied from own page: {sum(r['copied_from_page'] for r in free)} lines", *lines]
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
