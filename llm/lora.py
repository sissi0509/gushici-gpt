"""LoRA fine-tune of a large pretrained model (e.g. Qwen2.5-7B base) on our poems, optionally after a prose stage.

Same design as Phase A (scarce poems), only the model is bigger:
  Q-poems:        LoRA on the same 10k poems as a0-10k (train.poem_subset, seed 0)
  Q-prose→poems:  the same LoRA first reads a prose slice (--prose-chars, whole paragraphs, fixed seed), then the
                  same 10k poems with the same settings
Text format = the generation page's format: each poem as one line (line，line。...) followed by a blank line.
LoRA = Low-Rank Adaptation: the base weights stay frozen; small rank-r matrices next to the attention and MLP
projections are trained. fp16 base + fp32 adapters (V100: no bf16). Poem stage: early stop on the loss over
1,000 val poems (patience in evals); the best adapter is saved.

Usage (cluster, from the repo root):
    .venv/bin/python -m llm.lora --model /scratch/$USER/models/Qwen2.5-7B --name q7b-poems
    .venv/bin/python -m llm.lora --model /scratch/$USER/models/Qwen2.5-7B --name q7b-prose-poems --prose-chars 5000000
    -> llm/out/<name>/{adapter/, log.csv, train.log}; then llm.generate --adapter llm/out/<name>/adapter
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

from tokenizer import poem_to_text


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--poems", type=int, default=10000, help="poem subset size (same subset as train.py --poems)")
    ap.add_argument("--prose-chars", type=int, default=0, help="prose stage first: this many characters (0 = none)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--block", type=int, default=256, help="tokens per training sequence")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--poem-epochs", type=int, default=3, help="most passes over the poems (early stop usually ends sooner)")
    ap.add_argument("--eval-every", type=int, default=50, help="steps between val evals in the poem stage")
    ap.add_argument("--patience", type=int, default=5, help="evals without val improvement before stopping")
    ap.add_argument("--val-poems", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test: stop each stage after this many steps")
    ap.add_argument("--seed", type=int, default=1337)
    return ap.parse_args(argv)


def paragraphs(pieces):
    """prose_pieces cuts long paragraphs; only a paragraph's last piece ends with '\\n'. -> whole paragraphs."""
    out, buf = [], ""
    for p in pieces:
        buf += p
        if p.endswith("\n"):
            out.append(buf)
            buf = ""
    return out


def prose_slice(paras, n_chars, seed=0):
    """Random whole paragraphs (fixed seed) until n_chars is reached; keeps the books' mix on average."""
    if sum(map(len, paras)) < n_chars:
        raise ValueError(f"only {sum(map(len, paras)):,} prose characters, asked for {n_chars:,}")
    order = list(range(len(paras)))
    random.Random(seed).shuffle(order)
    chosen, total = [], 0
    for i in order:
        if total >= n_chars:
            break
        chosen.append(paras[i])
        total += len(paras[i])
    return "".join(chosen)


def poem_corpus(poems):
    return "".join(poem_to_text(p) + "\n" for p in poems)


def pack(text, encode, block):
    ids = encode(text)
    return [ids[i:i + block] for i in range(0, len(ids) - block + 1, block)]


class Run:
    def __init__(self, args):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.args, self.torch = args, torch
        self.out = Path("llm/out") / args.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.out / "train.log", "a", encoding="utf-8")
        torch.manual_seed(args.seed)
        self.tok = AutoTokenizer.from_pretrained(args.model)
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="cuda")
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, cfg)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()                 # fp32 adapters, fp16 frozen base
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.model.parameters())
        self.log(f"run {args.name}: {vars(args)}")
        self.log(f"GPU: {torch.cuda.get_device_name()}   trainable {n_train:,} of {n_all:,} ({n_train / n_all:.2%})")
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=args.lr,
                                     weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda")
        self.csv = csv.writer(open(self.out / "log.csv", "a", newline=""))
        self.step, self.t0 = 0, time.time()

    def log(self, msg):
        print(msg, flush=True)
        self.logf.write(msg + "\n")
        self.logf.flush()

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def loss(self, x):
        with self.torch.autocast("cuda", dtype=self.torch.float16):
            return self.model(input_ids=x, labels=x).loss

    def train_step(self, batch):
        x = self.torch.tensor(batch, device="cuda")
        self.model.train()
        loss = self.loss(x)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        self.torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.step += 1
        return loss.item()

    def val_loss(self, blocks):
        self.model.eval()
        total = 0.0
        with self.torch.no_grad():
            for i in range(0, len(blocks), self.args.batch):
                total += self.loss(self.torch.tensor(blocks[i:i + self.args.batch], device="cuda")).item() * \
                    len(blocks[i:i + self.args.batch])
        return total / len(blocks)

    def stage(self, name, blocks, epochs, val=None):
        """Shuffled passes over blocks. With val: eval every eval_every steps, keep the best adapter, early stop."""
        a = self.args
        rng = random.Random(a.seed)
        steps_per_epoch = len(blocks) // a.batch
        self.log(f"stage {name}: {len(blocks):,} blocks of {a.block} tokens, {steps_per_epoch:,} steps per pass")
        best, waited, done = math.inf, 0, 0
        if val is not None:
            best = self.val_loss(val)
            self.log(f"  start: val {best:.4f}")
            self.save()
        for _ in range(epochs):
            order = list(range(len(blocks)))
            rng.shuffle(order)
            for i in range(steps_per_epoch):
                loss = self.train_step([blocks[j] for j in order[i * a.batch:(i + 1) * a.batch]])
                done += 1
                if done % 25 == 0:
                    self.csv.writerow([name, self.step, f"{loss:.4f}", ""])
                    self.log(f"  {name} step {self.step}  train {loss:.4f}  ({time.time() - self.t0:.0f}s)")
                if val is not None and done % a.eval_every == 0:
                    v = self.val_loss(val)
                    self.csv.writerow([name, self.step, f"{loss:.4f}", f"{v:.4f}"])
                    self.log(f"  {name} step {self.step}  val {v:.4f}")
                    if v < best:
                        best, waited = v, 0
                        self.save()
                    else:
                        waited += 1
                        if waited >= a.patience:
                            self.log(f"  early stop: val hasn't improved for {a.patience} evals (best {best:.4f})")
                            return best
                if a.max_steps and done >= a.max_steps:
                    self.log(f"  smoke: stopped after {done} steps")
                    return best
        if val is None:
            self.save()
        return best

    def save(self):
        self.model.save_pretrained(self.out / "adapter")


def main():
    args = parse_args()
    from split import load_split
    from train import poem_subset, poems_md5
    train, val, _ = load_split()
    poems = poem_subset(train, args.poems, seed=0)
    run = Run(args)
    run.log(f"poem subset: {len(poems):,} train poems, md5 {poems_md5(poems)}")
    if args.prose_chars:
        from preprocess.v3 import prose_pieces
        text = prose_slice(paragraphs(prose_pieces()), args.prose_chars, seed=0)
        run.log(f"prose slice: {len(text):,} characters")
        run.stage("prose", pack(text, run.encode, args.block), epochs=1)
    val_poems = random.Random(0).sample(val, args.val_poems)
    best = run.stage("poems", pack(poem_corpus(poems), run.encode, args.block), epochs=args.poem_epochs,
                     val=pack(poem_corpus(val_poems), run.encode, args.block))
    run.log(f"done: {run.step} steps in {time.time() - run.t0:.0f}s, best poem val {best:.4f} (per token)")


if __name__ == "__main__":
    main()
