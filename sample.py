"""Write poems with a trained model: text in, text out.

GPT.generate only knows ids; Sampler adds the tokenizer, so it can work with characters and punctuation.

Usage (from the repo root):
    .venv/bin/python sample.py checkpoints/long20k/ckpt.pt                  # 5 normal poems
    .venv/bin/python sample.py checkpoints/long20k/ckpt.pt --head 春夏秋冬   # acrostic (藏头诗)
    .venv/bin/python sample.py checkpoints/long20k/ckpt.pt --head 明月清风 --line-len 5 --temperature 0.8
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from split import checkpoint_data, data_paths
from tokenizer import CharTokenizer


class Sampler:
    def __init__(self, model, tok, device="cpu", special=None):
        self.model = model.to(device).eval()      # dropout off
        self.device = device
        self.newline, self.comma, self.period = (tok.stoi[c] for c in "\n，。")
        self.start, self.never = self.newline, ()
        if special:                               # padded models: start from <BOS>, never write <BOS>/<PAD>
            tok = CharTokenizer(tok.chars + ["", ""])    # their ids decode to nothing
            self.start, self.never = special["bos"], (special["bos"], special["pad"])
        self.tok = tok

    @classmethod
    def from_checkpoint(cls, path, vocab=None, device="cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        vocab = vocab or data_paths(checkpoint_data(ckpt))[1]      # the vocab of the data it trained on
        model = GPT(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        return cls(model, CharTokenizer.load(vocab), device, ckpt.get("special"))

    @torch.no_grad()
    def poem(self, temperature=1.0, max_new_tokens=100):
        """One poem: start after "\\n" (or <BOS>), let the model write until it writes "\\n"."""
        return self.tok.decode(self.poem_ids(temperature, max_new_tokens)).strip()

    @torch.no_grad()
    def poem_ids(self, temperature=1.0, max_new_tokens=100):
        """The ids of one poem (without the start id). Uses next_id, so special tags are never written."""
        ids = [self.start]
        for _ in range(max_new_tokens):
            ids.append(self.next_id(ids, temperature))
            if ids[-1] == self.newline:
                break
        return ids[1:]

    @torch.no_grad()
    def poem_ids_batch(self, n, temperature=1.0, max_new_tokens=100):
        """n poems written side by side in one batch (much faster than n calls of poem_ids).
        Each row stops at its own "\\n"; finished rows keep running until all are done, then get cut.
        Same distribution as poem_ids, but different random draws: the same seed gives different poems."""
        x = torch.full((n, 1), self.start, dtype=torch.long, device=self.device)
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        banned = list(self.never)
        for _ in range(max_new_tokens):
            logits, _ = self.model(x[:, -self.model.cfg.block_size:])
            logits = logits[:, -1, :] / temperature
            if banned:
                logits[:, banned] = float("-inf")       # never write the special tags
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            x = torch.cat((x, nxt), dim=1)
            done |= nxt[:, 0] == self.newline
            if done.all():
                break
        rows = []
        for row in x[:, 1:].tolist():
            rows.append(row[: row.index(self.newline) + 1] if self.newline in row else row)
        return rows

    def poems_batch(self, n, temperature=1.0, max_new_tokens=100):
        return [self.tok.decode(ids).strip() for ids in self.poem_ids_batch(n, temperature, max_new_tokens)]

    @torch.no_grad()
    def next_id(self, ids, temperature=1.0, banned=()):
        """Sample one next character id after `ids`, never choosing an id in `banned`."""
        x = torch.tensor([ids[-self.model.cfg.block_size:]], device=self.device)
        logits, _ = self.model(x)
        logits = logits[0, -1] / temperature
        banned = tuple(banned) + self.never
        if banned:
            logits[list(banned)] = float("-inf")    # probability 0 after softmax
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).item()

    @torch.no_grad()
    def acrostic(self, head, line_len=7, temperature=1.0):
        """藏头诗: line i starts with head[i]. Constrained decoding: the head characters and the
        punctuation are forced; the model samples only the other line_len - 1 characters of each line."""
        head_ids = self.tok.encode(head)            # ValueError if a character is not in the vocabulary
        no_punct = (self.newline, self.comma, self.period)
        ids = [self.start]
        for i, h in enumerate(head_ids):
            ids.append(h)                           # forced: the head character
            for _ in range(line_len - 1):
                ids.append(self.next_id(ids, temperature, banned=no_punct))
            last_line = i == len(head_ids) - 1
            ids.append(self.comma if i % 2 == 0 and not last_line else self.period)   # forced: ，or 。
        return self.tok.decode(ids[1:])

    @torch.no_grad()
    def continue_ids(self, first_half, n_lines, temperature=1.0, max_new_tokens=80):
        """续写: start + a real poem's first half, then the model writes until it has finished n_lines more lines
        (n_lines more ，/。) or hits max_new_tokens. "\\n" (poem over) is banned: a 律诗's first half is a whole
        绝句, so models often ended right there. -> the new ids."""
        ids = [self.start] + self.tok.encode(first_half)    # ValueError if a character is not in the vocabulary
        k, ends = len(ids), 0
        for _ in range(max_new_tokens):
            ids.append(self.next_id(ids, temperature, banned=(self.newline,)))
            ends += ids[-1] in (self.comma, self.period)
            if ends == n_lines:
                break
        return ids[k:]

    def continue_poem(self, first_half, n_lines, temperature=1.0, max_new_tokens=80):
        return self.tok.decode(self.continue_ids(first_half, n_lines, temperature, max_new_tokens))

    def write_samples(self, path, n=10, temperature=1.0, max_new_tokens=100):
        samples = [self.poem(temperature, max_new_tokens) for _ in range(n)]
        Path(path).write_text("\n".join(samples) + "\n", encoding="utf-8")
        return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--head", help="acrostic: the first character of each line, e.g. 春夏秋冬")
    ap.add_argument("--line-len", type=int, default=7, help="characters per line for --head (5 or 7)")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    sampler = Sampler.from_checkpoint(args.checkpoint)
    for _ in range(args.n):
        print(sampler.acrostic(args.head, args.line_len, args.temperature) if args.head
              else sampler.poem(args.temperature))


if __name__ == "__main__":
    main()
