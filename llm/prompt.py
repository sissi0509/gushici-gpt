"""Prompts for a large pretrained model (base, not chat): a page that looks like a poetry book.

Page = one header line, then 4 real example poems (no titles, one poem per line, a blank line after each),
then the model writes the next poem. Examples are little-known train poems (curated anthology poems excluded,
so the page doesn't cue "recite the classics"), a different random 4 per prompt (fixed seeds).
Free poems: one example per form, shuffled, so the model picks the form itself. 藏头诗 (acrostic poems):
four 七绝 examples, then the same forcing rule as our own model (Sampler.acrostic): the head characters and
the punctuation are written for the model; it fills the other characters, one Chinese character at a time.
"""
import re
from collections import namedtuple

from judge.copies import verse_lines
from tokenizer import poem_to_text

HEADER = "以下是我新写的近体诗：\n\n"          # "below are recent-style poems I newly wrote"
FORMS = ("五绝", "五律", "七绝", "七律")
MAX_LINES = 8
NUMBERS = ["其一", "其二", "其三", "其四", "其五", "其六", "其七", "其八", "其九", "其十"]

# Page variants (12-03): the first page (A) drifted into commentary in 3 of 10 free poems.
Variant = namedtuple("Variant", "header n numbered")
VARIANTS = {
    "A": Variant(HEADER, 4, False),                 # the original page
    "B": Variant(HEADER, 8, False),                 # more examples (2 per form)
    "C": Variant("《近体诗选》\n\n", 4, False),       # a collection title: no colon, no "I wrote"
    "D": Variant("《近体诗选》\n\n", 8, True),        # title + 8 examples + numbered like a collection (其一, 其二, ...)
}
HAN = re.compile(r"[一-鿿]")


def form(poem):
    """-> "五绝" / "五律" / "七绝" / "七律", or None for any other shape."""
    lines = poem["lines"]
    if len(lines) not in (4, 8) or len({len(l) for l in lines}) != 1 or len(lines[0]) not in (5, 7):
        return None
    return ("五" if len(lines[0]) == 5 else "七") + ("绝" if len(lines) == 4 else "律")


def example_pool(poems):
    """-> {form: [poems]}: the poems that may be examples (one of the 4 forms, not curated/famous)."""
    pool = {f: [] for f in FORMS}
    for p in poems:
        f = form(p)
        if f and not p.get("curated"):
            pool[f].append(p)
    return pool


def page(examples, variant=VARIANTS["A"]):
    if not variant.numbered:
        return variant.header + "".join(poem_to_text(p) + "\n" for p in examples)
    body = "".join(f"{NUMBERS[i]}\n{poem_to_text(p)}\n" for i, p in enumerate(examples))
    return variant.header + body + NUMBERS[len(examples)] + "\n"     # the open label for the model's poem


def free_page(pool, rng, variant=VARIANTS["A"]):
    """The same number of random examples per form, in random order."""
    examples = [p for f in FORMS for p in rng.sample(pool[f], variant.n // len(FORMS))]
    rng.shuffle(examples)
    return page(examples, variant)


def acrostic_page(pool, rng, variant=VARIANTS["A"]):
    return page(rng.sample(pool["七绝"], variant.n), variant)


def cut_poem(text):
    """The model's continuation -> its first poem: up to the first line break, at most MAX_LINES lines."""
    text = text.lstrip("\n").split("\n", 1)[0].strip()
    ends = [m.end() for m in re.finditer(r"[，。！？；]", text)]
    return text[:ends[MAX_LINES - 1]] if len(ends) > MAX_LINES else text


def single_char_ids(decode, vocab_size):
    """Token ids that decode to exactly one Chinese character (allowed while filling an acrostic line)."""
    out = []
    for i in range(vocab_size):
        s = decode(i)
        if s and len(s) == 1 and HAN.match(s):
            out.append(i)
    return out


def chinese_only_ids(decode, vocab_size):
    """Token ids made only of Chinese characters, ，。 and line breaks (allowed in free poems: the same
    alphabet as our own model, so no stray tokens from other languages)."""
    out = []
    for i in range(vocab_size):
        s = decode(i)
        if s and all(HAN.match(c) or c in "，。\n" for c in s):
            out.append(i)
    return out


def acrostic(head, next_char, line_len=7):
    """藏头诗: line i starts with head[i]; next_char(poem so far) -> one Chinese character.
    Same rule as Sampler.acrostic: heads and ，/。 are forced, the model fills line_len - 1 characters per line."""
    text = ""
    for i, h in enumerate(head):
        text += h
        for _ in range(line_len - 1):
            text += next_char(text)
        last = i == len(head) - 1
        text += "，" if i % 2 == 0 and not last else "。"
    return text


def copied_from_page(poem_text, page_text):
    """How many lines of the poem appear word for word among the page's example lines."""
    seen = set(verse_lines(page_text))
    return sum(line in seen for line in verse_lines(poem_text))
