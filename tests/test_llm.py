"""Prompt logic for the large-model test (llm/prompt.py): pages, cutting, single-character tokens, forced heads.
No model and no transformers needed: a tiny fake tokenizer stands in for the real one."""
import random

import pytest

from checker import split_lines
from llm import prompt as P


def poem(lines, curated=False, title="题", author="某"):
    return {"title": title, "author": author, "dynasty": "tang", "lines": lines, "curated": curated}


WU = "一二三四五"
QI = "一二三四五六七"
POEMS = (
    [poem([WU] * 4) for _ in range(3)]               # 五绝
    + [poem([WU] * 8) for _ in range(3)]             # 五律
    + [poem([QI] * 4) for _ in range(4)]             # 七绝 (4: an acrostic page needs 4)
    + [poem([QI] * 8) for _ in range(3)]             # 七律
    + [poem([QI] * 4, curated=True)]                 # famous: never an example
    + [poem([WU] * 6), poem(["一二三", "四五六", "七八九", "十一二"])]   # other shapes
)


def test_form():
    assert [P.form(poem(l)) for l in ([WU] * 4, [WU] * 8, [QI] * 4, [QI] * 8)] == ["五绝", "五律", "七绝", "七律"]
    assert P.form(poem([WU] * 6)) is None
    assert P.form(poem([WU, WU, QI, QI])) is None


def test_pool_groups_by_form_and_skips_famous_and_odd_shapes():
    pool = P.example_pool(POEMS)
    assert sorted(pool) == sorted(P.FORMS)
    assert [len(pool[f]) for f in P.FORMS] == [3, 3, 4, 3]
    assert not any(p["curated"] for ps in pool.values() for p in ps)


def page_poems(page):
    assert page.startswith(P.HEADER)
    return [b for b in page[len(P.HEADER):].split("\n\n") if b]


def test_free_page_one_poem_per_form_no_titles():
    page = P.free_page(P.example_pool(POEMS), random.Random(0))
    blocks = page_poems(page)
    assert len(blocks) == 4
    forms = sorted(P.form({"lines": split_lines(b)}) for b in blocks)
    assert forms == sorted(P.FORMS)
    assert "题" not in page and "某" not in page            # no titles, no authors
    assert page.endswith("\n\n")                            # the model starts a new poem


def test_free_page_repeatable_and_seed_dependent():
    pool = {f: [poem([c * len(QI if f[0] == "七" else WU)] * (4 if f[1] == "绝" else 8)) for c in "甲乙丙丁戊己"]
            for f in P.FORMS}
    a, b = P.free_page(pool, random.Random(1)), P.free_page(pool, random.Random(1))
    assert a == b
    assert len({P.free_page(pool, random.Random(s)) for s in range(10)}) > 1


def test_acrostic_page_four_qijue():
    blocks = page_poems(P.acrostic_page(P.example_pool(POEMS), random.Random(0)))
    assert len(blocks) == 4
    assert all(P.form({"lines": split_lines(b)}) == "七绝" for b in blocks)


@pytest.mark.parametrize("raw, want", [
    ("床前明月光，疑是地上霜。\n\n下一首", "床前明月光，疑是地上霜。"),
    ("\n床前明月光，疑是地上霜。\n", "床前明月光，疑是地上霜。"),            # leading newline dropped
    ("一，二。三，四。五，六。七，八。九，十。", "一，二。三，四。五，六。七，八。"),   # at most 8 lines
    ("", ""),
])
def test_cut_poem(raw, want):
    assert P.cut_poem(raw) == want


def test_single_char_ids():
    vocab = {0: "月", 1: "明月", 2: "，", 3: "a", 4: "光", 5: " 光", 6: "\n"}
    assert P.single_char_ids(vocab.get, len(vocab)) == [0, 4]


def test_acrostic_forces_heads_length_and_punctuation():
    seen = []

    def next_char(so_far):
        seen.append(so_far)
        return "风"

    text = P.acrostic("春夏秋冬", next_char, line_len=7)
    assert text == "春风风风风风风，夏风风风风风风。秋风风风风风风，冬风风风风风风。"
    assert len(seen) == 4 * 6                               # the model fills only the 6 free characters per line
    assert seen[0] == "春" and seen[6] == "春风风风风风风，夏"


def test_copied_from_page():
    page = P.HEADER + "床前明月光，疑是地上霜。举头望明月，低头思故乡。\n\n"
    assert P.copied_from_page("床前明月光，白日依山尽。", page) == 1
    assert P.copied_from_page("白日依山尽，黄河入海流。", page) == 0


# --- llm/generate.py: the loops around the model (fake model functions here) ---
from llm import generate as G


def test_free_poems_rows_and_repeatable_pages():
    pool = P.example_pool(POEMS)
    pages_seen = []

    def complete(pages):
        pages_seen.extend(pages)
        return ["\n春风吹柳绿，夏雨润花红。秋月照山白，冬雪满江空。\n\n多余"] * len(pages)

    rows = G.free_poems(pool, seeds=(1001, 1002), n=3, complete=complete)
    assert [r["seed"] for r in rows] == [1001] * 3 + [1002] * 3
    assert rows[0]["poem"] == "春风吹柳绿，夏雨润花红。秋月照山白，冬雪满江空。"
    again = []
    G.free_poems(pool, seeds=(1001, 1002), n=3, complete=lambda ps: again.extend(ps) or [""] * len(ps))
    assert again == pages_seen                              # same seeds -> the same pages (before = after LoRA)


def test_acrostic_poems_rows_seeds_and_heads():
    pool = P.example_pool(POEMS)
    heads = [{"style": "idiom", "head": "春夏秋冬"}, {"style": "wish", "head": "东南西北"}]
    rows = G.acrostic_poems(pool, heads, seed_base=2000, next_char_for=lambda page: (lambda so_far: "风"),
                            name="qwen7b-before")
    assert [r["head"] for r in rows] == ["春夏秋冬", "东南西北"]
    assert all(r["seed"] == 2000 and r["model"] == "qwen7b-before" for r in rows)
    assert all(len(split_lines(r["poem"])) == 4 for r in rows)
    assert [r["poem"][0] for r in rows] == ["春", "东"]


# --- page variants (12-03 smoke test: the first page drifted into commentary 3 of 10 times) ---
def big_pool():
    return {f: [poem([c * (7 if f[0] == "七" else 5)] * (4 if f[1] == "绝" else 8)) for c in "甲乙丙丁戊己庚辛"]
            for f in P.FORMS}


def blocks_of(page, header):
    assert page.startswith(header)
    return [b for b in page[len(header):].split("\n\n") if b]


def test_variant_names():
    assert sorted(P.VARIANTS) == ["A", "B", "C", "D"]
    assert P.VARIANTS["A"].header == P.HEADER                # A = the original page


def test_variant_b_eight_examples_two_per_form():
    v = P.VARIANTS["B"]
    blocks = blocks_of(P.free_page(big_pool(), random.Random(0), v), v.header)
    assert len(blocks) == 8
    forms = [P.form({"lines": split_lines(b)}) for b in blocks]
    assert all(forms.count(f) == 2 for f in P.FORMS)


def test_variant_c_collection_title_no_colon_no_first_person():
    v = P.VARIANTS["C"]
    assert "：" not in v.header and "我" not in v.header and v.header.endswith("\n\n")
    assert len(blocks_of(P.free_page(big_pool(), random.Random(0), v), v.header)) == 4


def test_variant_d_numbered_ends_with_next_number():
    v = P.VARIANTS["D"]
    page = P.free_page(big_pool(), random.Random(0), v)
    blocks = blocks_of(page, v.header)
    assert [b.split("\n")[0] for b in blocks[:8]] == ["其一", "其二", "其三", "其四", "其五", "其六", "其七", "其八"]
    assert page.endswith("\n\n其九\n")                      # the model writes poem nine
    assert len(blocks_of(P.acrostic_page(big_pool(), random.Random(0), v), v.header)) == 9   # 8 + the open label


def test_acrostic_page_uses_variant_count():
    v = P.VARIANTS["B"]
    blocks = blocks_of(P.acrostic_page(big_pool(), random.Random(0), v), v.header)
    assert len(blocks) == 8 and all(P.form({"lines": split_lines(b)}) == "七绝" for b in blocks)


def test_copied_from_page_ignores_labels():
    page = P.VARIANTS["D"].header + "其一\n床前明月光，疑是地上霜。\n\n其二\n"
    assert P.copied_from_page("床前明月光，白日依山尽。", page) == 1


def test_generate_loops_pass_the_variant():
    v = P.VARIANTS["D"]
    pages = []
    G.free_poems(big_pool(), seeds=(1001,), n=2, complete=lambda ps: pages.extend(ps) or [""] * len(ps), variant=v)
    G.acrostic_poems(big_pool(), [{"style": "idiom", "head": "春夏秋冬"}], 2000,
                     next_char_for=lambda page: pages.append(page) or (lambda so_far: "风"), name="x", variant=v)
    assert len(pages) == 3 and all(p.startswith(v.header) and p.endswith("其九\n") for p in pages)


def test_chinese_only_ids():
    vocab = {0: "月", 1: "明月", 2: "，", 3: "。\n\n", 4: "\n", 5: "typings", 6: "月a", 7: "、", 8: ",", 9: " 光", 10: ""}
    assert P.chinese_only_ids(vocab.get, len(vocab)) == [0, 1, 2, 3, 4]
