"""Data preparation for the large-model LoRA runs (llm/lora.py). No model or peft needed."""
import pytest

from llm import lora as L


def test_paragraphs_regroups_pieces():
    pieces = ["甲乙丙", "丁戊。\n", "己庚。\n", "辛壬", "癸。\n"]
    assert L.paragraphs(pieces) == ["甲乙丙丁戊。\n", "己庚。\n", "辛壬癸。\n"]


def test_prose_slice_budget_whole_paragraphs_repeatable():
    paras = [f"{chr(0x4e00 + i) * (5 + i % 7)}。\n" for i in range(200)]
    a = L.prose_slice(paras, n_chars=100, seed=0)
    assert a == L.prose_slice(paras, n_chars=100, seed=0)
    assert a != L.prose_slice(paras, n_chars=100, seed=1)
    chosen = a.split("\n")[:-1]
    assert all(c + "\n" in paras for c in chosen)            # paragraphs are never cut
    assert 100 <= len(a) < 100 + max(map(len, paras))       # stops right after the budget


def test_prose_slice_too_big():
    with pytest.raises(ValueError):
        L.prose_slice(["一二。\n"], n_chars=100, seed=0)


def test_poem_corpus_matches_the_prompt_format():
    poems = [{"lines": ["一二三四五", "六七八九十"]}, {"lines": ["甲乙丙丁戊", "己庚辛壬癸"]}]
    assert L.poem_corpus(poems) == "一二三四五，六七八九十。\n\n甲乙丙丁戊，己庚辛壬癸。\n\n"


def test_pack_into_full_blocks():
    encode = lambda s: [ord(c) for c in s]
    blocks = L.pack("abcdefghij", encode, block=4)
    assert blocks == [[97, 98, 99, 100], [101, 102, 103, 104]]   # the tail shorter than a block is dropped


def test_parse_args_defaults():
    a = L.parse_args(["--model", "m", "--name", "q"])
    assert (a.poems, a.prose_chars, a.rank, a.block, a.batch, a.lr, a.patience) == (10000, 0, 16, 256, 8, 2e-4, 5)
    assert L.parse_args(["--model", "m", "--name", "q", "--prose-chars", "5000000"]).prose_chars == 5_000_000
