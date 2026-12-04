"""Round 8 (rough round after Phase A + the large-model test): where each model's poems live."""
import json

from judge import round8 as R


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_free_poems_from_checkpoint_or_llm_folder(tmp_path):
    write(tmp_path / "checkpoints/a0-10k/t5_samples_batched.jsonl", [{"seed": 1001, "poem": "甲"}])
    write(tmp_path / "llm/out/q7b-poems/free.jsonl", [{"seed": 1001, "poem": "乙", "raw": "乙\n"}])
    assert R.free_poems("a0-10k", root=tmp_path) == ["甲"]
    assert R.free_poems("q7b-poems", root=tmp_path) == ["乙"]


def test_acrostic_rows_from_both_places_with_ids(tmp_path):
    row = {"style": "idiom", "head": "春夏秋冬", "seed": 2000, "poem": "春…"}
    write(tmp_path / "judge/acrostic/poems_a0-10k.jsonl", [{"model": "a0-10k", **row}])
    write(tmp_path / "llm/out/q7b-poems/acrostic_s2000.jsonl", [{"model": "q7b-poems", **row, "copied_from_page": 0}])
    rows = R.acrostic_rows(["a0-10k", "q7b-poems"], root=tmp_path)
    assert [r["model"] for r in rows] == ["a0-10k", "q7b-poems"]
    assert all(r["round"] == "A" and r["head"] == "春夏秋冬" for r in rows)
    assert len({r["id"] for r in rows}) == 2


def test_models_in_round():
    assert set(R.ACROSTIC_MODELS) <= set(R.FREE_MODELS)
    assert "p0-prose" not in R.FREE_MODELS                  # a prose-only model writes no poems
