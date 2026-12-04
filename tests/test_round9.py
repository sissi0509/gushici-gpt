"""Round 9 (model-size comparison): which models, and that it reuses round 8's builder with its own folders/ids."""
from judge import round8 as R8
from judge import round9 as R9


def test_models_are_a0_and_a2_at_every_size_and_poem_count():
    expected = [f"{r}-{k}-{s}" for s in ("xs", "s", "l") for k in ("10k", "50k") for r in ("a0", "a2")]
    assert sorted(R9.FREE_MODELS) == sorted(expected)
    assert list(R9.ACROSTIC_MODELS) == list(R9.FREE_MODELS)


def test_own_folders_and_id_prefixes():
    assert R9.CFG["out"] != R8.CFG["out"] and R9.CFG["out_g"] != R8.CFG["out_g"]
    letters = {R9.CFG["free_prefix"], R9.CFG["id_prefix"], R9.CFG["group_prefix"]}
    assert len(letters) == 3
    assert letters.isdisjoint({R8.CFG["free_prefix"], R8.CFG["id_prefix"], R8.CFG["group_prefix"]})


def test_round8_still_has_its_old_settings():
    assert str(R8.CFG["out"]) == "judge/round8" and R8.CFG["free_prefix"] == "R"
    assert R8.CFG["id_prefix"] == "T" and R8.CFG["group_prefix"] == "U"
