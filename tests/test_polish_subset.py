from src.datagen.polish_subset import pick


def test_pick_keeps_the_requested_mix_without_repeats():
    rows = [{"sample_id": f"{t}{s}{i}", "task": t, "source": s} for t in ("part1_x", "part2_x") for s in ("public_a", "synthetic_p1_pairs", "synthetic") for i in range(10)]
    out = pick(rows, 4, 3, 5, 2, seed=1)
    assert len(out) == 14 == len({r["sample_id"] for r in out})
    assert sum(r["task"] == "part1_x" and r["source"] == "synthetic_p1_pairs" for r in out) == 4
    assert sum(r["task"] == "part2_x" and r["source"] == "public_a" for r in out) == 5
