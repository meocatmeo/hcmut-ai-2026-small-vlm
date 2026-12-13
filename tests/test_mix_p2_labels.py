from src.datagen.mix_p2_labels import mix


def test_mix_replaces_only_plain_synthetic_part2():
    base = [{"source": s, "task": t, "i": i} for i, (s, t) in enumerate(
        [("public_viet", "part1_x"), ("synthetic", "part1_x"), ("synthetic_negative", "part2_x"), ("public_viet", "part2_x")]
        + [("synthetic_v3", "part2_x")] * 5)]
    new = [{"source": "synthetic_p2_labels", "task": "part2_x", "i": 100 + k} for k in range(3)]
    out = mix(base, new)
    assert len(out) == len(base)
    assert {0, 1, 2, 3, 100, 101, 102} <= {r["i"] for r in out}
    assert mix(base, new) == out
