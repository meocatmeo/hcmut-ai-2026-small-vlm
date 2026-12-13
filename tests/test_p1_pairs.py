import json
import random
from pathlib import Path

import pytest

from src.datagen.generate_p1_pairs import (
    EXTRA, EXTRA_HELD_OUT, HELD_OUT, TOPICS, all_keys, build_field_pair, build_party_pair, build_total_pair, parse_fields, total_is_valid,
)
from src.datagen.mix_p1_pairs import mix
from src.datagen.vi_faker import ViFaker


def _shown(spec):
    return {f.part1_key: f.value for f in spec.flat_fields}


@pytest.mark.parametrize("mode", ["swap", "drop"])
def test_field_pairs_differ_only_in_changed_keys(mode):
    rng, fk = random.Random(1), ViFaker(seed=1, split="train")
    names = [*TOPICS, *EXTRA]
    for i in range(600):
        p = build_field_pair(names[i % len(names)], mode, fk, rng)
        a, b = p["gts"]
        assert list(a) == list(b) == list(p["schema"])
        assert {k for k in a if a[k] != b[k]} == set(p["changed"])
        for spec, gt in zip(p["specs"], p["gts"]):  # labels come from what is printed
            assert all(_shown(spec).get(k) == v for k, v in gt.items())
        if mode == "swap":
            k1, k2 = p["changed"]
            assert (a[k1], a[k2]) == (b[k2], b[k1]) and a[k1] != a[k2]
        else:
            assert b[p["changed"][0]] is None and a[p["changed"][0]] is not None


def test_total_pairs_flip_validity_and_change_one_number():
    rng, fk = random.Random(2), ViFaker(seed=2, split="train")
    for _ in range(300):
        p = build_total_pair("train", fk, rng)
        a, b = p["gts"]
        assert (a["is_total_valid"], b["is_total_valid"]) == (True, False)
        cells = lambda g: [v for r in g["items"] for v in r.values()] + [g["total_amount"]]
        assert sum(x != y for x, y in zip(cells(a), cells(b))) == 1
    assert total_is_valid([["x", "2", "5.000", "10.000"]], "10.000 VNĐ")
    assert not total_is_valid([["x", "2", "5.000", "11.000"]], "11.000")


def test_no_key_that_only_validation_uses():
    val_only = {"net_salary", "base_salary", "allowance", "deduction", "khau_tru_bhxh", "luong_co_ban", "thuc_linh", "policy_number",
                "quote_number", "ma_ho_so_phu", "customs_declaration_id", "secondary_phone", "phong_giao_dich", "han_thanh_toan"}
    assert not val_only & all_keys()
    assert set(HELD_OUT) < set(TOPICS)


def test_mix_keeps_real_and_part2_rows():
    base = [{"source": "public_x", "task": "part1_a"}] * 3 + [{"source": "synthetic", "task": "part1_a"}] * 4 + [{"source": "synthetic", "task": "part2_b"}] * 5
    out = mix(base, [{"source": "synthetic_p1_pairs", "task": "part1_a"}] * 3)
    assert len(out) == 12 and sum(r["source"] == "public_x" for r in out) == 3 and sum(r["task"] == "part2_b" for r in out) == 5


def test_party_pairs_swap_sides():
    rng, fk = random.Random(3), ViFaker(seed=3, split="train")
    for _ in range(200):
        p = build_party_pair("train", fk, rng)
        a, b = p["gts"]
        ka, kb = p["changed"]
        diff = [k for k in a[ka] if a[ka][k] != b[ka][k]]
        assert diff and all(a[ka][k] == b[kb][k] and a[kb][k] == b[ka][k] for k in diff)
        for spec, gt in zip(p["specs"], p["gts"]):
            for sec in spec.nested_sections:
                shown = {f.part1_key: f.value for f in sec.fields}
                assert all(shown[k] == v for k, v in gt[sec.part1_key].items())


def test_held_out_topics_share_no_key_with_training_topics():
    bank = {**TOPICS, **EXTRA}
    held = set(HELD_OUT) | set(EXTRA_HELD_OUT)
    assert held < set(bank)
    keys = lambda names: {k for t in names for kind in ("money", "code", "date", "name") for _, e in parse_fields(bank[t][kind]) for k in e.split("|")}
    assert not keys(held) & keys(set(bank) - held)


def test_web_format_matches_portal_messages():
    from src.config.prompts import UNIFIED_WEB_SYSTEM_PROMPT, WEB_JSON_SUFFIX, build_diversified_web_messages

    schema = '{"a": "string | null", "items": [{"b": "string"}]}'  # exact golden style, child keys included
    p1 = {"task": "part1_schema_guided", "schema_json": schema}
    for s in range(50):
        m1 = build_diversified_web_messages(p1, rng=random.Random(s), web_format_prob=1.0)
        m2 = build_diversified_web_messages({"task": "part2_schema_induction"}, rng=random.Random(s), web_format_prob=1.0)
        assert m1[0]["content"] == m2[0]["content"] == UNIFIED_WEB_SYSTEM_PROMPT + WEB_JSON_SUFFIX
        assert [c["type"] for c in m2[1]["content"]] == ["image"]
        assert m1[1]["content"][1]["text"] in {"Schema:\n" + schema, "Schema: " + schema, schema}
