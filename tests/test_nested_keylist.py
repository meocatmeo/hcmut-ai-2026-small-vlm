import json
import random

from src.config.prompts import build_diversified_web_messages, nested_key_list

SCHEMA = {"invoice_number": "string | null", "items": [{"item_name": "string", "amount": "string"}], "ben_a": {"full_name": "string | null"}}


def _texts(source, prob, n=200, schema=SCHEMA):
    rng = random.Random(0)
    row = {"task": "part1_schema_guided", "schema_json": json.dumps(schema), "source": source}
    return [build_diversified_web_messages(row, rng, nested_keylist_prob=prob)[1]["content"][1]["text"] for _ in range(n)]


def test_key_list_shapes():
    assert nested_key_list(SCHEMA) == ["invoice_number", "items", "ben_a"]
    assert nested_key_list(SCHEMA, dotted=True) == ["invoice_number", "items[].item_name", "items[].amount", "ben_a.full_name"]


def test_outer_only_for_synthetic_rows():
    texts = _texts("synthetic_v3", 0.5)
    outer = [t for t in texts if "item_name" not in t]
    assert 0.2 < len(outer) / len(texts) < 0.55
    assert all("invoice_number" in t and "items" in t and "ben_a" in t for t in outer)


def test_public_rows_never_lose_child_names():
    assert all("item_name" in t for t in _texts("public_viet_invoices", 1.0))


def test_default_and_flat_rows_are_unchanged():
    assert all("item_name" in t for t in _texts("synthetic", 0.0))
    flat = {"a_key": "string | null", "b_key": "string | null"}
    assert _texts("synthetic", 0.0, schema=flat) == _texts("synthetic", 1.0, schema=flat)
