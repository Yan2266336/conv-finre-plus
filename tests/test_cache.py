import pytest

from conv_finre_plus.common.cache import ContentCache, content_hash


def test_content_hash_is_stable_and_order_insensitive():
    a = content_hash({"role": "critic", "step": 3})
    b = content_hash({"step": 3, "role": "critic"})
    assert a == b
    assert a.startswith("sha256:")


def test_content_hash_differs_on_different_payloads():
    assert content_hash({"x": 1}) != content_hash({"x": 2})


def test_cache_computes_once_then_replays(tmp_path):
    cache = ContentCache(tmp_path)
    calls = []

    def compute():
        calls.append(1)
        return "generated text"

    first = cache.get_or_compute({"role": "user", "step": 1}, compute)
    second = cache.get_or_compute({"role": "user", "step": 1}, compute)

    assert first == second == "generated text"
    assert len(calls) == 1
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_cache_distinguishes_keys(tmp_path):
    cache = ContentCache(tmp_path)
    a = cache.get_or_compute({"step": 1}, lambda: "one")
    b = cache.get_or_compute({"step": 2}, lambda: "two")
    assert (a, b) == ("one", "two")
    assert cache.stats()["misses"] == 2


def test_cache_survives_a_new_instance(tmp_path):
    ContentCache(tmp_path).get_or_compute({"step": 1}, lambda: "persisted")
    fresh = ContentCache(tmp_path)
    value = fresh.get_or_compute({"step": 1}, lambda: pytest.fail("should not recompute"))
    assert value == "persisted"
    assert fresh.stats() == {"hits": 1, "misses": 0}
