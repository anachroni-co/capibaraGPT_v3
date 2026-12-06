"""Tests for utils.namespaced_cache.NamespacedMemoryCache."""

from __future__ import annotations

import importlib
import time

import pytest

from utils.namespaced_cache import NamespacedMemoryCache


def test_set_get_and_namespaces_are_isolated():
    cache = NamespacedMemoryCache()
    cache.set("a", "k", 1)
    cache.set("b", "k", 2)
    assert cache.get("a", "k") == 1
    assert cache.get("b", "k") == 2
    assert cache.get("a", "missing") is None


def test_dict_and_list_keys():
    cache = NamespacedMemoryCache()
    cache.set("ns", {"x": [1, 2], "y": 3}, "value")
    # Same content, different dict order -> same entry
    assert cache.get("ns", {"y": 3, "x": [1, 2]}) == "value"
    assert ("ns", {"x": [1, 2], "y": 3}) in cache


def test_ttl_expiry_and_cleanup():
    cache = NamespacedMemoryCache()
    cache.set("ns", "short", 1, ttl=0.01)
    cache.set("ns", "long", 2)
    assert cache.get_ttl("ns", "short") is not None
    assert cache.get_ttl("ns", "long") is None
    time.sleep(0.02)
    assert ("ns", "short") not in cache
    assert cache.cleanup() == 1
    assert cache.get("ns", "long") == 2


def test_lru_eviction():
    cache = NamespacedMemoryCache(max_size=2)
    cache.set("ns", 1, "a")
    cache.set("ns", 2, "b")
    cache.get("ns", 1)  # 1 becomes most recently used
    cache.set("ns", 3, "c")
    assert cache.get("ns", 2) is None
    assert cache.get("ns", 1) == "a"
    assert cache.stats()["evictions"] == 1


def test_get_or_set_computes_once():
    cache = NamespacedMemoryCache()
    calls = []

    def compute():
        calls.append(1)
        return 42

    assert cache.get_or_set("ns", "k", compute) == 42
    assert cache.get_or_set("ns", "k", compute) == 42
    assert len(calls) == 1


def test_clear_namespace_clear_size_and_stats():
    cache = NamespacedMemoryCache()
    cache.set("a", 1, "x")
    cache.set("a", 2, "y")
    cache.set("b", 1, "z")
    assert cache.clear_namespace("a") == 2
    assert cache.size()[0] == 1
    assert cache.stats()["namespaces"] == {"b": 1}
    cache.clear()
    assert cache.size()[0] == 0


def test_pickle_roundtrip_and_json_metadata(tmp_path):
    cache = NamespacedMemoryCache()
    cache.set("ns", "k", {"v": 1})
    cache.save_to_disk(tmp_path / "cache.pkl")
    cache.save_to_disk(tmp_path / "cache.json")
    cache.clear()

    cache.load_from_pickle(tmp_path / "cache.pkl")
    assert cache.get("ns", "k") == {"v": 1}
    cache.load_from_json(tmp_path / "cache.json")  # metadata only, must not fail
    assert (tmp_path / "cache.json").read_text().startswith("{")


def test_invalid_arguments():
    with pytest.raises(ValueError):
        NamespacedMemoryCache(max_size=0)
    with pytest.raises(ValueError):
        NamespacedMemoryCache().save_to_disk("x.bin", format="xml")


def test_personality_cache_uses_namespaced_cache():
    module = importlib.import_module("modules.personality.cache_personality")
    assert isinstance(module.cache_personality, NamespacedMemoryCache)
