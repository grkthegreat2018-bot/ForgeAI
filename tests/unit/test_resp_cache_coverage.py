"""Response-cache coverage: /v1/messages and /v1/infill now share the
exact-match response cache with chat/completions (non-LLM handoff survey
2027-01-01 — both endpoints previously bypassed it entirely)."""
import threading
from collections import OrderedDict

import pytest

from forge.engine.forge_server import ForgeServer


@pytest.fixture()
def srv():
    s = ForgeServer.__new__(ForgeServer)
    s._resp_cache = OrderedDict()
    s._cache_lock = threading.Lock()
    s._resp_cache_enabled = True
    return s


def test_non_choices_shape_serves_n1(srv):
    srv._cache_put("k1", {"id": "x", "content": [{"text": "hi"}]})
    hit = srv._cache_get("k1", 1)
    assert hit is not None and hit["id"] == "x"


def test_non_choices_shape_misses_over_n1(srv):
    srv._cache_put("k1", {"id": "x", "content": [{"text": "hi"}]})
    assert srv._cache_get("k1", 2) is None


def test_choices_shape_still_slices(srv):
    srv._cache_put("k2", {"choices": [{"text": "a"}, {"text": "b"}]})
    assert len(srv._cache_get("k2", 1)["choices"]) == 1
    assert len(srv._cache_get("k2", 2)["choices"]) == 2
    assert srv._cache_get("k2", 3) is None


def test_unknown_key_misses(srv):
    assert srv._cache_get("nope", 1) is None
