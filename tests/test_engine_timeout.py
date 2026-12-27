"""LLM timeout normalisation (core/engine.py _normalize_llm_timeout).

User-facing input validation for predict(time=...): the upstream head
commit added user-set generation time, but the validator had no tests.
"""
import pytest

from audiosense.core.engine import _normalize_llm_timeout


def test_none_means_no_timeout():
    assert _normalize_llm_timeout(None) is None


def test_no_time_string_means_no_timeout():
    assert _normalize_llm_timeout("no time") is None
    assert _normalize_llm_timeout("  No Time ") is None


def test_numeric_and_numeric_string_pass_through_as_float():
    assert _normalize_llm_timeout(60) == 60.0
    assert _normalize_llm_timeout("30") == 30.0
    assert _normalize_llm_timeout(2.5) == 2.5


@pytest.mark.parametrize("bad", [0, -5, "abc", "0", float("inf"), float("nan")])
def test_non_positive_or_non_finite_rejected(bad):
    with pytest.raises(ValueError):
        _normalize_llm_timeout(bad)
