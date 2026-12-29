"""Transcript evaluation: WER beside meaning preservation, severe errors
broken out (estate extension pass, ASR Meaning Preservation note).

The note's claim in miniature: a flipped negation is ONE word error to
WER and a total meaning failure to a meaning judge. These tests pin
that the suite now reports both, and that severe errors are counted
separately even when a judge is fooled by a fluent transcript.
"""
import pytest

from audiosense.evaluation import (
    detect_severe_errors,
    heuristic_meaning_judge,
    transcript_report,
    word_error_rate,
)


def test_wer_identical_is_zero():
    assert word_error_rate("the cat sat", "the cat sat") == 0.0


def test_wer_one_substitution_in_four():
    assert word_error_rate("the cat sat down", "the dog sat down") == 0.25


def test_wer_empty_reference():
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "surprise words") == 1.0


def test_severe_negation_change():
    assert detect_severe_errors("do not enter the room", "do enter the room") == [
        "negation_changed"
    ]


def test_severe_number_change():
    assert detect_severe_errors("meet in room 5", "meet in room 7") == [
        "number_changed"
    ]
    assert detect_severe_errors("take two tablets", "take three tablets") == [
        "number_changed"
    ]


def test_severe_name_change():
    assert detect_severe_errors("I saw Maria today", "I saw Anna today") == [
        "name_changed"
    ]


def test_no_severe_error_for_dropped_article():
    assert detect_severe_errors("the cat sat", "cat sat") == []


def test_heuristic_judge_separates_article_from_negation():
    # Both are small WER. Only the negation flip fails meaning.
    assert heuristic_meaning_judge("the cat sat", "cat sat") is True
    assert heuristic_meaning_judge("do not enter", "do enter") is False


def test_transcript_report_emits_both_metrics_and_subclass():
    cases = [
        ("the cat sat", "cat sat"),                # preserved, no severe
        ("do not enter the room", "do enter the room"),  # negation flip
        ("meet in room 5", "meet in room 7"),       # number change
    ]
    rep = transcript_report(cases)
    assert rep["n"] == 3
    assert 0.0 < rep["wer"] < 1.0
    assert rep["meaning_preserved_rate"] == pytest.approx(1 / 3)
    assert rep["severe_error_count"] == 2
    assert rep["severe_error_rate"] == pytest.approx(2 / 3)
    assert rep["severe_breakdown"]["negation_changed"] == 1
    assert rep["severe_breakdown"]["number_changed"] == 1
    assert rep["severe_breakdown"]["name_changed"] == 0


def test_severe_breakout_counts_cases_a_fooled_judge_passes():
    # A judge that always says "preserved" (the fluent-transcript trap
    # the note's adjudication warns about) must not hide severe errors.
    rep = transcript_report(
        [("do not enter", "do enter")], judge=lambda r, h: True
    )
    assert rep["meaning_preserved_rate"] == 1.0
    assert rep["severe_error_count"] == 1


def test_transcript_report_empty_raises():
    with pytest.raises(ValueError):
        transcript_report([])
