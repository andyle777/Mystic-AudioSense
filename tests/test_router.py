"""Switcher routing (switcher/router.py).

The speech-vs-environment switcher decides transcription vs context
generation for every prediction and had no test coverage before v1.2.0.
These tests pin the current, by-design behaviour (including the substring
heuristic the v1.1.0 audit recorded as intentional) and the per-instance
tuning contract.
"""
import pytest

from audiosense.switcher.router import Switcher, normalize_label


def test_speech_label_routes_to_transcription():
    out = Switcher().route(["Speech"])
    assert out["route"] == "transcription"
    assert out["speech_labels"] == [{"label": "Speech", "confidence": 1.0}]


def test_environmental_label_routes_to_rag():
    out = Switcher().route(["Rain"])
    assert out["route"] == "rag"
    assert out["speech_labels"] == []


def test_non_speech_human_sound_routes_to_rag():
    # Laughter is human but not speech: context route, not transcription.
    assert Switcher().route(["Laughter"])["route"] == "rag"


def test_dict_input_with_score_key():
    out = Switcher().route([{"label": "Conversation", "score": 0.7}])
    assert out["route"] == "transcription"
    assert out["speech_labels"][0]["confidence"] == 0.7


def test_tuple_input():
    out = Switcher().route([("Birdsong", 0.9)])
    assert out["route"] == "rag"
    assert out["all_labels"] == [{"label": "Birdsong", "confidence": 0.9}]


def test_move_label_to_human_reroutes():
    sw = Switcher()
    assert sw.route(["Birds_chirping"])["route"] == "rag"
    sw("Birds_chirping", "HUMAN")
    assert sw.route(["Birds_chirping"])["route"] == "transcription"


def test_move_speech_label_to_env_overrides_indicator():
    sw = Switcher()
    sw.move_label("Speech", "ENV")
    assert sw.route(["Speech"])["route"] == "rag"


def test_move_label_unknown_category_raises():
    with pytest.raises(ValueError):
        Switcher().move_label("Rain", "SIDEWAYS")


def test_normalize_label_underscores_case_and_space():
    assert normalize_label("  Male_speech,  Man-speaking ") == "male speech, man speaking"
