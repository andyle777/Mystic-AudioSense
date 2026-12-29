"""One-attribute-at-a-time counterfactual probing (estate extension
pass, adapted from the StylEx note). The classifier double is
amplitude-driven only, so loudness must rank first and tempo/pitch —
which preserve amplitude under resampling — must show ~no influence.
That asymmetry is the positive control, in the note's sense.
"""
import numpy as np

from audiosense.counterfactual import (
    counterfactual_probe,
    vary_loudness,
    vary_pitch,
    vary_tempo,
)


def _amplitude_classifier(signal):
    level = float(np.mean(np.abs(signal)))
    return ("loud", level) if level > 0.4 else ("quiet", level)


def _sine(n=4000, amp=0.5, freq=8.0):
    t = np.linspace(0.0, 1.0, n)
    return amp * np.sin(2 * np.pi * freq * t)


def test_vary_loudness_scales():
    x = np.ones(10)
    assert np.allclose(vary_loudness(x, 2.0), 2.0)
    assert np.allclose(vary_loudness(x, 0.5), 0.5)


def test_vary_tempo_and_pitch_preserve_length():
    x = _sine()
    assert len(vary_tempo(x, 1.25)) == len(x)
    assert len(vary_pitch(x, 4.0)) == len(x)


def test_probe_ranks_the_true_driver_first():
    rep = counterfactual_probe(_sine(), _amplitude_classifier)
    rows = rep["attributes"]
    assert rows[0]["attribute"] == "loudness"
    assert rows[0]["flip_rate"] == 0.5  # gain 2.0 flips quiet -> loud
    by_name = {r["attribute"]: r for r in rows}
    assert by_name["tempo"]["influence"] < rows[0]["influence"]
    assert by_name["pitch"]["influence"] < rows[0]["influence"]


def test_probe_rows_start_unexamined():
    rep = counterfactual_probe(_sine(), _amplitude_classifier)
    assert all(r["category"] == "unexamined" for r in rep["attributes"])
    assert rep["base"][0] == "quiet"
