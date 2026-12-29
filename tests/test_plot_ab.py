"""Plot-image vs numeric-string format A/B harness (estate extension
pass, "Plots unlock time-series" note). This is a test-harness
change: it pins the A/B mechanics — both representations built from
the same series, the same predictor called under both conditions,
accuracy and estimated token cost reported per condition, and the
adoption rules (plot only where it wins; numeric always for
precision-critical readings). It does NOT claim the plot format wins
on the estate's real tasks — that verdict needs a multimodal model
run, which is Andy's tap.
"""
import struct
import zlib

import numpy as np
import pytest

from audiosense.plot_ab import (
    ab_verdict,
    estimate_image_tokens,
    estimate_text_tokens,
    make_representation,
    numeric_string,
    render_plot_png,
    run_format_ab,
)


def _decode_png_gray(png: bytes) -> np.ndarray:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = b""
    width = height = None
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos:pos + 4])
        tag = png[pos + 4:pos + 8]
        data = png[pos + 8:pos + 8 + length]
        if tag == b"IHDR":
            width, height = struct.unpack(">II", data[:8])
        elif tag == b"IDAT":
            idat += data
        pos += 12 + length
    raw = zlib.decompress(idat)
    rows = []
    stride = width + 1
    for i in range(height):
        row = raw[i * stride:(i + 1) * stride]
        assert row[0] == 0  # filter: none
        rows.append(np.frombuffer(row[1:], dtype=np.uint8))
    return np.stack(rows)


def _slope_from_numeric(payload: str) -> str:
    vals = [float(v) for v in payload.split(",")]
    return "rising" if vals[-1] > vals[0] else "falling"


def _slope_from_plot(payload: bytes) -> str:
    img = _decode_png_gray(payload)
    dark = img < 128
    half = img.shape[1] // 2
    left_rows = np.where(dark[:, :half].any(axis=1))[0]
    right_rows = np.where(dark[:, half:].any(axis=1))[0]
    # y grows downward: a rising series ends HIGHER on the canvas,
    # i.e. at SMALLER row indices on the right than on the left.
    return "rising" if right_rows.mean() < left_rows.mean() else "falling"


def _predict(rep) -> str:
    if rep["kind"] == "numeric":
        return _slope_from_numeric(rep["payload"])
    return _slope_from_plot(rep["payload"])


def test_numeric_string_format():
    assert numeric_string([1.0, 2.5, -0.25]) == "1.000,2.500,-0.250"


def test_render_plot_png_is_a_real_png():
    png = render_plot_png([0.0, 1.0, 0.0, 1.0], width=64, height=64)
    img = _decode_png_gray(png)
    assert img.shape == (64, 64)
    assert (img < 128).any()  # the line was drawn
    assert (img == 255).any()  # on a white canvas


def test_render_plot_empty_raises():
    with pytest.raises(ValueError):
        render_plot_png([])


def test_token_estimators():
    assert estimate_text_tokens("abcd") == 1
    assert estimate_text_tokens("abcde") == 2
    assert estimate_image_tokens(256, 256) == 85 + 170
    assert estimate_image_tokens(1024, 512) == 85 + 170 * 2


def test_make_representation_kinds():
    rep_n = make_representation([0.0, 1.0], "numeric")
    rep_p = make_representation([0.0, 1.0], "plot")
    assert isinstance(rep_n["payload"], str)
    assert isinstance(rep_p["payload"], bytes)
    with pytest.raises(ValueError):
        make_representation([0.0], "hologram")


def test_run_format_ab_reports_both_conditions():
    cases = [
        (list(np.linspace(0.0, 1.0, 32)), "rising"),
        (list(np.linspace(1.0, 0.0, 32)), "falling"),
    ]
    rep = run_format_ab(cases, _predict)
    assert rep["n"] == 2
    assert rep["conditions"]["numeric"]["accuracy"] == 1.0
    assert rep["conditions"]["plot"]["accuracy"] == 1.0
    assert rep["conditions"]["numeric"]["mean_tokens"] > 0
    assert rep["conditions"]["plot"]["mean_tokens"] > 0


def test_ab_verdict_tie_picks_cheaper():
    report = {
        "conditions": {
            "numeric": {"accuracy": 0.9, "mean_tokens": 40.0},
            "plot": {"accuracy": 0.9, "mean_tokens": 255.0},
        }
    }
    assert ab_verdict(report) == "numeric"


def test_ab_verdict_picks_accuracy_winner():
    report = {
        "conditions": {
            "numeric": {"accuracy": 0.7, "mean_tokens": 40.0},
            "plot": {"accuracy": 0.9, "mean_tokens": 255.0},
        }
    }
    assert ab_verdict(report) == "plot"


def test_ab_verdict_precision_critical_is_always_numeric():
    report = {
        "conditions": {
            "numeric": {"accuracy": 0.5, "mean_tokens": 40.0},
            "plot": {"accuracy": 1.0, "mean_tokens": 255.0},
        }
    }
    assert ab_verdict(report, precision_critical=True) == "numeric"
