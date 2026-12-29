"""
Plot-image vs numeric-string input-format A/B harness.

Extension pass (estate article upgrade, 29 Dec 2026), from the
"Plots unlock time-series" note: multimodal models understood
time-series better through their vision encoder than through text —
a rendered plot beat the raw numeric string on every task the note
ran, with reasoning over a plot up to 10x cheaper in tokens. The
note's adjudication carries the counter-rule this harness encodes:
keep numeric input for precision-critical readings (exact
amplitudes, threshold crossings), where a plot's lossy axis-reading
is the unprobed failure mode.

This module is the A/B instrument, not a verdict. It renders an
audio feature time-series two ways — the current numeric-string
representation and a plot image (PNG, rendered with the standard
library only: matplotlib is present in the dev venv but is NOT a
declared dependency of this package, so the renderer is a small
stdlib PNG writer over a NumPy raster) — hands each representation
to an injected predictor under identical conditions, and reports
accuracy and token cost per condition. ``ab_verdict`` adopts the
plot format only where it wins, and never for a precision-critical
task.

Token costs are ESTIMATES from the named estimators below
(chars/4 for text; a tile model for images), reported so the two
conditions can be compared — they are not a vendor's billing.
"""

import math
import struct
import zlib
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

# --- Token estimators (named, replaceable) ----------------------------------

def estimate_text_tokens(text: str) -> int:
    """Rough text token estimate: ceil(len/4). An estimator, not a tokenizer."""
    return int(math.ceil(len(text) / 4.0))


def estimate_image_tokens(width: int, height: int, tile: int = 512,
                          tokens_per_tile: int = 170, base: int = 85) -> int:
    """
    Tile-model image token estimate: a fixed base plus a per-tile
    charge over 512px tiles. An estimator for A/B comparison, not a
    vendor's billing formula.
    """
    tiles = math.ceil(width / tile) * math.ceil(height / tile)
    return base + tokens_per_tile * tiles


# --- Representations --------------------------------------------------------

def numeric_string(series: Sequence[float], precision: int = 3) -> str:
    """The current representation: the series as a comma-joined string."""
    return ",".join(f"{float(v):.{precision}f}" for v in series)


def _png_bytes(gray: np.ndarray) -> bytes:
    """Encode a uint8 grayscale array as a PNG using only the stdlib."""
    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def render_plot_png(series: Sequence[float], width: int = 256,
                    height: int = 256) -> bytes:
    """
    Render the series as a line plot on a white canvas and return PNG
    bytes. The y-range is the series' own min/max (a constant series
    renders as a midline). Axis reading from this image is lossy by
    construction — that loss is what the A/B measures.
    """
    values = np.asarray(series, dtype=float)
    if values.size == 0:
        raise ValueError("render_plot_png requires a non-empty series")
    canvas = np.full((height, width), 255, dtype=np.uint8)
    lo, hi = float(values.min()), float(values.max())
    span = (hi - lo) or 1.0
    xs = np.linspace(0, width - 1, values.size).astype(int)
    ys = (height - 1) - ((values - lo) / span * (height - 1)).astype(int)
    for x, y in zip(xs, ys):
        canvas[max(0, y - 1):y + 2, x] = 0
    return _png_bytes(canvas)


def make_representation(series: Sequence[float], kind: str,
                        width: int = 256, height: int = 256) -> Dict[str, Any]:
    """
    Build one representation dict: {"kind", "payload", "tokens"}.
    kind is "numeric" (payload str) or "plot" (payload PNG bytes).
    """
    if kind == "numeric":
        payload: Any = numeric_string(series)
        tokens = estimate_text_tokens(payload)
    elif kind == "plot":
        payload = render_plot_png(series, width=width, height=height)
        tokens = estimate_image_tokens(width, height)
    else:
        raise ValueError(f"unknown representation kind: {kind!r}")
    return {"kind": kind, "payload": payload, "tokens": tokens}


# --- The A/B ----------------------------------------------------------------

def run_format_ab(
    cases: Sequence[Tuple[Sequence[float], str]],
    predict: Callable[[Dict[str, Any]], str],
    kinds: Sequence[str] = ("numeric", "plot"),
) -> Dict[str, Any]:
    """
    Run the format A/B: for each ``(series, expected_label)`` case,
    build each representation and call ``predict(representation)``
    under identical conditions (same cases, same predictor). Reports
    per-condition accuracy, mean estimated tokens, and n.

    Raises ValueError on an empty case list.
    """
    if not cases:
        raise ValueError("run_format_ab requires at least one case")
    report: Dict[str, Any] = {"n": len(cases), "conditions": {}}
    for kind in kinds:
        hits = 0
        tokens = 0
        for series, expected in cases:
            rep = make_representation(series, kind)
            tokens += rep["tokens"]
            if predict(rep) == expected:
                hits += 1
        report["conditions"][kind] = {
            "accuracy": hits / len(cases),
            "mean_tokens": tokens / len(cases),
        }
    return report


def ab_verdict(report: Dict[str, Any], precision_critical: bool = False) -> str:
    """
    Decide which format to adopt from an A/B report.

    Rules, per the note and its adjudication:
    - precision-critical task -> "numeric", always (a plot's lossy
      axis-reading is the unprobed failure mode);
    - otherwise the higher-accuracy condition wins;
    - on an accuracy tie, the cheaper (fewer mean tokens) wins.
    """
    if precision_critical:
        return "numeric"
    conds = report["conditions"]
    best = None
    for kind, stats in conds.items():
        key = (stats["accuracy"], -stats["mean_tokens"])
        if best is None or key > best[0]:
            best = (key, kind)
    return best[1]
