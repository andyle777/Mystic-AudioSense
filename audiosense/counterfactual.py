"""
One-attribute-at-a-time counterfactual probing for audio classifiers.

Extension pass (estate article upgrade, 29 Dec 2026), adapted from
the StylEx / GenAI Medical Imagery Investigation note: vary ONE
attribute at a time, rank attributes by their influence on the
classifier, and sort the findings into known / known-but-unexamined
/ novel / likely-confounded. The note's mechanism is a StyleGAN
generator; this audio stack has no generator, so attributes are
varied by signal processing instead — loudness by gain, tempo by
resampling, pitch by resampling at a 2^(st/12) factor (pitch and
tempo are coupled under plain resampling; that coupling is itself a
likely-confounded flag on the pitch row). That bounds which
attributes are auditable, exactly the generator-vocabulary limit the
note's adjudication names.

The four-way categorisation is an expert-panel step in the note.
This module does the measurement half — per-attribute influence
(mean absolute top-1 score shift) and label-flip rate, ranked — and
leaves the category field to be filled by whoever reviews the
report; it defaults to "unexamined" and is never auto-claimed.
"""

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

PredictionFn = Callable[[np.ndarray], Tuple[str, float]]

CATEGORIES = ("known", "known-but-unexamined", "novel", "likely-confounded")


def vary_loudness(signal: np.ndarray, gain: float) -> np.ndarray:
    """Scale amplitude by ``gain``."""
    return np.asarray(signal, dtype=float) * gain


def vary_tempo(signal: np.ndarray, rate: float) -> np.ndarray:
    """
    Resample the signal by ``rate`` (>1 = faster/shorter). The
    output is interpolated back onto the original length so downstream
    framing is unchanged; the periodic content is what moves.
    """
    x = np.asarray(signal, dtype=float)
    if x.size == 0:
        raise ValueError("vary_tempo requires a non-empty signal")
    stretched = np.interp(
        np.linspace(0, x.size - 1, max(2, int(x.size / rate))),
        np.arange(x.size),
        x,
    )
    return np.interp(np.linspace(0, stretched.size - 1, x.size),
                     np.arange(stretched.size), stretched)


def vary_pitch(signal: np.ndarray, semitones: float) -> np.ndarray:
    """
    Shift pitch by ``semitones`` via resampling at 2^(st/12),
    restored to the original length. Under plain resampling pitch
    and tempo are coupled — see the module docstring.
    """
    return vary_tempo(signal, rate=2.0 ** (semitones / 12.0))


# attribute name -> (transform, levels). Levels exclude the identity.
DEFAULT_ATTRIBUTES: Dict[str, Tuple[Callable[..., np.ndarray], Tuple[float, ...]]] = {
    "loudness": (vary_loudness, (0.5, 2.0)),
    "tempo": (vary_tempo, (0.8, 1.25)),
    "pitch": (vary_pitch, (-4.0, 4.0)),
}


def counterfactual_probe(
    signal: np.ndarray,
    predict_fn: PredictionFn,
    attributes: Dict[str, Tuple[Callable[..., np.ndarray], Tuple[float, ...]]] = None,
) -> Dict[str, Any]:
    """
    Probe ``predict_fn`` on ``signal``: take the base prediction,
    then for each attribute vary it one level at a time (nothing else
    changes) and measure the mean absolute shift of the base label's
    score and how often the top-1 label flips.

    ``predict_fn(signal)`` returns ``(label, score)`` for its top-1
    label; the score tracked across variations is the score assigned
    to the BASE label — a variation that flips the label scores the
    base label at 0.0 unless predict_fn reports otherwise, so callers
    wanting exact base-label scores should wrap a scorer that returns
    the base label's score directly.

    Returns {"base": (label, score), "attributes": [rows ranked by
    influence desc]}; each row carries "category": "unexamined" for
    the reviewing panel to replace with one of CATEGORIES.
    """
    attributes = attributes if attributes is not None else DEFAULT_ATTRIBUTES
    x = np.asarray(signal, dtype=float)
    base_label, base_score = predict_fn(x)
    rows: List[Dict[str, Any]] = []
    for name, (transform, levels) in attributes.items():
        shifts: List[float] = []
        flips = 0
        for level in levels:
            varied = transform(x, level)
            label, score = predict_fn(varied)
            if label == base_label:
                shifts.append(abs(float(score) - float(base_score)))
            else:
                flips += 1
                shifts.append(abs(float(base_score)))
        rows.append(
            {
                "attribute": name,
                "levels": list(levels),
                "influence": float(np.mean(shifts)) if shifts else 0.0,
                "flip_rate": flips / len(levels),
                "category": "unexamined",
            }
        )
    rows.sort(key=lambda r: (-r["influence"], r["attribute"]))
    return {"base": (base_label, float(base_score)), "attributes": rows}
