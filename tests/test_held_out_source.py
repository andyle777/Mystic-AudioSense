"""Held-out-source evaluation (estate extension pass, Whale
Vocalizations note adjudication): split by recording source so no
source appears on both sides, report per-class metrics, and record
the gap against the random split.

Taxonomy mappings verified empirically before writing: "Bark" and
"Dog" both map to "Animal sounds", so a Bark-for-Dog error is a
top-1 miss but a category hit.
"""
import numpy as np
import pytest

from audiosense.evaluation import (
    classification_report,
    per_class_report,
    split_gap_report,
)
from audiosense.probe import LogisticProbe, held_out_source_split, split_sources


def _dataset():
    # 4 sources x 4 samples; X column 0 is the sample index so split
    # membership can be checked exactly.
    sources = [f"site{i}" for i in range(4) for _ in range(4)]
    y = ["Bark", "Dog"] * 8
    X = np.arange(16, dtype=float).reshape(16, 1)
    return X, y, sources


def test_split_sources_disjoint_and_complete():
    sources = [f"site{i}" for i in range(6) for _ in range(3)]
    train, test = split_sources(sources, test_fraction=0.34, seed=1)
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == {f"site{i}" for i in range(6)}
    assert train and test


def test_split_sources_deterministic():
    sources = [f"s{i}" for i in range(5)]
    assert split_sources(sources, seed=3) == split_sources(sources, seed=3)


def test_split_sources_needs_two_sources():
    with pytest.raises(ValueError):
        split_sources(["only", "only"])


def test_held_out_source_split_no_source_on_both_sides():
    X, y, sources = _dataset()
    Xtr, ytr, Xte, yte = held_out_source_split(X, y, sources, seed=0)
    train_sources = {sources[int(i)] for i in Xtr[:, 0]}
    test_sources = {sources[int(i)] for i in Xte[:, 0]}
    assert train_sources.isdisjoint(test_sources)
    assert len(Xtr) + len(Xte) == 16
    assert len(ytr) == len(Xtr) and len(yte) == len(Xte)


def test_held_out_source_split_length_mismatch_raises():
    with pytest.raises(ValueError):
        held_out_source_split(np.zeros((3, 2)), ["a", "b"], ["s1", "s2", "s3"])


def test_probe_smoke_on_held_out_split():
    rng = np.random.default_rng(0)
    sources = [f"site{i}" for i in range(4) for _ in range(10)]
    y = (["Bark"] * 5 + ["Dog"] * 5) * 4
    X = np.array(
        [[2.0, 0.0] if lbl == "Bark" else [0.0, 2.0] for lbl in y]
    ) + rng.normal(0, 0.1, (40, 2))
    Xtr, ytr, Xte, yte = held_out_source_split(X, y, sources, seed=0)
    probe = LogisticProbe().fit(Xtr, ytr)
    acc = probe.score(Xte, yte)
    assert 0.0 <= acc <= 1.0


def test_per_class_report_category_vs_top1():
    cases = [
        ([("Bark", 0.9)], "Bark"),   # top-1 hit
        ([("Bark", 0.9)], "Dog"),    # top-1 miss, category hit
        ([("Speech", 0.9)], "Dog"),  # both miss (Human vs Animal sounds)
    ]
    rep = per_class_report(cases)
    dog = rep["per_class"]["Dog"]
    assert dog["n"] == 2
    assert dog["top1_accuracy"] == 0.0
    assert dog["category_accuracy"] == 0.5
    assert rep["per_class"]["Bark"]["top1_accuracy"] == 1.0


def test_split_gap_report_records_optimism():
    cases_random = [([("Bark", 0.9)], "Bark")] * 4
    cases_heldout = [([("Bark", 0.9)], "Bark"), ([("Bark", 0.9)], "Dog")] * 2
    gap = split_gap_report(
        classification_report(cases_random), classification_report(cases_heldout)
    )
    assert gap["top1_accuracy"] == pytest.approx(0.5)
    assert gap["category_accuracy"] == pytest.approx(0.0)
