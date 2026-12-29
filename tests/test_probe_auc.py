"""Perch-protocol AUC-ROC scoring (audiosense/probe.py roc_auc).

The Perch 2.0 note scores its few-label probes by AUC-ROC, not
accuracy: whether the frozen embedding ranks the true class above
the others. These tests pin roc_auc against hand-computed values —
perfect separation, full reversal, a 3-of-4-pairs case worth exactly
0.75, and all-tied scores worth exactly 0.5 — plus the macro
one-vs-rest averaging and the undefined-class rules.
"""
import numpy as np
import pytest

from audiosense.probe import LogisticProbe, roc_auc


def test_roc_auc_perfect_separation():
    y = ["alpha", "alpha", "beta", "beta"]
    proba = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.3, 0.7],
            [0.1, 0.9],
        ]
    )
    assert roc_auc(y, proba, ["alpha", "beta"]) == 1.0


def test_roc_auc_full_reversal():
    y = ["alpha", "alpha", "beta", "beta"]
    proba = np.array(
        [
            [0.1, 0.9],
            [0.2, 0.8],
            [0.7, 0.3],
            [0.9, 0.1],
        ]
    )
    assert roc_auc(y, proba, ["alpha", "beta"]) == 0.0


def test_roc_auc_hand_computed_three_quarters():
    # Alpha scores for the two alpha rows are 0.9 and 0.4; for the
    # beta rows 0.35 and 0.8. Of the 4 positive/negative pairs, 3 are
    # ranked correctly (0.4 vs 0.8 is not) -> AUC 0.75. The beta
    # column is the mirror image and also gives 0.75.
    y = ["alpha", "alpha", "beta", "beta"]
    proba = np.array(
        [
            [0.90, 0.10],
            [0.40, 0.60],
            [0.35, 0.65],
            [0.80, 0.20],
        ]
    )
    assert roc_auc(y, proba, ["alpha", "beta"]) == pytest.approx(0.75)


def test_roc_auc_all_tied_scores_are_one_half():
    y = ["alpha", "alpha", "beta", "beta"]
    proba = np.full((4, 2), 0.5)
    assert roc_auc(y, proba, ["alpha", "beta"]) == 0.5


def test_roc_auc_macro_averages_per_class():
    # Alpha and beta separate perfectly (AUC 1.0 each); the gamma
    # column is constant, so every gamma comparison ties (AUC 0.5).
    # Macro average: (1.0 + 1.0 + 0.5) / 3.
    y = ["alpha", "alpha", "beta", "beta", "gamma", "gamma"]
    proba = np.array(
        [
            [0.60, 0.10, 0.30],
            [0.60, 0.10, 0.30],
            [0.10, 0.60, 0.30],
            [0.10, 0.60, 0.30],
            [0.35, 0.35, 0.30],
            [0.35, 0.35, 0.30],
        ]
    )
    assert roc_auc(y, proba, ["alpha", "beta", "gamma"]) == pytest.approx(2.5 / 3)


def test_roc_auc_skips_class_absent_from_labels():
    # "gamma" is listed as a class but never occurs: its AUC is
    # undefined and must be skipped, not scored as zero.
    y = ["alpha", "beta"]
    proba = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]])
    assert roc_auc(y, proba, ["alpha", "beta", "gamma"]) == 1.0


def test_roc_auc_undefined_when_one_class_only():
    with pytest.raises(ValueError):
        roc_auc(["alpha", "alpha"], np.array([[0.9, 0.1], [0.8, 0.2]]), ["alpha", "beta"])


def test_roc_auc_shape_guards():
    with pytest.raises(ValueError):
        roc_auc(["alpha", "beta"], np.array([[0.9], [0.1]]), ["alpha", "beta"])
    with pytest.raises(ValueError):
        roc_auc([], np.zeros((0, 2)), ["alpha", "beta"])


def test_probe_score_auc_on_separable_embeddings():
    rng = np.random.default_rng(0)
    centers = {"alpha": -3.0, "beta": 0.0, "gamma": 3.0}
    X, y = [], []
    for label, c in centers.items():
        X.append(rng.normal(loc=c, scale=0.5, size=(20, 16)))
        y.extend([label] * 20)
    probe = LogisticProbe().fit(np.vstack(X), y)
    assert probe.score_auc(np.vstack(X), y) == 1.0
    with pytest.raises(ValueError):
        probe.score_auc(np.vstack(X), [])
