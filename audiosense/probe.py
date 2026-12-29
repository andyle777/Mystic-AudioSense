"""
Few-label linear probes over frozen audio embeddings.

Implements the agile-modelling protocol from the Perch 2.0 note
(Google DeepMind, NeurIPS 2025 workshop): use a pretrained model purely
as a FROZEN embedding extractor, train only a logistic regression on a
handful of labelled examples per class (the note evaluates 4 / 8 / 16 /
32), and score the transfer. Perch 2.0 — trained on birds, never on
underwater audio — was top or second-best on every marine dataset at
every sample size under exactly this protocol, which is the evidence
that a frozen embedding plus a cheap linear head is a real classifier
path, not a toy.

In AudioSense the embedding source is YAMNet: ``YAMNetModel.embed``
returns the mean-pooled 1024-d embedding the model already computes
(and previously discarded). PANNs exposes the same path
(``PANNModel.embed``). This module is the head.

The probe is multinomial logistic regression trained by deterministic
full-batch gradient descent in pure NumPy — scikit-learn is not a
declared dependency of this package, and a probe that only runs where
an undeclared dependency happens to be installed is not a probe.

Scoring follows the note: the Perch evaluation reports AUC-ROC, not
accuracy, so alongside ``LogisticProbe.score`` (plain accuracy) this
module provides ``roc_auc`` — macro one-vs-rest AUC over a probability
matrix — and ``LogisticProbe.score_auc``. AUC is threshold-free: it
measures whether the probe RANKS the true class above the others,
which is what a handful-of-labels transfer claim actually rests on.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np


class LogisticProbe:
    """
    Multinomial logistic regression over frozen embeddings.

    Parameters
    ----------
    l2 : float, default 1e-3
        L2 penalty on the weight matrix (bias unpenalised).
    lr : float, default 0.5
        Gradient-descent step size on standardised inputs.
    epochs : int, default 300
        Full-batch passes. Training is deterministic: zero
        initialisation, no shuffling, no randomness.
    """

    def __init__(self, l2: float = 1e-3, lr: float = 0.5, epochs: int = 300):
        self.l2 = float(l2)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.classes_: List[str] = []
        self._W: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "LogisticProbe":
        X = np.asarray(X, dtype=np.float64)
        y = list(y)
        if X.ndim != 2:
            raise ValueError(f"embeddings must be a 2-D array, got shape {X.shape}")
        if X.shape[0] != len(y):
            raise ValueError(
                f"embedding/label count mismatch: {X.shape[0]} vs {len(y)}"
            )
        if X.shape[0] == 0:
            raise ValueError("cannot fit a probe on zero examples")
        classes = sorted(set(y))
        if len(classes) < 2:
            raise ValueError("a probe needs at least two distinct classes")

        self.classes_ = classes
        class_idx = {c: i for i, c in enumerate(classes)}
        Y = np.zeros((len(y), len(classes)))
        for row, label in enumerate(y):
            Y[row, class_idx[label]] = 1.0

        # Standardise with the TRAINING statistics; a constant feature
        # (std 0) is scaled by 1 so it contributes nothing rather than
        # dividing by zero — missing variation is not signal.
        self._mean = X.mean(axis=0)
        std = X.std(axis=0)
        self._std = np.where(std > 0, std, 1.0)
        Xs = (X - self._mean) / self._std

        n, d = Xs.shape
        W = np.zeros((d, len(classes)))
        b = np.zeros(len(classes))
        for _ in range(self.epochs):
            logits = Xs @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            P = exp / exp.sum(axis=1, keepdims=True)
            G = (P - Y) / n
            W -= self.lr * (Xs.T @ G + self.l2 * W)
            b -= self.lr * G.sum(axis=0)
        self._W = W
        self._b = b
        return self

    def _check_fitted(self):
        if self._W is None:
            raise RuntimeError("LogisticProbe is not fitted yet")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        Xs = (X - self._mean) / self._std
        logits = Xs @ self._W + self._b
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> List[str]:
        proba = self.predict_proba(X)
        return [self.classes_[int(i)] for i in proba.argmax(axis=1)]

    def score(self, X: np.ndarray, y: Sequence[str]) -> float:
        """Plain accuracy of the probe on labelled embeddings."""
        y = list(y)
        if not y:
            raise ValueError("cannot score against zero labels")
        preds = self.predict(X)
        return sum(p == t for p, t in zip(preds, y)) / len(y)

    def score_auc(self, X: np.ndarray, y: Sequence[str]) -> float:
        """Macro one-vs-rest AUC-ROC of the probe — the Perch protocol's metric."""
        y = list(y)
        if not y:
            raise ValueError("cannot score against zero labels")
        return roc_auc(y, self.predict_proba(X), self.classes_)


def _binary_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """
    AUC for one class via the Mann–Whitney rank statistic: the
    probability that a random positive outranks a random negative,
    with tied scores counting one half. Computed from average ranks
    so ties are handled exactly, in O(n log n).
    """
    n = len(scores)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = int(positive.sum())
    n_neg = n - n_pos
    return float(
        (ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def roc_auc(
    y_true: Sequence[str],
    proba: np.ndarray,
    classes: Sequence[str],
) -> float:
    """
    Macro one-vs-rest AUC-ROC of a probability matrix against labels.

    ``proba`` has one row per example and one column per entry of
    ``classes`` (the layout ``LogisticProbe.predict_proba`` returns).
    Each class contributes the AUC of its column treated as a binary
    score for that class; the result is the unweighted mean over
    classes. A class with no positive or no negative examples in
    ``y_true`` has no defined AUC and is SKIPPED — it is absent
    evidence, not a zero. If no class is scorable, raises ValueError.
    """
    y_true = list(y_true)
    classes = list(classes)
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or proba.shape != (len(y_true), len(classes)):
        raise ValueError(
            f"proba must have shape (n_examples, n_classes) = "
            f"({len(y_true)}, {len(classes)}), got {proba.shape}"
        )
    if not y_true:
        raise ValueError("roc_auc requires at least one example")
    aucs: List[float] = []
    for j, cls in enumerate(classes):
        positive = np.array([t == cls for t in y_true])
        n_pos = int(positive.sum())
        if n_pos == 0 or n_pos == len(y_true):
            continue
        aucs.append(_binary_auc(proba[:, j], positive))
    if not aucs:
        raise ValueError(
            "roc_auc is undefined: every class is either absent from "
            "or exhaustive of y_true"
        )
    return float(np.mean(aucs))


def few_shot_split(
    X: np.ndarray,
    y: Sequence[str],
    n_per_class: int,
    seed: int = 0,
) -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    """
    The Perch-protocol split: ``n_per_class`` labelled examples per
    class go to the training set, everything else to the test set.

    Returns (X_train, y_train, X_test, y_test). Raises ValueError when
    any class has fewer than ``n_per_class + 1`` examples — a class
    that would leave nothing to test on is reported, not silently
    dropped (a missing test class is missing evidence).
    """
    X = np.asarray(X)
    y = list(y)
    if X.shape[0] != len(y):
        raise ValueError(f"embedding/label count mismatch: {X.shape[0]} vs {len(y)}")
    if n_per_class < 1:
        raise ValueError("n_per_class must be at least 1")
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in sorted(set(y)):
        idx = np.array([i for i, t in enumerate(y) if t == cls])
        if len(idx) <= n_per_class:
            raise ValueError(
                f"class {cls!r} has {len(idx)} examples; "
                f"few_shot_split(n_per_class={n_per_class}) needs at least "
                f"{n_per_class + 1} so one remains for testing"
            )
        idx = rng.permutation(idx)
        train_idx.extend(idx[:n_per_class].tolist())
        test_idx.extend(idx[n_per_class:].tolist())
    train_idx.sort()
    test_idx.sort()
    return (
        X[train_idx],
        [y[i] for i in train_idx],
        X[test_idx],
        [y[i] for i in test_idx],
    )


# --- Held-out-source split (Whale Vocalizations adjudication) ---------------
#
# Extension pass (estate article upgrade, 29 Dec 2026). The Whale
# Vocalizations note's adjudication names the evaluation flaw in a
# random split of pooled recordings: test clips land in the same
# recordings and conditions as training clips, so autocorrelated
# audio makes the split optimistic. The corrective is a split by
# recording source/session — no source on both sides. few_shot_split
# above is the random/per-class protocol; this is its grouped twin.

def split_sources(
    sources: Sequence[str],
    test_fraction: float = 0.25,
    seed: int = 0,
) -> Tuple[List[str], List[str]]:
    """
    Partition the distinct recording sources into (train, test) sets.
    Whole sources only — a source is never divided. Deterministic for
    a given seed. At least one source stays in train and at least one
    goes to test; raises ValueError with fewer than two distinct
    sources or a fraction outside (0, 1).
    """
    distinct = sorted(set(sources))
    if len(distinct) < 2:
        raise ValueError(
            "held-out-source split needs at least two distinct sources"
        )
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    order = [distinct[i] for i in rng.permutation(len(distinct))]
    n_test = max(1, min(len(distinct) - 1, round(len(distinct) * test_fraction)))
    return sorted(order[n_test:]), sorted(order[:n_test])


def held_out_source_split(
    X: np.ndarray,
    y: Sequence[str],
    sources: Sequence[str],
    test_fraction: float = 0.25,
    seed: int = 0,
) -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    """
    Split embeddings/labels by recording source: every sample whose
    source is a test source goes to test, the rest to train. No
    source appears on both sides — that is the entire point.

    Returns (X_train, y_train, X_test, y_test), mirroring
    few_shot_split. Raises ValueError on length mismatches or fewer
    than two distinct sources.
    """
    X = np.asarray(X)
    y = list(y)
    sources = list(sources)
    if not (X.shape[0] == len(y) == len(sources)):
        raise ValueError(
            f"embedding/label/source count mismatch: "
            f"{X.shape[0]} vs {len(y)} vs {len(sources)}"
        )
    _, test_sources = split_sources(sources, test_fraction=test_fraction, seed=seed)
    test_set = set(test_sources)
    train_idx = [i for i, s in enumerate(sources) if s not in test_set]
    test_idx = [i for i, s in enumerate(sources) if s in test_set]
    return (
        X[train_idx],
        [y[i] for i in train_idx],
        X[test_idx],
        [y[i] for i in test_idx],
    )
