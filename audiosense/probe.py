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
(and previously discarded). This module is the head.

The probe is multinomial logistic regression trained by deterministic
full-batch gradient descent in pure NumPy — scikit-learn is not a
declared dependency of this package, and a probe that only runs where
an undeclared dependency happens to be installed is not a probe.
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
