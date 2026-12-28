"""Few-label linear probe over frozen embeddings (audiosense/probe.py).

Pins the Perch 2.0 agile-modelling protocol as this codebase can run
it: frozen embeddings in, only a logistic-regression head trained, a
handful of labels per class. Synthetic embeddings stand in for YAMNet
embeddings (the adapter side is pinned in test_yamnet_embed.py).
"""
import numpy as np
import pytest

from audiosense.probe import LogisticProbe, few_shot_split


def _separable(seed=0, per_class=20, dim=16):
    rng = np.random.default_rng(seed)
    centers = {"alpha": -3.0, "beta": 0.0, "gamma": 3.0}
    X, y = [], []
    for label, c in centers.items():
        X.append(rng.normal(loc=c, scale=0.5, size=(per_class, dim)))
        y.extend([label] * per_class)
    return np.vstack(X), y


def test_probe_learns_separable_embeddings():
    X, y = _separable()
    probe = LogisticProbe().fit(X, y)
    assert probe.classes_ == ["alpha", "beta", "gamma"]
    assert probe.score(X, y) == 1.0


def test_probe_few_shot_protocol():
    # The Perch evaluation shape: 4 labelled examples per class train
    # the head; the rest are the test set.
    X, y = _separable(per_class=20)
    Xtr, ytr, Xte, yte = few_shot_split(X, y, n_per_class=4, seed=1)
    assert len(ytr) == 12 and len(yte) == 48
    probe = LogisticProbe().fit(Xtr, ytr)
    assert probe.score(Xte, yte) >= 0.9


def test_probe_predict_proba_rows_sum_to_one():
    X, y = _separable()
    probe = LogisticProbe().fit(X, y)
    proba = probe.predict_proba(X[:5])
    assert proba.shape == (5, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_probe_predict_single_vector():
    X, y = _separable()
    probe = LogisticProbe().fit(X, y)
    assert probe.predict(X[0]) == [y[0]]


def test_probe_is_deterministic():
    X, y = _separable()
    p1 = LogisticProbe().fit(X, y)
    p2 = LogisticProbe().fit(X, y)
    assert p1.predict(X) == p2.predict(X)


def test_probe_fit_guards():
    X, y = _separable()
    with pytest.raises(ValueError):
        LogisticProbe().fit(X, y[:-1])  # count mismatch
    with pytest.raises(ValueError):
        LogisticProbe().fit(X[:0], [])  # zero examples
    with pytest.raises(ValueError):
        LogisticProbe().fit(X[:5], ["alpha"] * 5)  # one class
    with pytest.raises(ValueError):
        LogisticProbe().fit(np.zeros(5), y[:5])  # not 2-D


def test_probe_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LogisticProbe().predict(np.zeros((1, 4)))


def test_few_shot_split_keeps_every_class_in_both_sets():
    X, y = _separable(per_class=10)
    _, ytr, _, yte = few_shot_split(X, y, n_per_class=3, seed=2)
    assert sorted(set(ytr)) == ["alpha", "beta", "gamma"]
    assert sorted(set(yte)) == ["alpha", "beta", "gamma"]


def test_few_shot_split_refuses_to_starve_test_set():
    X, y = _separable(per_class=4)
    with pytest.raises(ValueError):
        few_shot_split(X, y, n_per_class=4)
