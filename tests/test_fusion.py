"""Consensus fusion (labels/top.py fuse_predictions).

The triple-model weighted consensus (AST 0.5 / PANNs 0.3 / YAMNet 0.2) is
the core of AudioSense and had no test coverage before v1.2.0. These tests
pin the weighting, ordering, rounding and k semantics — including the
k <= 0 edge, which previously sliced from the end of the ranking and
silently returned nearly every label.
"""
from audiosense.labels.top import fuse_predictions


def test_weights_ast_dominates():
    # Same raw score from each model alone: AST (0.5) > PANNs (0.3) > YAMNet (0.2).
    out = fuse_predictions([("x", 1.0)], [("y", 1.0)], [("z", 1.0)], k=3)
    assert [lbl for lbl, _ in out] == ["x", "y", "z"]
    assert [score for _, score in out] == [0.5, 0.3, 0.2]


def test_agreement_across_models_accumulates():
    # A label all three models agree on beats a stronger single-model label.
    out = fuse_predictions(
        [("shared", 0.6), ("solo", 1.0)],
        [("shared", 0.6)],
        [("shared", 0.6)],
        k=2,
    )
    assert out[0][0] == "shared"
    assert out[0][1] == round(0.6 * 0.5 + 0.6 * 0.3 + 0.6 * 0.2, 4)


def test_scores_rounded_to_4dp():
    out = fuse_predictions([("a", 0.123456)], [], [], k=1)
    assert out == [("a", round(0.123456 * 0.5, 4))]


def test_k_truncates():
    out = fuse_predictions([("a", 1.0), ("b", 0.9), ("c", 0.8)], [], [], k=2)
    assert [lbl for lbl, _ in out] == ["a", "b"]


def test_k_larger_than_label_count_returns_all():
    out = fuse_predictions([("a", 1.0)], [("b", 1.0)], [], k=99)
    assert len(out) == 2


def test_empty_inputs_return_empty():
    assert fuse_predictions([], [], []) == []


def test_k_zero_returns_empty():
    assert fuse_predictions([("a", 1.0)], [], [], k=0) == []


def test_k_negative_returns_empty():
    assert fuse_predictions([("a", 1.0), ("b", 0.9)], [], [], k=-1) == []
