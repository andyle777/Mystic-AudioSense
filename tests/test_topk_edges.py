"""Model-adapter top_k edge cases (pann_model.py, yamnet_model.py, ast_model.py).

v1.1.0 clamped top_k's UPPER bound in PANNs (A-D6). The lower bound was
never guarded in any adapter: with top_k=0, the numpy adapters slice
``[-0:]`` — the whole array — and return every label instead of none;
a negative top_k slices from the wrong end or raises inside torch.topk.
Contract pinned here: top_k <= 0 returns an empty list from every adapter.
"""
import types

import numpy as np

from audiosense.models.pann_model import PANNModel
from audiosense.models.yamnet_model import YAMNetModel
from audiosense.models.ast_model import ASTModel


# --- PANNs (fake tagger, same pattern as test_pann.py) ---

class _FakeTagger:
    labels = ["a", "b", "c"]

    def inference(self, waveform):
        return np.array([[0.3, 0.9, 0.1]]), None


def _pann():
    m = PANNModel.__new__(PANNModel)
    m._tagger = _FakeTagger()
    m._labels = _FakeTagger.labels
    return m


def test_pann_top_k_zero_returns_empty():
    assert _pann().predict(np.zeros(16000, dtype=np.float32), top_k=0) == []


def test_pann_top_k_negative_returns_empty():
    assert _pann().predict(np.zeros(16000, dtype=np.float32), top_k=-1) == []


# --- YAMNet (fake hub model returning a tensor-like) ---

class _FakeScores:
    def numpy(self):
        return np.array([[0.3, 0.9, 0.1]], dtype=np.float32)


def _yamnet():
    m = YAMNetModel.__new__(YAMNetModel)
    m._model = lambda audio: (_FakeScores(), None, None)
    m._class_names = ["a", "b", "c"]
    return m


def test_yamnet_top_k_zero_returns_empty():
    assert _yamnet().predict(np.zeros(16000, dtype=np.float32), top_k=0) == []


def test_yamnet_top_k_negative_returns_empty():
    assert _yamnet().predict(np.zeros(16000, dtype=np.float32), top_k=-2) == []


def test_yamnet_top_k_within_range_unchanged():
    out = _yamnet().predict(np.zeros(16000, dtype=np.float32), top_k=2)
    assert [label for label, _ in out] == ["b", "a"]


# --- AST (fake extractor + model over real torch tensors) ---

def _ast():
    import torch

    m = ASTModel.__new__(ASTModel)
    m._torch_device = "cpu"
    m._extractor = lambda audio, sampling_rate=None, return_tensors=None: {
        "input_values": torch.zeros(1, 4)
    }

    def fake_model(**inputs):
        return types.SimpleNamespace(logits=torch.tensor([[0.1, 0.9, 0.2]]))

    fake_model.config = types.SimpleNamespace(id2label={0: "a", 1: "b", 2: "c"})
    m._model = fake_model
    return m


def test_ast_top_k_zero_returns_empty():
    assert _ast().predict(np.zeros(16000, dtype=np.float32), top_k=0) == []


def test_ast_top_k_negative_returns_empty():
    assert _ast().predict(np.zeros(16000, dtype=np.float32), top_k=-1) == []


def test_ast_top_k_within_range_unchanged():
    out = _ast().predict(np.zeros(16000, dtype=np.float32), top_k=1)
    assert [label for label, _ in out] == ["b"]
