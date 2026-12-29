"""PANNs frozen-embedding access (models/pann_model.py embed).

The tagger's inference returns (clipwise_output, embedding); predict /
predict_all always discarded the embedding — the same gap B4 closed
for YAMNet. embed() exposes it for the frozen-embedding probe
workflow (audiosense.probe). Fake tagger follows the test_pann.py
pattern, returning a known embedding alongside the scores.
"""
import numpy as np
import pytest

from audiosense.models.pann_model import PANNModel

_EMBEDDING = np.arange(8, dtype=np.float32).reshape(1, 8)  # batch 1 x dim 8


class _FakeTagger:
    labels = ["a", "b", "c"]

    def inference(self, waveform):
        return np.array([[0.3, 0.9, 0.1]]), _EMBEDDING


class _NoEmbeddingTagger:
    labels = ["a", "b", "c"]

    def inference(self, waveform):
        return np.array([[0.3, 0.9, 0.1]]), None


def _model(tagger):
    m = PANNModel.__new__(PANNModel)
    m._tagger = tagger
    m._labels = tagger.labels
    return m


def test_embed_returns_clip_embedding():
    out = _model(_FakeTagger()).embed(np.zeros(32000, dtype=np.float32))
    assert out.shape == (8,)
    assert np.array_equal(out, _EMBEDDING[0])


def test_embed_missing_embedding_raises():
    with pytest.raises(ValueError):
        _model(_NoEmbeddingTagger()).embed(np.zeros(32000, dtype=np.float32))


def test_predict_unaffected_by_embed_path():
    out = _model(_FakeTagger()).predict(np.zeros(32000, dtype=np.float32), top_k=2)
    assert [label for label, _ in out] == ["b", "a"]
