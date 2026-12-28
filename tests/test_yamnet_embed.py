"""YAMNet frozen-embedding access (models/yamnet_model.py embed paths).

The hub model returns (scores, embeddings, spectrogram); predict /
predict_all always discarded the embeddings. embed_frames / embed
expose them for the Perch 2.0-style frozen-embedding workflow
(audiosense.probe). Fake hub model follows the test_topk_edges.py
pattern: a callable returning tensor-likes with .numpy().
"""
import numpy as np
import pytest

from audiosense.models.yamnet_model import YAMNetModel


class _FakeTensor:
    def __init__(self, arr):
        self._arr = arr

    def numpy(self):
        return self._arr


_FRAMES = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)  # 3 frames x dim 4


def _yamnet(frames=_FRAMES):
    m = YAMNetModel.__new__(YAMNetModel)
    m._model = lambda audio: (
        _FakeTensor(np.zeros((3, 3), dtype=np.float32)),
        _FakeTensor(frames),
        None,
    )
    m._class_names = ["a", "b", "c"]
    return m


def test_embed_frames_returns_all_frames():
    out = _yamnet().embed_frames(np.zeros(16000, dtype=np.float32))
    assert out.shape == (3, 4)
    assert np.array_equal(out, _FRAMES)


def test_embed_mean_pools_frames():
    out = _yamnet().embed(np.zeros(16000, dtype=np.float32))
    assert out.shape == (4,)
    assert np.allclose(out, _FRAMES.mean(axis=0))


def test_embed_no_frames_raises():
    empty = np.zeros((0, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        _yamnet(frames=empty).embed_frames(np.zeros(16000, dtype=np.float32))
