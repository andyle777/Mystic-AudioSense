"""Missing-input handling in preprocessing (audio/preprocess.py).

Before this change an empty array flowed through preprocess_audio as a
zero-length ProcessedAudio (verified against the live tree: duration
0.0, both arrays empty) and into three model adapters, where the
missing signal surfaced as an obscure downstream failure — or worse,
didn't. The SensorFM principle applied at this scale: missingness is
named at the boundary, not imputed, discarded silently, or disguised
as signal.
"""
import numpy as np
import pytest

from audiosense.audio.preprocess import ProcessedAudio, preprocess_audio


def test_empty_array_raises_with_clear_message():
    with pytest.raises(ValueError, match="empty audio array"):
        preprocess_audio(np.array([], dtype=np.float32))


def test_zero_length_float_array_raises():
    with pytest.raises(ValueError):
        preprocess_audio(np.zeros(0, dtype=np.float32))


def test_nonempty_array_still_preprocesses():
    out = preprocess_audio(np.zeros(1600, dtype=np.float32), orig_sr=16000)
    assert isinstance(out, ProcessedAudio)
    assert out.duration > 0
    assert not out.is_empty


def test_is_empty_property():
    empty = ProcessedAudio(
        audio_16k=np.array([], dtype=np.float32),
        audio_32k=np.array([], dtype=np.float32),
        duration=0.0,
    )
    assert empty.is_empty
    full = ProcessedAudio(
        audio_16k=np.zeros(16, dtype=np.float32),
        audio_32k=np.zeros(32, dtype=np.float32),
        duration=0.001,
    )
    assert not full.is_empty
