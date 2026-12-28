<div align="center">

# 🎙️ AudioSense

## This fork — Mystic-AudioSense

**Latest recorded release: v1.2.0 (`d967c5f7`).** The follow-up hardens adapter and fusion `top_k` boundaries, version metadata, and consensus/switcher/timeout coverage; 53 tests were reported passing. The v1.1.0 repair list below remains historical evidence.

Fork of [mohanevs/AudioSense](https://github.com/mohanevs/AudioSense) (MIT; LICENSE unchanged, upstream credited in full — everything above this section is the upstream README, preserved). The Mystic delta, v1.1.0 (27 Dec 2026), is seven verified defect fixes, each with a regression test in `tests/`:

- **storage/database.py** — the JSON store now writes atomically (same-directory temp file + `os.replace`); a corrupt database is quarantined to a `.corrupt` copy instead of silently discarding all history, and `view_db` returns the empty structure on a corrupt file instead of raising.
- **models/manager.py** — the Whisper transcriber inherits the manager's configured device instead of always running on CPU.
- **labels/selected.py** — `get_label` returns `None` when no candidate meets `min_confidence` / the requested category, as its docstring always promised.
- **audio/conversion.py** — the moviepy fallback resolves `AudioFileClip` across moviepy 2.x and <2.x (the old `moviepy.editor` import was dead on current installs).
- **cli.py** — `audiosense setup --llm` now matches the `--llm` flag it documents (it previously tested for `llm` and never matched).
- **models/pann_model.py** — `predict` clamps `top_k` to the 527-label count, mirroring YAMNet.
- **pyproject.toml** — license in PEP 621 table form (the bare string is rejected by current setuptools); version 1.1.0.

Test suite: 18 passed. One pre-existing suite test was reconciled with a citation in the test: it asserted an accumulation semantic for `current_labels` that contradicts the module's documented latest-inference-only rotation, and it fails identically against the pristine pre-fix code.

**The Mystic delta, v1.2.0 (27 Dec 2026)** — a hardening and test-coverage pass over the same code (upstream `mohanevs/AudioSense` has shipped nothing since the fork base `b692e36a`, verified 27 Dec 2026, so there was nothing to merge):

- **top_k lower bound guarded in all three model adapters** (`models/pann_model.py`, `models/yamnet_model.py`, `models/ast_model.py`) — v1.1.0 clamped the upper bound (A-D6), but `top_k=0` made the numpy adapters slice `[-0:]` and return *every* label, a negative `top_k` sliced from the wrong end, and AST raised inside `torch.topk`. Contract now uniform: `top_k <= 0` returns an empty list.
- **Consensus fusion edge** (`labels/top.py`) — `fuse_predictions` with `k <= 0` silently returned nearly the whole ranking (`sorted[:k]` with negative `k`); it now returns an empty list.
- **Version drift fixed** — `audiosense.__version__` still reported `1.0.1` after the v1.1.0 bump (only `pyproject.toml` had been updated); both now read 1.2.0, with a regression test pinning them equal.
- **Project URLs repointed to this fork** in `pyproject.toml` (they still pointed at the upstream repository and issue tracker).
- **New test coverage for previously untested core logic**: consensus fusion weights/ordering/rounding (`tests/test_fusion.py`), switcher routing and per-instance tuning (`tests/test_router.py`), adapter `top_k` edges (`tests/test_topk_edges.py`), and the `predict(time=...)` timeout validator (`tests/test_engine_timeout.py`).

Test suite: 53 passed.

### *Audio Intelligence for Machines, Robots, and Modern Applications*

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyPI Version](https://img.shields.io/badge/pypi-v1.0.1-00C49F.svg?style=for-the-badge)](https://pypi.org/project/audiosense/)
[![Models](https://img.shields.io/badge/Ensemble-AST%20%7C%20PANN%20%7C%20YAMNet-9900EF.svg?style=for-the-badge)](https://github.com/mohanevs/AudioSense)
[![Speech](https://img.shields.io/badge/Speech-Whisper%20%7C%20Silero%20VAD-FF6F00.svg?style=for-the-badge)](https://github.com/mohanevs/AudioSense)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg?style=for-the-badge)](https://github.com/mohanevs/AudioSense)
[![License](https://img.shields.io/badge/license-MIT-blueviolet.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-how-it-works-architecture">Architecture</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-contributing">Contributing</a>
</p>

---

</div>

## 📌 Overview

Computers see really well (YOLO, OpenCV) and read text like pros (LLMs), but when it comes to raw sound, they've been mostly deaf. A camera might spot someone standing near a door, but it completely misses footsteps creeping up from around the corner, a window shattering in another room, or a faucet left overflowing.

**AudioSense** gives machines actual ears. It’s an audio perception library designed to turn raw acoustic signals into:

1. **Events** — *What just happened and when* (sound event classification & detection).
2. **Speech** — *What was spoken* (automatic VAD gating and transcription).
3. **Context** — *What it means in the real world* (LLM-driven situational reasoning).

Whether you're building an autonomous robot, smart security setup, home automation hub, or assistive device, AudioSense gives your application true situational awareness.

---

## 🏛️ How It Works (Architecture)

<div align="center">
  <img src="assets/architecture.png" alt="AudioSense Architecture" width="100%">
</div>

<br/>

### The Acoustic Pipeline in 4 Steps:

1. **Input Sound Ingestion**: Takes audio from any format (`.wav`, `.mp3`, `.m4a`, etc.) or continuous live microphone streams.
2. **Multi-Model Consensus**: Runs sound through **YAMNet**, **AST** (Transformer), and **PANN** (CNN14) simultaneously. Predictions are combined into calibrated consensus labels (*Barking*, *Horn*, *Engine*, *Chat*) so you never rely on a single noisy model.
3. **The Intelligent Switcher**:
   - **Human Voice Detected?** Routes straight to **Faster-Whisper** for rapid speech transcription.
   - **Ambient Sounds?** Logged to the persistent **JSON Database**, paired with **RAG**, and passed to a local **LLM** (Microsoft-Phi-4) to generate an intuitive, human-like **Context Statement** (e.g., *"Kitchen faucet running while footsteps approach"*).
4. **Actionable Output**: Clean results delivered straight to your **Display UI** or **Robot Controller** to trigger real-time actions.

---

## ⚡ Quickstart

Install it with pip:

```bash
pip install audiosense
```

Give your code ears in 4 lines of Python:

```python
from audiosense import AudioSense

# 1. Initialize engine
sense = AudioSense()

# 2. Hear what's happening
result = sense.predict("environment.wav")

print(result)
# Output: Surroundings currently exhibit sounds of Water tap running, Sink filling.
```

---

## ✨ Key Features

- **Triple-Model Ensemble** — Combines AST, PANNs (CNN14), and YAMNet in a single pass with calibrated consensus scoring.
- **Intelligent Routing (Switcher)** — Automatic VAD gating routes human speech to Whisper and environmental sound to contextual reasoning.
- **Situational Intelligence (LLM + RAG)** — Doesn't just dump raw tags; synthesizes high-level situation reports via local LLMs (Phi-4-mini, Qwen, Ollama).
- **Live Mic Loop for Robotics** — Non-blocking streaming loop with callbacks to trigger hardware reactions (e.g. halt a robot on sirens).
- **Universal Audio Converter** — Ingests `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`, `.opus`, `.webm`, and `.mp4` into clean, conditioned `.wav`.
- **Auditory Memory & History** — Built-in JSON event store to track timestamps, occurrence counts, and confidence trends over time.
- **Zero Console Clutter** — Silences noisy TensorFlow, oneDNN, and progress-bar outputs for clean, predictable returns.

---

## 🤝 Contributing

Contributions, ideas, and feature requests are super welcome! We are launching a full contribution page shortly on GitHub—in the meantime, feel free to open an issue or submit a pull request!

---

## 📄 License

Distributed under the [MIT License](LICENSE). Feel free to use, modify, and build upon it!
