"""Streaming == offline: the causal model must give the same per-frame outputs whether it sees a whole clip at once
or the same audio in small chunks (any chunk size), and the Endpointer must emit one event per 80 ms frame.

    python -m pytest tests/test_streaming.py -q        (or: python tests/test_streaming.py [model file])
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_turn_former import frontend as fe  # noqa: E402
from indic_turn_former.model import EndpointerModel, ModelConfig, load_model  # noqa: E402


def _model(path=None):
    if path:
        return load_model(path)[0]
    torch.manual_seed(0)
    m = EndpointerModel(ModelConfig(left_ctx=16, n_layers=2)).eval()
    return m


def check_stream_equals_offline(model, seconds: float = 6.0, chunk_frames=(1, 3, 7)) -> float:
    rng = np.random.default_rng(0)
    n_frames = int(seconds / fe.FRAME_S)
    wav = torch.from_numpy((0.1 * rng.standard_normal(n_frames * fe.SAMPLES_PER_FRAME)).astype(np.float32))[None]
    with torch.no_grad():
        off = model(wav, which=("state", "tte", "vad"))
    worst = 0.0
    for c in chunk_frames:
        st = model.init_state(1)
        outs = []
        for f0 in range(0, n_frames, c):
            k = min(c, n_frames - f0)
            o, st = model.stream_step(st, wav[:, f0 * fe.SAMPLES_PER_FRAME:(f0 + k) * fe.SAMPLES_PER_FRAME])
            outs.append(o["state"])
        s = torch.cat(outs, 1)
        exact = fe.exact_frames(wav.shape[1])
        worst = max(worst, float((s[:, :exact] - off["state"][:, :exact]).abs().max()))
    return worst


def test_stream_equals_offline():
    assert check_stream_equals_offline(_model()) < 1e-4


def test_frame_count():
    for n in (1, 959, 1280, 1281, 16000, 48123):
        assert fe.enc_frames(fe.samples_for_frames(fe.enc_frames(n))) == fe.enc_frames(n)


if __name__ == "__main__":
    m = _model(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"max |stream - offline| over P_stop logits: {check_stream_equals_offline(m):.2e}")
