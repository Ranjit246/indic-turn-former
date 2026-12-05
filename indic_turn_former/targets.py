"""Per-frame training targets on the 12.5 Hz grid of an END-NORMALIZED clip (indic_turn_former.audio.endnorm).

Frame f covers [0.08 f, 0.08 (f + 1)) s and is decided after consuming it. With t_end = the speech end on the
normalized timeline and e = ceil(t_end / 0.08) (the first frame that starts at or after the speech end):

    stop[f]       = 1 for f >= e on complete clips (the turn is over), else 0 (still talking / turn continues)
    tail_mask[f]  = f >= e                       (frames where the end-of-turn decision is due)
    tte_bin[f]    = complete clips only: ordinal bin of (t_end - 0.08 (f + 1)) with edges 80 / 160 / 320 / 640 /
                    1280 ms -> 0..5 (0 = < 80 ms, also every frame after the end); -1 (masked) otherwise
    state_mask[f] = False after the speech end of clips whose end is not a known turn boundary (label 'unknown'):
                    no end-of-turn supervision there (VAD and CTC still train on them)
    pause[f]      = inside a real mid-turn pause (an inter-word gap >= 0.2 s, from 0.1 s into the gap until the next
                    word starts, before the speech end): the speaker is silent and will continue. These frames get a
                    large weight in the end-of-turn loss (--pause-weight). Needs word timings.
    vad[f]        = 1 speech / 0 silence / -1 unknown for the 80 ms window the frame has just heard
                    (samples [1280 f + 200 - 1280, 1280 f + 200)):
                      with word timings  1 if >= 40 ms of the window lies in a word interval (gaps < 0.1 s merged);
                                         0 if no word within 20 ms AND an independent VAD agrees (max prob < 0.35):
                                         transcripts miss fillers, laughs and crosstalk, which must never be taught as
                                         silence;
                      without timings    the independent VAD alone (1 if min prob > 0.85, 0 if max prob < 0.35).
"""
from __future__ import annotations

import math

import numpy as np

FRAME_S, FRAME_N, READ_AHEAD, SR = 0.08, 1280, 200, 16000
TTE_EDGES_S = (0.08, 0.16, 0.32, 0.64, 1.28)
PAUSE_MIN_S, PAUSE_LEAD_S = 0.2, 0.1
MERGE_GAP_S, MIN_SPEECH_S, GUARD_S = 0.10, 0.04, 0.02
VAD_SIL, VAD_SPEECH = 0.35, 0.85
VAD_CHUNK = 512                       # independent VAD hop (32 ms)


def end_frame(t_end: float, n: int) -> int:
    return min(max(math.ceil(t_end / FRAME_S - 1e-9), 0), n)


def clip_targets(n: int, t_end: float, label: str) -> dict:
    """n frames, speech end t_end (s, normalized timeline), label complete | incomplete | unknown -> per-frame arrays."""
    assert label in ("complete", "incomplete", "unknown"), label
    f = np.arange(n)
    e = end_frame(t_end, n)
    tail = f >= e
    complete = label == "complete"
    stop = (tail & complete).astype(np.int8)
    if complete:
        tte = np.searchsorted(np.array(TTE_EDGES_S), t_end - FRAME_S * (f + 1), side="right").astype(np.int8)
        tte[tail] = 0
    else:
        tte = np.full(n, -1, np.int8)
    state_mask = np.ones(n, bool)
    if label == "unknown":
        state_mask[e:] = False
    return {"end_frame": e, "stop": stop, "tail_mask": tail, "tte_bin": tte, "state_mask": state_mask}


def pause_frames(n: int, e: int, words, shift: float) -> np.ndarray:
    """words: [[word, start, end], ...] on the RAW clip timeline (None times = unaligned); shift = normalized - raw."""
    out = np.zeros(n, bool)
    if not words:
        return out
    for a, b in zip(words[:-1], words[1:]):
        if a[2] is None or b[1] is None:
            continue
        g0, g1 = a[2] + shift, b[1] + shift
        if g1 - g0 >= PAUSE_MIN_S:
            f0, f1 = int(np.ceil((g0 + PAUSE_LEAD_S) / FRAME_S)), int(np.floor(g1 / FRAME_S))
            if f1 > f0:
                out[f0:min(f1, e, n)] = True
    return out


def vad_labels(n: int, words, shift: float, probs: np.ndarray | None) -> np.ndarray:
    """n frames -> int8 labels. words as in pause_frames (or None); probs: independent VAD speech probability per
    512-sample chunk of the NORMALIZED clip (or None: speech-only labels from words, silence never asserted)."""
    hi = (np.arange(n) * FRAME_N + READ_AHEAD) / SR
    lo = hi - FRAME_N / SR
    if probs is not None and len(probs):
        c0 = np.clip(np.floor(lo * SR / VAD_CHUNK).astype(int), 0, len(probs) - 1)
        c1 = np.clip(np.ceil(hi * SR / VAD_CHUNK).astype(int), 1, len(probs))
        pmax = np.array([probs[a:b].max() if b > a else probs[a] for a, b in zip(c0, c1)])
        pmin = np.array([probs[a:b].min() if b > a else probs[a] for a, b in zip(c0, c1)])
    else:
        pmax, pmin = np.ones(n), np.zeros(n)          # no independent VAD: never assert silence
    out = np.full(n, -1, np.int8)
    timed = [w for w in (words or []) if w[1] is not None and w[2] is not None]
    if not timed:
        if probs is not None and len(probs):
            out[pmin > VAD_SPEECH] = 1
            out[pmax < VAD_SIL] = 0
        return out
    iv = []
    for w in timed:
        s, e = w[1] + shift, w[2] + shift
        if iv and s - iv[-1][1] < MERGE_GAP_S:
            iv[-1][1] = max(iv[-1][1], e)
        else:
            iv.append([s, e])
    ov = np.zeros(n)
    near = np.zeros(n, bool)
    for s, e in iv:
        ov += np.clip(np.minimum(hi, e) - np.maximum(lo, s), 0, None)
        near |= (hi > s - GUARD_S) & (lo < e + GUARD_S)
    out[ov >= MIN_SPEECH_S] = 1
    out[(~near) & (pmax < VAD_SIL)] = 0
    return out


class SileroProbs:
    """Optional independent VAD (pip install silero-vad onnxruntime): speech probability per 512-sample chunk."""

    def __init__(self):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad(onnx=True)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        import torch
        self.model.reset_states()
        x = torch.from_numpy(np.asarray(wav, np.float32))
        n = -(-len(x) // VAD_CHUNK)
        x = torch.nn.functional.pad(x, (0, n * VAD_CHUNK - len(x)))
        return np.array([float(self.model(x[i * VAD_CHUNK:(i + 1) * VAD_CHUNK][None], SR)) for i in range(n)],
                        np.float32)
