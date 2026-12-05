"""Real-world augmentation on top of the telephony chain, applied per training clip in the loader worker.

    room echo         synthetic room impulse response: exponentially decaying noise, RT60 in `rt60` (s), direct path
                      kept; the output is level-matched to the input
    background noise  your own noise / music recordings (manifest category "noise" / "music"), a random segment (looped
                      if short) at SNR in `snr` dB below the clip's active speech power
    background talker speech recordings (manifest category "speech") at SNR in `babble_snr` dB (always quieter than the
                      main speaker)

Labels are NOT changed: VAD / end-of-turn targets describe the main speaker, so the model learns to ignore a quieter TV
or colleague. Telephony band-limiting / codecs / line noise follow (indic_turn_former.augment), so noise is band-limited like
real phone audio. Training clips only; never applied to dev / test.

Noise manifest: JSON lines {"audio_filepath": <path, absolute or relative to the manifest>, "duration": <s>,
"category": "noise" | "music" | "speech"}. Without a manifest only the room echo is applied.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def _active_power(x: np.ndarray, frame: int = 320) -> float:
    nf = len(x) // frame
    if nf < 2:
        return float(np.mean(x.astype(np.float64) ** 2) + 1e-12)
    p = (x[: nf * frame].astype(np.float64).reshape(nf, frame) ** 2).mean(1)
    return float(np.sort(p)[nf // 2:].mean() + 1e-12)       # louder half = speech


class RealAug:
    def __init__(self, manifests=(), p_rir: float = 0.2, rt60=(0.15, 0.7), p_noise: float = 0.35, snr=(5.0, 25.0),
                 p_music: float = 0.25, p_babble: float = 0.1, babble_snr=(10.0, 25.0)):
        self.p_rir, self.rt60, self.p_noise, self.snr = p_rir, tuple(rt60), p_noise, tuple(snr)
        self.p_music, self.p_babble, self.babble_snr = p_music, p_babble, tuple(babble_snr)
        self.pools = {"noise": [], "music": [], "speech": []}
        for m in manifests:
            mp = Path(m)
            for line in mp.open():
                r = json.loads(line)
                cat = r.get("category") or (r.get("meta") or {}).get("category", "noise")
                p = Path(r["audio_filepath"])
                if cat in self.pools and float(r.get("duration") or 0) >= 1.0:
                    self.pools[cat].append((str(p if p.is_absolute() else mp.parent / p), float(r["duration"])))
        self.enabled = True              # room echo needs no recordings

    def to_dict(self) -> dict:
        return {"p_rir": self.p_rir, "rt60": self.rt60, "p_noise": self.p_noise, "snr": self.snr,
                "p_music": self.p_music, "p_babble": self.p_babble, "babble_snr": self.babble_snr,
                "pool_files": {k: len(v) for k, v in self.pools.items()}}

    def _segment(self, pool: list, n: int, rng) -> np.ndarray | None:
        if not pool:
            return None
        path, dur = pool[int(rng.integers(len(pool)))]
        try:
            info = sf.info(path)
            take = min(n, info.frames)
            start = int(rng.integers(0, max(1, info.frames - take)))
            seg, sr = sf.read(path, start=start, frames=take, dtype="float32", always_2d=False)
        except Exception:
            return None
        if seg.ndim > 1:
            seg = seg.mean(axis=1)
        if sr != SR:
            import torch
            import torchaudio.functional as AF
            seg = AF.resample(torch.from_numpy(seg), sr, SR).numpy()
        if len(seg) == 0:
            return None
        return np.resize(seg, n).astype(np.float32)               # loop short recordings

    def _mix(self, x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
        pn = float(np.mean(noise.astype(np.float64) ** 2) + 1e-12)
        g = np.sqrt(_active_power(x) / (pn * 10 ** (snr_db / 10)))
        return x + (g * noise).astype(np.float32)

    def _rir(self, x: np.ndarray, rng) -> np.ndarray:
        from scipy.signal import fftconvolve
        rt60 = float(rng.uniform(*self.rt60))
        n = max(int(rt60 * SR), 64)
        t = np.arange(n) / SR
        h = rng.standard_normal(n) * np.exp(-6.908 * t / rt60)     # -60 dB at rt60
        h[0] = 1.0 / max(rt60 * 4, 1.0)                            # direct path
        h = (h / (np.sqrt(np.sum(h ** 2)) + 1e-12)).astype(np.float32)
        y = fftconvolve(x, h)[: len(x)].astype(np.float32)
        return y * np.sqrt((np.mean(x ** 2) + 1e-12) / (np.mean(y ** 2) + 1e-12))

    def apply(self, wav: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        info = {"rir": False, "noise": None, "babble": False}
        if not self.enabled or len(wav) < SR // 4:
            return wav, info
        x = wav.astype(np.float32, copy=True)
        if rng.random() < self.p_rir:
            x = self._rir(x, rng)
            info["rir"] = True
        if rng.random() < self.p_noise:
            kind = "music" if rng.random() < self.p_music else "noise"
            seg = self._segment(self.pools[kind] or self.pools["noise"], len(x), rng)
            if seg is not None:
                x = self._mix(x, seg, float(rng.uniform(*self.snr)))
                info["noise"] = kind
        if rng.random() < self.p_babble:
            seg = self._segment(self.pools["speech"], len(x), rng)
            if seg is not None:
                x = self._mix(x, seg, float(rng.uniform(*self.babble_snr)))
                info["babble"] = True
        peak = float(np.abs(x).max())
        if peak > 1.0:
            x = x / peak
        return x, info
