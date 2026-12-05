"""Telephony augmentation (production audio is often 8 kHz phone audio; the model hears 16 kHz end-normalized clips).

Training (`augment`, applied on the fly to TRAINING audio only, with probability p per clip). Chain, in the order a
real call degrades the signal; all linear filtering is done in the frequency domain (zero-phase, one rfft / irfft
per rate, zero-padded so nothing wraps around):

    gain            U(gain_db) dB                                                       (talker level / AGC)
    handset EQ      p_eq: low shelf (corner U(150, 400) Hz) + high shelf (U(2, 3.5) kHz), U(-eq_db, eq_db) dB each
    line noise      p_noise: white | pink | mains hum (50/60 Hz + odd harmonics + white), SNR U(snr_db) dB relative
                    to the clip's active level (louder half of 20 ms frames); added after the EQ, before the channel
    channel band    p_highpass: 2nd-order high-pass magnitude at U(hp_hz); p_lowpass: low-pass at U(lp_hz)
                    (the 300-3400 Hz telephone band), always the anti-alias low-pass (raised cosine 3.8 -> 4.0 kHz)
    down to 8 kHz   keep every 2nd sample of the band-limited signal
    saturate        clamp to [-1, 1]
    G.711 mu-law    p_mulaw: 8-bit mu-law encode -> decode (torchaudio.functional.mu_law_encoding / _decoding)
    packet loss     p_loss (rare): every 20 ms frame (160 samples @ 8 kHz) zeroed with prob U(loss_rate)
    up to 16 kHz    zero-stuff x2 + the same 4 kHz raised-cosine low-pass (nothing above 4 kHz), trimmed to the input
                    length; if the interpolation overshoots |y| > 1 the clip is rescaled by its peak (a clamp would put
                    energy back above 4 kHz)

Everything random comes from the numpy Generator passed in, so `augment(wav, np.random.default_rng(s))` is
deterministic given s.

Evaluation (`telephony_eval`): deterministic phone-quality copy -- 300 Hz high-pass, 3400 Hz low-pass, 8 kHz,
mu-law, back to 16 kHz. No gain, EQ, noise or loss (a clean narrow-band call).

Length is preserved exactly (the encoder frame count depends on it). The filters are zero-phase (non-causal by a few
ms of impulse response); irrelevant offline, and real phone audio arrives band-limited anyway.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.fft as sfft
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

SR, SR_TEL = 16_000, 8_000
AA_LO, AA_HI = 3800.0, 4000.0          # anti-alias / anti-image raised-cosine transition (Hz)
PAD = 2048                             # zero padding (samples) so the zero-phase filters never wrap around


@dataclass
class TelephonyConfig:
    p: float = 0.8                       # probability that a training clip is degraded at all
    gain_db: tuple = (-12.0, 6.0)
    p_eq: float = 0.5
    eq_db: float = 6.0
    p_noise: float = 0.7
    snr_db: tuple = (15.0, 40.0)
    noise_kinds: tuple = ("white", "pink", "hum")
    p_highpass: float = 0.8
    hp_hz: tuple = (200.0, 350.0)
    p_lowpass: float = 0.6
    lp_hz: tuple = (3200.0, 3700.0)
    p_mulaw: float = 0.9
    p_loss: float = 0.1
    loss_rate: tuple = (0.01, 0.05)
    loss_frame_s: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)


def _u(rng, lohi) -> float:
    return float(rng.uniform(lohi[0], lohi[1]))


def _active_power(x: np.ndarray, frame: int = 320) -> float:
    """Mean power of the louder half of 20 ms frames (~ speech level; the end-normalized pads are quiet)."""
    n = len(x) // frame
    if n < 2:
        return float(np.mean(x.astype(np.float64) ** 2)) + 1e-12
    p = np.mean(x[:n * frame].astype(np.float64).reshape(n, frame) ** 2, axis=1)
    return float(np.mean(np.sort(p)[n // 2:])) + 1e-12


def _freqs(N: int, sr: int) -> np.ndarray:
    return np.fft.rfftfreq(N, 1 / sr).astype(np.float32)


def _raised_cos_lp(f: np.ndarray, lo: float = AA_LO, hi: float = AA_HI) -> np.ndarray:
    g = np.ones_like(f)
    mid = (f > lo) & (f < hi)
    g[mid] = 0.5 * (1 + np.cos(np.pi * (f[mid] - lo) / (hi - lo)))
    g[f >= hi] = 0.0
    return g


def _hp(f, fc):
    with np.errstate(divide="ignore", over="ignore"):
        return 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-9)) ** 4)


def _lp(f, fc):
    return 1.0 / np.sqrt(1.0 + (f / fc) ** 4)


def _shelves(f, gain_low_db, f_low, gain_high_db, f_high):
    low = 1.0 / (1.0 + (f / f_low) ** 2)
    r = (f / f_high) ** 2
    return 10 ** ((gain_low_db * low + gain_high_db * r / (1.0 + r)) / 20)


def _noise_spectrum(kind: str, n: int, N: int, f: np.ndarray, rng) -> np.ndarray:
    """rfft (length N) of unit-RMS noise occupying the first n samples."""
    if kind == "hum":
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        t = np.arange(n) / SR
        y = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi)) / h for h in (1, 3, 5, 7))
        y = y + 0.3 * rng.standard_normal(n)
        y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12)
        return sfft.rfft(y.astype(np.float32), N, workers=1)
    # white / pink drawn directly in the frequency domain (unit time-domain variance over N samples), then
    # restricted to the first n samples by the caller's trim -- the level is what matters.
    k = len(f)
    spec = (rng.standard_normal(k, dtype=np.float32) + 1j * rng.standard_normal(k, dtype=np.float32)
            ).astype(np.complex64) * np.float32(np.sqrt(N / 2))
    spec[0] = spec[0].real * np.sqrt(2)
    if N % 2 == 0:
        spec[-1] = spec[-1].real * np.sqrt(2)
    if kind == "pink":
        shape = 1.0 / np.sqrt(np.maximum(f, 20.0))
        spec = spec * (shape / np.sqrt(np.mean(shape ** 2))).astype(np.float32)
    return spec


def _mulaw(x: torch.Tensor) -> torch.Tensor:
    return AF.mu_law_decoding(AF.mu_law_encoding(x.clamp(-1, 1), 256), 256)


def _to_8k(x: np.ndarray, gain_fn=None, add_spec=None, post_fn=None) -> np.ndarray:
    """x [n] @16k -> ((X gain_fn + add_spec) post_fn anti-alias) @8k, length ceil(n / 2). One rfft / irfft pair."""
    n = len(x)
    N = sfft.next_fast_len(n + PAD, real=True)
    X = sfft.rfft(np.asarray(x, np.float32), N, workers=1)
    f = _freqs(N, SR)
    if gain_fn is not None:
        X = X * gain_fn(f)
    if add_spec is not None:
        X = X + add_spec(N, f)
    g = _raised_cos_lp(f)
    if post_fn is not None:
        g = g * post_fn(f)
    return sfft.irfft(X * g, N, workers=1)[:n][::2]


def _to_16k(y8: np.ndarray, n: int) -> np.ndarray:
    z = np.zeros(2 * len(y8), np.float32)
    z[::2] = 2.0 * y8
    N = sfft.next_fast_len(len(z) + PAD, real=True)
    f = _freqs(N, SR)
    y = sfft.irfft(sfft.rfft(z, N, workers=1) * _raised_cos_lp(f), N, workers=1)[:n]
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    peak = float(np.abs(y).max()) if n else 0.0
    if peak > 1.0:                      # interpolation overshoot of a saturated 8 kHz signal: rescale, do not clip
        y = y / peak
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def augment(wav: np.ndarray, rng: np.random.Generator, cfg: TelephonyConfig | None = None,
            force: bool = False) -> tuple[np.ndarray, dict]:
    """One training draw. Returns (wav' float32 in [-1, 1], same length; info dict of what was applied)."""
    cfg = cfg or TelephonyConfig()
    n = len(wav)
    if n == 0 or (not force and rng.random() >= cfg.p):
        return wav, {"applied": False}
    info = {"applied": True}
    g = _u(rng, cfg.gain_db)
    x = np.asarray(wav, dtype=np.float32) * np.float32(10 ** (g / 20))
    info["gain_db"] = g
    filt = []
    if rng.random() < cfg.p_eq:
        gb, gt = _u(rng, (-cfg.eq_db, cfg.eq_db)), _u(rng, (-cfg.eq_db, cfg.eq_db))
        fb, ft = _u(rng, (150.0, 400.0)), _u(rng, (2000.0, 3500.0))
        eq = (gb, fb, gt, ft)
        info["eq_db"] = (round(gb, 2), round(gt, 2))
    else:
        eq = None
    noise = None
    if rng.random() < cfg.p_noise:
        kind = cfg.noise_kinds[int(rng.integers(len(cfg.noise_kinds)))]
        snr = _u(rng, cfg.snr_db)
        scale = np.sqrt(_active_power(x) / 10 ** (snr / 10))
        noise = (kind, scale)
        info["noise"], info["snr_db"] = kind, snr
    if rng.random() < cfg.p_highpass:
        filt.append(("hp", _u(rng, cfg.hp_hz)))
    if rng.random() < cfg.p_lowpass:
        filt.append(("lp", _u(rng, cfg.lp_hz)))
    info.update({k: v for k, v in filt})

    def speech_gain(f):
        return _shelves(f, *eq) if eq is not None else 1.0

    def band(f):
        b = np.ones_like(f)
        for k, fc in filt:
            b = b * (_hp(f, fc) if k == "hp" else _lp(f, fc))
        return b

    def add(N, f):
        if noise is None:
            return 0.0
        return _noise_spectrum(noise[0], n, N, f, rng) * np.float32(noise[1])

    # speech gets the handset EQ, then line noise is added, then the channel band (speech + noise alike) and the
    # anti-alias low-pass -- all linear, so one spectrum multiply-add before decimation (the band lies below 4 kHz)
    y8 = _to_8k(x, speech_gain if eq is not None else None, add_spec=add if noise is not None else None,
                post_fn=band if filt else None)
    y8 = torch.from_numpy(np.clip(y8, -1.0, 1.0))
    if rng.random() < cfg.p_mulaw:
        y8 = _mulaw(y8)
        info["mulaw"] = True
    y8 = y8.numpy()
    if rng.random() < cfg.p_loss:
        fl = int(round(cfg.loss_frame_s * SR_TEL))
        nf = -(-len(y8) // fl)
        rate = _u(rng, cfg.loss_rate)
        drop = np.flatnonzero(rng.random(nf) < rate)
        y8 = y8.copy()
        for fr in drop:
            y8[fr * fl:(fr + 1) * fl] = 0.0
        info["lost_frames"] = int(len(drop))
    return _to_16k(y8, n), info


def telephony_eval(wav: np.ndarray) -> np.ndarray:
    """Deterministic phone-quality copy: 300-3400 Hz, 8 kHz, mu-law, back to 16 kHz (same length, [-1, 1])."""
    n = len(wav)
    if n == 0:
        return wav
    y8 = _to_8k(np.asarray(wav, dtype=np.float32), post_fn=lambda f: _hp(f, 300.0) * _lp(f, 3400.0))
    y8 = _mulaw(torch.from_numpy(np.clip(y8, -1.0, 1.0))).numpy()
    return _to_16k(y8, n)


def extend_tail(item: dict, rng: np.random.Generator, p: float, max_frames: int, min_src_frames: int = 7) -> dict:
    """Tail extension: with prob p, lengthen the post-speech silence by E ~ U{1..max_frames} frames, looping the clip's
    own end-normalized noise (audio after end_frame + 1). Teaches the model that 2-3 s of silence means what 1 s means
    (the training tail is otherwise <= 1.5 s, and the decision drifts beyond it). The decision targets are held
    (stop, tail_mask, tte). The new length is 1280 k' - 961 samples, which yields exactly k' encoder frames."""
    k, e = int(item["n_frames"]), int(item["end_frame"])
    if p <= 0 or max_frames <= 0 or k - e < min_src_frames or rng.random() >= p:
        return item
    E = int(rng.integers(1, max_frames + 1))
    k2 = k + E
    new_len = 1280 * k2 - 961
    wav = item["wav"]
    src = wav[(e + 1) * 1280:]
    src = np.roll(src, int(rng.integers(len(src))))
    item["wav"] = np.concatenate([wav, np.resize(src, new_len - len(wav))]).astype(np.float32)
    for key in ("stop", "tte_bin"):
        a = item[key]
        item[key] = np.concatenate([a, np.full(E, a[-1], dtype=a.dtype)])
    item["tail_mask"] = np.concatenate([item["tail_mask"], np.ones(E, dtype=item["tail_mask"].dtype)])
    if "pause_mask" in item:
        item["pause_mask"] = np.concatenate([item["pause_mask"], np.zeros(E, dtype=bool)])
    if "state_mask" in item:             # end-unknown clips stay unsupervised in the extension
        item["state_mask"] = np.concatenate([item["state_mask"], np.full(E, bool(item["state_mask"][-1]))])
    if item.get("vad") is not None:      # the looped post-speech noise is silence
        item["vad"] = np.concatenate([item["vad"], np.zeros(E, dtype=item["vad"].dtype)])
    item.update(n_frames=k2, n_samples=new_len, tail_frames=item["tail_frames"] + E, tail_ext=E)
    return item


class WavTransformDataset(Dataset):
    """Wraps a SourceDataset (or any dataset of loader items): optional index view + a wav transform.

    mode 'train'    : item['wav'] = augment(wav, rng(seed, epoch, base index)) -- CPU DSP in the worker
    mode 'train_gpu': item['aug_params'] = draw_params(len(wav), rng(...)) -- DSP later on the GPU (augment_batch)
    mode 'eval'     : item['wav'] = telephony_eval(wav)
    mode None   : unchanged (index view only)
    """

    def __init__(self, base, mode: str | None = None, cfg: TelephonyConfig | None = None, seed: int = 0,
                 indices=None, tail_ext_p: float = 0.0, tail_ext_max_frames: int = 0, real_aug=None):
        assert mode in (None, "train", "train_gpu", "eval")
        self.base, self.mode, self.cfg, self.seed = base, mode, cfg or TelephonyConfig(), int(seed)
        self.indices = np.arange(len(base)) if indices is None else np.asarray(indices, dtype=np.int64)
        self.split = base.split
        self.epoch = 0
        self.tail_ext_p, self.tail_ext_max_frames = float(tail_ext_p), int(tail_ext_max_frames)
        self.real_aug = real_aug          # indic_turn_former.augment_real.RealAug (echo / noise / talkers)

    def __len__(self) -> int:
        return len(self.indices)

    def lengths(self) -> np.ndarray:
        return self.base.lengths()[self.indices]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.base.set_epoch(epoch)

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        item = self.base[j]
        if self.mode == "train":
            rng = np.random.default_rng([self.seed, 0x7E1, self.epoch, j])
            item["wav"], info = augment(item["wav"], rng, self.cfg)
            item["aug_applied"] = info["applied"]
        elif self.mode == "train_gpu":
            rng = np.random.default_rng([self.seed, 0x7E1, self.epoch, j])
            item = extend_tail(item, np.random.default_rng([self.seed, 0x7A1, self.epoch, j]), self.tail_ext_p,
                               self.tail_ext_max_frames)
            if self.real_aug is not None:
                item["wav"], _ = self.real_aug.apply(item["wav"], np.random.default_rng([self.seed, 0x8EA, self.epoch, j]))
            item["aug_params"] = draw_params(len(item["wav"]), rng, self.cfg)
            item["aug_applied"] = item["aug_params"]["applied"]
        elif self.mode == "eval":
            item["wav"] = telephony_eval(item["wav"])
        return item


# ------------------------------------------------------------------------------------------------------------------
# GPU path (default for training): the same chain, but split in two --
#   draw_params()   in the loader worker: every random decision (cheap, numpy, deterministic per (seed, epoch, clip))
#   augment_batch() in the training loop: the DSP for a whole padded batch on the GPU, one batched rfft/irfft pair per
#                   rate with a per-row frequency response (everything before decimation is linear, so rows can
#                   differ in EQ / noise / band).
# Differences from augment(): noise is drawn in the time domain from a torch generator seeded per clip (so it does
# not depend on the batch's FFT size); packet-loss frames are drawn up front from the clip length. Distributions and
# order of operations are otherwise identical.

def draw_params(n: int, rng: np.random.Generator, cfg: TelephonyConfig | None = None, force: bool = False) -> dict:
    cfg = cfg or TelephonyConfig()
    if n == 0 or (not force and rng.random() >= cfg.p):
        return {"applied": False}
    p = {"applied": True, "gain_db": _u(rng, cfg.gain_db), "eq": None, "noise": None, "hp": None, "lp": None,
         "mulaw": False, "drop": None}
    if rng.random() < cfg.p_eq:
        gb, gt = _u(rng, (-cfg.eq_db, cfg.eq_db)), _u(rng, (-cfg.eq_db, cfg.eq_db))
        p["eq"] = (gb, _u(rng, (150.0, 400.0)), gt, _u(rng, (2000.0, 3500.0)))
    if rng.random() < cfg.p_noise:
        kind = cfg.noise_kinds[int(rng.integers(len(cfg.noise_kinds)))]
        p["noise"] = {"kind": kind, "snr_db": _u(rng, cfg.snr_db), "seed": int(rng.integers(2 ** 62)),
                      "f0": 50.0 if rng.random() < 0.5 else 60.0, "phases": rng.uniform(0, 2 * np.pi, 4).tolist()}
    if rng.random() < cfg.p_highpass:
        p["hp"] = _u(rng, cfg.hp_hz)
    if rng.random() < cfg.p_lowpass:
        p["lp"] = _u(rng, cfg.lp_hz)
    p["mulaw"] = bool(rng.random() < cfg.p_mulaw)
    if rng.random() < cfg.p_loss:
        fl = int(round(cfg.loss_frame_s * SR_TEL))
        nf = -(-((n + 1) // 2) // fl)
        rate = _u(rng, cfg.loss_rate)
        p["drop"] = (fl, np.flatnonzero(rng.random(nf) < rate).tolist())
    return p


def _t_freqs(N: int, sr: int, device) -> torch.Tensor:
    return torch.fft.rfftfreq(N, 1 / sr, device=device)


def _t_raised_cos_lp(f: torch.Tensor) -> torch.Tensor:
    g = 0.5 * (1 + torch.cos(torch.pi * (f - AA_LO) / (AA_HI - AA_LO)))
    return torch.where(f <= AA_LO, torch.ones_like(f), torch.where(f >= AA_HI, torch.zeros_like(f), g))


def _t_active_power(x: torch.Tensor, n: int, frame: int = 320) -> torch.Tensor:
    nf = n // frame
    if nf < 2:
        return x[:n].double().pow(2).mean() + 1e-12
    pw = x[:nf * frame].double().reshape(nf, frame).pow(2).mean(1)
    return pw.sort().values[nf // 2:].mean() + 1e-12


def _t_noise(nz: dict, n: int, device) -> torch.Tensor:
    """Unit-RMS noise of length n (time domain; pink is shaped later in the frequency domain)."""
    g = torch.Generator(device=device).manual_seed(nz["seed"])
    w = torch.randn(n, generator=g, device=device, dtype=torch.float64)
    if nz["kind"] != "hum":
        return w
    t = torch.arange(n, device=device, dtype=torch.float64) / SR
    y = sum(torch.sin(2 * torch.pi * nz["f0"] * h * t + ph) / h for h, ph in zip((1, 3, 5, 7), nz["phases"]))
    y = y + 0.3 * w
    return y / (y.pow(2).mean().sqrt() + 1e-12)


@torch.no_grad()
def augment_batch(wav: torch.Tensor, lens: torch.Tensor, params: list) -> torch.Tensor:
    """wav [B, T] (any device; zero-padded beyond lens), params[i] from draw_params (None / not applied = untouched).
    Returns a new [B, T] tensor; rows that are not augmented are returned unchanged."""
    rows = [i for i, p in enumerate(params) if p is not None and p.get("applied")]
    if not rows:
        return wav
    dev, (B, T) = wav.device, wav.shape
    L = [int(lens[i]) for i in rows]
    x = wav[rows].float() * torch.tensor([10 ** (params[i]["gain_db"] / 20) for i in rows], device=dev)[:, None]
    b = len(rows)
    N = sfft.next_fast_len(T + PAD, real=True)
    f = _t_freqs(N, SR, dev)
    X = torch.fft.rfft(x, N)                                              # [b, F] complex64
    gain = torch.ones(b, f.numel(), device=dev)
    for r, i in enumerate(rows):
        eq = params[i]["eq"]
        if eq is not None:
            gl, fl, gh, fh = eq
            low = 1.0 / (1.0 + (f / fl) ** 2)
            q = (f / fh) ** 2
            gain[r] = 10 ** ((gl * low + gh * q / (1.0 + q)) / 20)
    X = X * gain
    for r, i in enumerate(rows):                                          # line noise, level vs the gained speech
        nz = params[i]["noise"]
        if nz is None:
            continue
        n = L[r]
        scale = (_t_active_power(x[r], n) / 10 ** (nz["snr_db"] / 10)).sqrt()
        S = torch.fft.rfft(_t_noise(nz, n, dev).float(), N)
        if nz["kind"] == "pink":
            shape = 1.0 / torch.sqrt(torch.clamp(f, min=20.0))
            S = S * (shape / shape.pow(2).mean().sqrt())
        X[r] = X[r] + S * scale.float()
    band = _t_raised_cos_lp(f).expand(b, -1).clone()
    for r, i in enumerate(rows):
        if params[i]["hp"] is not None:
            band[r] = band[r] / torch.sqrt(1.0 + (params[i]["hp"] / torch.clamp(f, min=1e-9)) ** 4)
        if params[i]["lp"] is not None:
            band[r] = band[r] / torch.sqrt(1.0 + (f / params[i]["lp"]) ** 4)
    y8 = torch.fft.irfft(X * band, N)[:, :T][:, ::2]                      # [b, ceil(T / 2)] @ 8 kHz
    T8 = y8.shape[1]
    keep8 = torch.arange(T8, device=dev)[None] < torch.tensor([(n + 1) // 2 for n in L], device=dev)[:, None]
    y8 = torch.where(keep8, y8.clamp(-1.0, 1.0), torch.zeros_like(y8))
    mu = [r for r, i in enumerate(rows) if params[i]["mulaw"]]
    if mu:
        y8[mu] = torch.where(keep8[mu], _mulaw(y8[mu]), torch.zeros_like(y8[mu]))
    for r, i in enumerate(rows):
        if params[i]["drop"]:
            fl, frames = params[i]["drop"]
            for fr in frames:
                y8[r, fr * fl:(fr + 1) * fl] = 0.0
    z = torch.zeros(b, 2 * T8, device=dev)
    z[:, ::2] = 2.0 * y8
    N2 = sfft.next_fast_len(2 * T8 + PAD, real=True)
    y = torch.fft.irfft(torch.fft.rfft(z, N2) * _t_raised_cos_lp(_t_freqs(N2, SR, dev)), N2)[:, :T]
    keep = torch.arange(T, device=dev)[None] < torch.tensor(L, device=dev)[:, None]
    y = torch.where(keep, y, torch.zeros_like(y))
    peak = y.abs().amax(1, keepdim=True)
    y = torch.where(peak > 1.0, y / peak, y).clamp(-1.0, 1.0)
    out = wav.clone()
    out[rows] = y.to(wav.dtype)
    return out
