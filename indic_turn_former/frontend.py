"""Causal log-mel front end + x8 causal conv subsampling (16 kHz audio -> one encoder frame per 80 ms).

Frame count. For n samples the model emits

    enc_frames(n):  M = n // 160 mel frames, then 3x  L -> L // 2 + 1

Mel frames: 25 ms Hann window, 10 ms hop, 512-point FFT, 80 Slaney mel bins, pre-emphasis 0.97, log(x + 2^-24).
Mel frame m covers samples [160 m - 200, 160 m + 200) with zeros before sample 0. Computing M = n // 160 frames needs
at most 40 samples past the end (right zero pad of 40, offline only).

Subsampling (causal): conv2d k3 s2 -> ReLU -> [depthwise k3 s2 + pointwise -> ReLU] x 2 -> Linear(C * 10, d). In
time every level pads 2 zeros on the left and 1 on the right, so L -> L // 2 + 1 and output j reads inputs
[2 j - 2, 2 j]. Encoder frame j therefore reads mel frames <= 8 j, i.e. samples < 1280 j + 200:

    receptive field of frame j = samples [0, 1280 j + 200)      (0.08 j + 0.0125 s; no lookahead)

A frame is EXACT (independent of anything after it, == the streaming output) iff 1280 j + 200 <= n; floor(n / 1280)
frames are always exact. Streaming emits encoder frame j once samples [0, 1280 j + 200) have arrived.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

SR = 16_000
HOP = 160
WIN = 400
NFFT = 512
N_MELS = 80
PREEMPH = 0.97
HALF = WIN // 2              # mel frame m = samples [160 m - 200, 160 m + 200)
RIGHT_PAD = 40               # max samples needed past n for n // 160 mel frames
SAMPLES_PER_FRAME = 1280     # 80 ms encoder frame
FRAME_S = SAMPLES_PER_FRAME / SR
LOG_GUARD = 2.0 ** -24
RF_EXTRA = HALF              # encoder frame j reads samples < 1280 j + RF_EXTRA


def enc_frames(n):
    """Encoder frames for n samples (int or LongTensor)."""
    x = n // HOP
    for _ in range(3):
        x = x // 2 + 1
    return x


def exact_frames(n: int) -> int:
    """Frames whose receptive field lies inside [0, n): j with 1280 j + 200 <= n."""
    return 0 if n < RF_EXTRA else min(enc_frames(n), (n - RF_EXTRA) // SAMPLES_PER_FRAME + 1)


def exact_frames_t(n: torch.Tensor) -> torch.Tensor:
    """Vectorised exact_frames for a LongTensor of sample counts."""
    ex = torch.div(n - RF_EXTRA, SAMPLES_PER_FRAME, rounding_mode="floor") + 1
    return torch.minimum(enc_frames(n), ex.clamp_min(0))


def samples_for_frames(k: int) -> int:
    """The largest sample count with exactly k encoder frames (its last frame reads real audio only)."""
    return SAMPLES_PER_FRAME * int(k) - 961


class LogMel(nn.Module):
    """Causal-window log-mel with fixed (buffer) per-bin normalisation."""

    def __init__(self, n_mels: int = N_MELS):
        super().__init__()
        self.register_buffer("window", torch.hann_window(WIN, periodic=False), persistent=False)
        fb = torchaudio.functional.melscale_fbanks(NFFT // 2 + 1, 0.0, SR / 2, n_mels, SR, norm="slaney",
                                                   mel_scale="slaney")
        self.register_buffer("fb", fb, persistent=False)
        self.register_buffer("mean", torch.zeros(n_mels))
        self.register_buffer("std", torch.ones(n_mels))

    def frames(self, y: torch.Tensor, n_frames: int, normalize: bool = True) -> torch.Tensor:
        """y: pre-emphasised samples [B, L] with mel frame i = y[:, 160 i : 160 i + 400] -> [B, n_frames, 80]."""
        if n_frames <= 0:
            return y.new_zeros(y.shape[0], 0, self.fb.shape[1])
        fr = y.unfold(-1, WIN, HOP)[:, :n_frames] * self.window
        spec = torch.fft.rfft(fr, n=NFFT).abs().pow(2)
        mel = torch.log(spec @ self.fb + LOG_GUARD)
        return (mel - self.mean) / self.std if normalize else mel

    @staticmethod
    def preemph(x: torch.Tensor) -> torch.Tensor:
        return x[:, 1:] - PREEMPH * x[:, :-1]

    def forward(self, wav: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """wav [B, S] (zero right-padded per item) -> [B, S // 160, 80]."""
        with torch.autocast(device_type=wav.device.type, enabled=False):
            wav = wav.float()
            xp = F.pad(wav, (HALF + 1, RIGHT_PAD))          # 1 extra left zero = x[-1] for pre-emphasis
            return self.frames(self.preemph(xp), wav.shape[1] // HOP, normalize)


class CausalSubsampling(nn.Module):
    """x8 in time (causal, L -> L // 2 + 1 three times), x8 in frequency (80 -> 10), then Linear -> d."""

    def __init__(self, n_mels: int = N_MELS, channels: int = 128, d_model: int = 176):
        super().__init__()
        c = channels
        self.conv1 = nn.Conv2d(1, c, 3, stride=2, padding=(0, 1))
        self.dw2 = nn.Conv2d(c, c, 3, stride=2, padding=(0, 1), groups=c)
        self.pw2 = nn.Conv2d(c, c, 1)
        self.dw3 = nn.Conv2d(c, c, 3, stride=2, padding=(0, 1), groups=c)
        self.pw3 = nn.Conv2d(c, c, 1)
        f = n_mels
        for _ in range(3):
            f = (f + 2 - 3) // 2 + 1
        self.out = nn.Linear(c * f, d_model)

    def _level(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if i == 0:
            return F.relu(self.conv1(x))
        if i == 1:
            return F.relu(self.pw2(self.dw2(x)))
        return F.relu(self.pw3(self.dw3(x)))

    def _proj(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [B, M, 80] -> [B, enc_frames, d]."""
        x = mel[:, None]
        for i in range(3):
            x = self._level(i, F.pad(x, (0, 0, 2, 1)))
        return self._proj(x)

    def init_cache(self, batch: int, n_mels: int, device, dtype=torch.float32) -> list[torch.Tensor]:
        """Per level the pending input frames; initially the 2 left zero pads."""
        c = self.conv1.out_channels
        f1 = (n_mels + 2 - 3) // 2 + 1
        f2 = (f1 + 2 - 3) // 2 + 1
        return [torch.zeros(batch, 1, 2, n_mels, device=device, dtype=dtype),
                torch.zeros(batch, c, 2, f1, device=device, dtype=dtype),
                torch.zeros(batch, c, 2, f2, device=device, dtype=dtype)]

    def stream(self, mel: torch.Tensor, cache: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """mel [B, m, 80] new mel frames -> (new encoder frames [B, C, d], new cache)."""
        x = mel[:, None]
        new_cache = []
        for i, c in enumerate(cache):
            x = torch.cat([c, x], dim=2)
            n_out = (x.shape[2] - 1) // 2
            new_cache.append(x[:, :, 2 * n_out:])
            x = self._level(i, x[:, :, :2 * n_out + 1])
        return self._proj(x), new_cache
