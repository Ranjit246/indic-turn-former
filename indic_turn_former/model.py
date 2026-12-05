"""Streaming semantic end-of-turn model: causal log-mel -> causal conv x8 -> 6-layer causal Conformer (d 176) -> heads.

    trunk   LogMel(80) -> CausalSubsampling(x8, 128 channels) -> 6 x ConformerLayer(d 176, 4 heads, FF x4,
            depthwise kernel 9, relative-position attention over the last `left_ctx` frames, no lookahead)
    heads   head_state  176 -> 64 -> 1   logit P(turn end)                       (shipped)
            head_tte    176 -> 64 -> 5   CORAL cumulative logits P(tte_bin > b)   (shipped)
            head_vad    176 -> 64 -> 1   logit P(speech in the last 80 ms)       (shipped)
            head_ctc    176 -> V         CTC over a native-script BPE vocabulary  (training only, auxiliary)

Causality / streaming. Every component is causal: mel window and subsampling (frontend.py), relative-position
attention over keys [j - left_ctx, j] (a learned per-head bias for each distance, no absolute positions), depthwise
conv with kernel - 1 frames of left context, LayerNorm everywhere (no BatchNorm). `stream_step` consumes new samples
and emits frames whose output equals the offline forward on the same audio (tests/test_streaming.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from indic_turn_former import frontend as fe

N_TTE_BINS = 6               # time to end: <80, 80-160, 160-320, 320-640, 640-1280, >=1280 ms


@dataclass
class ModelConfig:
    n_mels: int = fe.N_MELS
    sub_channels: int = 128
    d_model: int = 176
    n_layers: int = 6
    n_heads: int = 4
    ff_mult: float = 4.0
    conv_kernel: int = 9
    left_ctx: int = 160          # attention keys [j - left_ctx, j] (160 frames = 12.8 s)
    dropout: float = 0.1
    head_hidden: int = 64
    ctc_vocab: int = 0           # 0 = no CTC head (inference); the training vocabulary size otherwise
    vad_head: bool = True

    @property
    def ff_dim(self) -> int:
        return int(round(self.d_model * self.ff_mult))

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class FeedForward(nn.Module):
    def __init__(self, d: int, h: int, p: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, d),
                                 nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


class RelBiasAttention(nn.Module):
    """Causal MHSA with a learned per-head bias for key distance 0..L (keys further back are masked)."""

    def __init__(self, d: int, heads: int, left_ctx: int, p: float):
        super().__init__()
        self.h, self.dh, self.L, self.p = heads, d // heads, left_ctx, p
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(heads, left_ctx + 1))
        self.drop = nn.Dropout(p)

    def _qkv(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return q, k, v                                   # [B, H, T, dh]

    def _bias(self, dist: torch.Tensor, valid: torch.Tensor, dtype) -> torch.Tensor:
        """dist [Tq, Tk] query pos - key pos; valid [Tq, Tk] bool -> additive mask [H, Tq, Tk]."""
        ok = valid & (dist >= 0) & (dist <= self.L)
        b = self.rel_bias[:, dist.clamp(0, self.L)]
        return b.masked_fill(~ok, float("-inf")).to(dtype)

    def _attend(self, q, k, v, bias):
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None], dropout_p=self.p if self.training else 0.0)
        b, h, t, dh = o.shape
        return self.drop(self.out(o.transpose(1, 2).reshape(b, t, h * dh)))

    def forward(self, x):
        q, k, v = self._qkv(x)
        t = x.shape[1]
        pos = torch.arange(t, device=x.device)
        dist = pos[:, None] - pos[None, :]
        return self._attend(q, k, v, self._bias(dist, torch.ones_like(dist, dtype=torch.bool), q.dtype))

    def stream(self, x, kc, vc, n_valid: int):
        """x [B, C, d] new frames; kc / vc [B, H, L, dh] keys / values of the previous L frames (oldest first),
        of which the last n_valid are real. Returns (out, kc', vc')."""
        q, k, v = self._qkv(x)
        c, L = x.shape[1], self.L
        ka, va = torch.cat([kc, k], dim=2), torch.cat([vc, v], dim=2)
        qi = torch.arange(c, device=x.device)[:, None]
        kj = torch.arange(L + c, device=x.device)[None, :]
        dist = qi + L - kj
        valid = kj >= (L - n_valid)
        out = self._attend(q, ka, va, self._bias(dist, valid.expand(c, -1), q.dtype))
        return out, ka[:, :, -L:], va[:, :, -L:]


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, p: float):
        super().__init__()
        self.k = kernel
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, kernel, groups=d)
        self.norm2 = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def _pre(self, x):
        return F.glu(self.pw1(self.norm(x)), dim=-1)

    def _post(self, y):
        return self.drop(self.pw2(F.silu(self.norm2(y))))

    def forward(self, x):
        g = self._pre(x).transpose(1, 2)
        y = self.dw(F.pad(g, (self.k - 1, 0))).transpose(1, 2)
        return self._post(y)

    def stream(self, x, cache):
        """cache [B, k - 1, d] previous GLU outputs (zeros at stream start)."""
        g = torch.cat([cache, self._pre(x)], dim=1)
        y = self.dw(g.transpose(1, 2)).transpose(1, 2)
        return self._post(y), g[:, -(self.k - 1):]


class ConformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, p = cfg.d_model, cfg.dropout
        self.ff1 = FeedForward(d, cfg.ff_dim, p)
        self.att = RelBiasAttention(d, cfg.n_heads, cfg.left_ctx, p)
        self.conv = ConvModule(d, cfg.conv_kernel, p)
        self.ff2 = FeedForward(d, cfg.ff_dim, p)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x)

    def stream(self, x, st: dict, n_valid: int):
        x = x + 0.5 * self.ff1(x)
        a, st["k"], st["v"] = self.att.stream(x, st["k"], st["v"], n_valid)
        x = x + a
        c, st["conv"] = self.conv.stream(x, st["conv"])
        x = x + c
        x = x + 0.5 * self.ff2(x)
        return self.norm(x)


class CoralHead(nn.Module):
    """d -> 64 -> 1 shared projection + 5 ordered biases = cumulative logits z_b = P(tte_bin > b)."""

    def __init__(self, d: int, hidden: int, n_bins: int = N_TTE_BINS):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(d, hidden), nn.SiLU())
        self.w = nn.Linear(hidden, 1, bias=False)
        self.bias = nn.Parameter(torch.linspace(1.0, -1.0, n_bins - 1))

    def forward(self, h):
        return self.w(self.hidden(h)) + self.bias


@dataclass
class StreamState:
    xbuf: torch.Tensor            # raw samples from absolute index xbuf_start (incl. the left zero pad)
    xbuf_start: int
    mel_next: int                 # next mel frame to compute
    frames_done: int              # encoder frames emitted
    sub: list                     # subsampling caches (3 levels)
    layers: list = field(default_factory=list)   # per layer {"k", "v", "conv"}


class EndpointerModel(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        self.mel = fe.LogMel(cfg.n_mels)
        self.sub = fe.CausalSubsampling(cfg.n_mels, cfg.sub_channels, cfg.d_model)
        self.drop_in = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([ConformerLayer(cfg) for _ in range(cfg.n_layers)])
        d, hh = cfg.d_model, cfg.head_hidden
        self.head_state = nn.Sequential(nn.Linear(d, hh), nn.SiLU(), nn.Linear(hh, 1))
        self.head_tte = CoralHead(d, hh)
        self.head_vad = nn.Sequential(nn.Linear(d, hh), nn.SiLU(), nn.Linear(hh, 1)) if cfg.vad_head else None
        self.head_ctc = nn.Linear(d, cfg.ctc_vocab) if cfg.ctc_vocab else None

    # ------------------------------------------------------------------ offline
    def encode(self, wav: torch.Tensor, wav_lens: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """wav [B, S] float (zero right-padded), wav_lens [B] -> (h [B, T, d], n_frames [B]); T = enc_frames(S)."""
        x = self.drop_in(self.sub(self.mel(wav)))
        for layer in self.layers:
            x = layer(x)
        if wav_lens is None:
            wav_lens = torch.full((wav.shape[0],), wav.shape[1], device=wav.device, dtype=torch.long)
        return x, fe.enc_frames(wav_lens)

    def heads(self, h: torch.Tensor, which=("state", "tte", "vad")) -> dict:
        out = {}
        if "state" in which:
            out["state"] = self.head_state(h).squeeze(-1)
        if "tte" in which:
            out["tte"] = self.head_tte(h)
        if "vad" in which and self.head_vad is not None:
            out["vad"] = self.head_vad(h).squeeze(-1)
        if "ctc" in which and self.head_ctc is not None:
            out["ctc"] = self.head_ctc(h)
        return out

    def forward(self, wav, wav_lens=None, which=("state", "tte", "vad")):
        h, n = self.encode(wav, wav_lens)
        out = self.heads(h, which)
        out["h"], out["n_frames"] = h, n
        return out

    # ---------------------------------------------------------------- streaming
    def init_state(self, batch: int = 1, device=None, dtype=torch.float32) -> StreamState:
        device = device or next(self.parameters()).device
        c, L = self.cfg, self.cfg.left_ctx
        dh = c.d_model // c.n_heads
        layers = [{"k": torch.zeros(batch, c.n_heads, L, dh, device=device, dtype=dtype),
                   "v": torch.zeros(batch, c.n_heads, L, dh, device=device, dtype=dtype),
                   "conv": torch.zeros(batch, c.conv_kernel - 1, c.d_model, device=device, dtype=dtype)}
                  for _ in range(c.n_layers)]
        return StreamState(xbuf=torch.zeros(batch, fe.HALF + 1, device=device, dtype=torch.float32),
                           xbuf_start=-(fe.HALF + 1), mel_next=0, frames_done=0,
                           sub=self.sub.init_cache(batch, c.n_mels, device, dtype), layers=layers)

    @torch.no_grad()
    def stream_step(self, state: StreamState, samples: torch.Tensor, which=("state", "tte", "vad"),
                    n_frames: int | None = None) -> tuple[dict, StreamState]:
        """samples [B, n] -> (heads on the new frames, state). Without n_frames, n must be a multiple of 1280 and
        n / 1280 frames are emitted; with n_frames, exactly that many frames are emitted as soon as the stream holds
        every sample they read (absolute count >= 1280 (F + n_frames - 1) + 200), the rest stays buffered."""
        if n_frames is None:
            assert samples.shape[1] % fe.SAMPLES_PER_FRAME == 0 and samples.shape[1] > 0
            c = samples.shape[1] // fe.SAMPLES_PER_FRAME
        else:
            c = int(n_frames)
            assert c >= 1
        f_last = state.frames_done + c - 1
        m0, m1 = state.mel_next, 8 * f_last
        xbuf = torch.cat([state.xbuf, samples.float()], dim=1)
        a = fe.HOP * m0 - fe.HALF - 1 - state.xbuf_start
        b = fe.HOP * m1 + fe.HALF - state.xbuf_start
        assert a >= 0 and b <= xbuf.shape[1], (a, b, xbuf.shape)
        with torch.autocast(device_type=xbuf.device.type, enabled=False):
            mel = self.mel.frames(self.mel.preemph(xbuf[:, a:b]), m1 - m0 + 1)
        keep_from = fe.HOP * (m1 + 1) - fe.HALF - 1 - state.xbuf_start
        x, sub = self.sub.stream(mel, state.sub)
        assert x.shape[1] == c, (x.shape, c)
        n_valid = min(self.cfg.left_ctx, state.frames_done)
        layers = [dict(st) for st in state.layers]
        for layer, st in zip(self.layers, layers):
            x = layer.stream(x, st, n_valid)
        new = StreamState(xbuf=xbuf[:, keep_from:], xbuf_start=state.xbuf_start + keep_from, mel_next=m1 + 1,
                          frames_done=state.frames_done + c, sub=sub, layers=layers)
        out = self.heads(x, which)
        out["h"] = x
        return out, new

    def param_count(self, shipped_only: bool = True) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not (shipped_only and n.startswith("head_ctc")))


def coral_probs(z: torch.Tensor) -> torch.Tensor:
    """Cumulative logits [.., 5] -> bin probabilities [.., 6] (P(>b) made monotone by a running min)."""
    gt = torch.cummin(torch.sigmoid(z.float()), dim=-1).values
    one, zero = torch.ones_like(gt[..., :1]), torch.zeros_like(gt[..., :1])
    return (torch.cat([one, gt], dim=-1) - torch.cat([gt, zero], dim=-1)).clamp_min(0)


def config_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)


def load_model(path, device="cpu") -> tuple[EndpointerModel, dict]:
    """A released / exported file or a training checkpoint -> (model in eval mode, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = EndpointerModel(ModelConfig.from_dict(ck["model_cfg"]))
    missing, unexpected = model.load_state_dict({k: v.float() if v.is_floating_point() else v
                                                 for k, v in ck["model"].items()}, strict=False)
    bad = [k for k in missing if not k.startswith("head_ctc")]
    assert not bad and not unexpected, (bad, unexpected)
    return model.to(device).eval(), ck
