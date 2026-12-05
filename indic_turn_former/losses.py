"""Losses (all in fp32, outside autocast).

    L_state  BCE-with-logits of head_state on the per-frame end-of-turn target, over valid frames with end supervision
             (state_mask); frames weighted by `early_tail_weight` for the first `early_tail_frames` frames after the
             speech end (commit early) and by `pause_weight` inside real mid-turn pauses (do not commit there)
    L_tte    CORAL: sum over the 5 thresholds b of BCE(z_b, 1[tte_bin > b]), mean over frames with tte_bin >= 0
    L_ctc    CTC (blank 0, zero_infinity) over each clip's frames; clips without tokens are skipped (auxiliary)
    L_vad    BCE of head_vad on the per-frame speech label (1 / 0; -1 ignored)

total = w_state L_state + w_tte L_tte + w_ctc L_ctc + w_vad L_vad   (released model: 1.0 / 0.3 / 0.1 / 0.3)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

N_THRESH = 5


@dataclass
class LossConfig:
    w_state: float = 1.0
    w_tte: float = 0.3
    w_ctc: float = 0.1
    w_vad: float = 0.3
    early_tail_weight: float = 3.0
    early_tail_frames: int = 4
    pause_weight: float = 32.0

    def heads(self) -> tuple[str, ...]:
        return tuple(h for h, w in (("state", self.w_state), ("tte", self.w_tte), ("ctc", self.w_ctc),
                                    ("vad", self.w_vad)) if w > 0)

    def to_dict(self) -> dict:
        return asdict(self)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def state_loss(logits, target, mask, frame_weight=None):
    l = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    if frame_weight is None:
        return _masked_mean(l, mask)
    m = mask.to(l.dtype) * frame_weight.to(l.dtype)
    return (l * m).sum() / m.sum().clamp_min(1.0)


def frame_weights(batch: dict, T: int, cfg: LossConfig) -> torch.Tensor | None:
    w = None
    if cfg.early_tail_weight != 1.0 and cfg.early_tail_frames > 0:
        d = torch.arange(T, device=batch["end_frame"].device)[None] - batch["end_frame"][:, None]
        w = torch.where((d >= 0) & (d < cfg.early_tail_frames), float(cfg.early_tail_weight), 1.0)
    if cfg.pause_weight != 1.0:
        pw = 1.0 + (cfg.pause_weight - 1.0) * batch["pause_mask"].float()
        w = pw if w is None else w * pw
    return w


def coral_targets(tte_bin: torch.Tensor) -> torch.Tensor:
    return (tte_bin[..., None] > torch.arange(N_THRESH, device=tte_bin.device)).float()


def tte_loss(logits, tte_bin, frame_mask):
    m = frame_mask & (tte_bin >= 0)
    l = F.binary_cross_entropy_with_logits(logits.float(), coral_targets(tte_bin), reduction="none").sum(-1)
    return _masked_mean(l, m)


def ctc_loss(logits, n_frames, tokens, tok_lens, valid):
    valid = valid & (tok_lens > 0)
    if not bool(valid.any()):
        return logits.float().sum() * 0.0
    lp = F.log_softmax(logits[valid].float(), dim=-1).transpose(0, 1)
    return F.ctc_loss(lp, tokens[valid], n_frames[valid], tok_lens[valid], blank=0, reduction="mean",
                      zero_infinity=True)


def vad_loss(logits, target, frame_mask):
    m = frame_mask & (target >= 0)
    l = F.binary_cross_entropy_with_logits(logits.float(), target.clamp_min(0).float(), reduction="none")
    return _masked_mean(l, m)


def compute(out: dict, batch: dict, cfg: LossConfig) -> tuple[torch.Tensor, dict]:
    fm = batch["frame_mask"]
    T = fm.shape[1]
    assert out["state"].shape[1] == T, f"model frames {out['state'].shape[1]} != target frames {T}"
    total = torch.zeros((), device=fm.device)
    parts = {}
    if cfg.w_state > 0:
        parts["state"] = state_loss(out["state"], batch["stop"], fm & batch["state_mask"], frame_weights(batch, T, cfg))
        total = total + cfg.w_state * parts["state"]
    if cfg.w_tte > 0:
        parts["tte"] = tte_loss(out["tte"], batch["tte_bin"], fm)
        total = total + cfg.w_tte * parts["tte"]
    if cfg.w_ctc > 0 and "ctc" in out:
        parts["ctc"] = ctc_loss(out["ctc"], batch["n_frames"], batch["ctc_tokens"], batch["ctc_lens"], batch["ctc_valid"])
        total = total + cfg.w_ctc * parts["ctc"]
    if cfg.w_vad > 0 and "vad" in out:
        parts["vad"] = vad_loss(out["vad"], batch["vad"], fm)
        total = total + cfg.w_vad * parts["vad"]
    return total, {k: v.detach() for k, v in parts.items()}
