"""Dev evaluation run after every epoch (model selection only; report final numbers on a held-out test set).

Per dev set (one per source with a dev split; crop = speech end + 13 frames, about 1 s):
    auc_end     ROC AUC of P(turn end) at the crop's last frame, complete vs incomplete clips with a known end
    pause_auc   ROC AUC of P(turn end) in the 4 frames after a real turn end vs inside real mid-turn pauses
    vad_auc     frame ROC AUC of P(speech) over labelled frames
    state / tte / ctc / vad   dev losses
Selection score = mean over dev sets of mean(auc_end, pause_auc) (whichever exist): higher is better.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from indic_turn_former import losses as L


def _auc(y, p) -> float:
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def run_dev(model, loader, device, cfg: L.LossConfig, amp: bool = True) -> dict:
    model.eval()
    heads = ("state", "tte", "vad") + (("ctc",) if cfg.w_ctc > 0 and model.head_ctc is not None else ())
    sums, counts = defaultdict(float), defaultdict(float)
    last_p, last_y, pz_pos, pz_neg, vad_p, vad_y = [], [], [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            out = model(batch["wav"], batch["wav_lens"], which=heads)
        fm, nb = batch["frame_mask"], batch["frame_mask"].shape[0]
        sm = fm & batch["state_mask"]
        sums["state"] += float(L.state_loss(out["state"], batch["stop"], sm)) * float(sm.sum())
        counts["state"] += float(sm.sum())
        tm = fm & (batch["tte_bin"] >= 0)
        if bool(tm.any()):
            sums["tte"] += float(L.tte_loss(out["tte"], batch["tte_bin"], fm)) * float(tm.sum())
            counts["tte"] += float(tm.sum())
        if "ctc" in out:
            v = batch["ctc_valid"] & (batch["ctc_lens"] > 0)
            if bool(v.any()):
                sums["ctc"] += float(L.ctc_loss(out["ctc"], batch["n_frames"], batch["ctc_tokens"], batch["ctc_lens"],
                                                v)) * int(v.sum())
                counts["ctc"] += int(v.sum())
        p = torch.sigmoid(out["state"].float())
        idx = (batch["n_frames"] - 1).clamp_min(0)
        known = batch["end_known"].cpu().numpy()
        last_p += p[torch.arange(nb, device=p.device), idx].cpu().numpy()[known].tolist()
        last_y += batch["endpoint"].cpu().numpy()[known].tolist()
        if bool(batch["pause_mask"].any()):
            pz_neg.append(p[batch["pause_mask"] & fm].cpu().numpy())
            d = torch.arange(p.shape[1], device=p.device)[None] - batch["end_frame"][:, None]
            pos = (d >= 0) & (d < 4) & fm & (batch["endpoint"] & batch["end_known"])[:, None]
            pz_pos.append(p[pos].cpu().numpy())
        if "vad" in out:
            vm = fm & (batch["vad"] >= 0)
            if bool(vm.any()):
                sums["vad"] += float(L.vad_loss(out["vad"], batch["vad"], fm)) * float(vm.sum())
                counts["vad"] += float(vm.sum())
                vad_p.append(torch.sigmoid(out["vad"].float())[vm].cpu().numpy())
                vad_y.append(batch["vad"][vm].cpu().numpy() > 0.5)
    model.train()
    m = {k: sums[k] / counts[k] for k in sums if counts[k]}
    m["auc_end"] = _auc(last_y, last_p) if last_y else float("nan")
    if pz_pos and pz_neg:
        pp, pn = np.concatenate(pz_pos), np.concatenate(pz_neg)
        if len(pp) and len(pn):
            m["pause_auc"] = _auc(np.r_[np.ones(len(pp), bool), np.zeros(len(pn), bool)], np.r_[pp, pn])
    if vad_p:
        vp, vy = np.concatenate(vad_p), np.concatenate(vad_y)
        m["vad_auc"] = _auc(vy, vp)
    return m


def selection_score(results: dict) -> float:
    per_set = [np.nanmean([r.get("auc_end", np.nan), r.get("pause_auc", np.nan)]) for r in results.values()
               if not (np.isnan(r.get("auc_end", np.nan)) and np.isnan(r.get("pause_auc", np.nan)))]
    return float(np.mean(per_set)) if per_set else float("nan")
