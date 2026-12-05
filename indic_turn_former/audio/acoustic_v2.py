"""Acoustic onset / offset v2: noise-floor-aware energy rule.

Why v1 (indic_turn_former.audio.acoustic) is not enough: many clips, TTS included, have background
noise mixed in at roughly -30..-50 dBFS, i.e. only 25-35 dB under the speech peak. A fixed
"peak - 40 dB" threshold therefore sits *inside* the noise, every frame counts as active and
t_ac collapses onto the clip end (trail_s ~ 0) for the large majority of clips.

v2, per clip:
  1. frame_db: same 25 ms / 10 ms RMS envelope as v1 (dBFS).
  2. smooth with a centred moving average over SMOOTH_FRAMES frames (in the power domain), so a
     single loud noise frame cannot extend the offset;
  3. noise floor = FLOOR_PCT-th percentile of the smoothed envelope;
     threshold  = max(peak + REL_DB, floor + FLOOR_MARGIN_DB, FLOOR_DBFS), capped at peak - MIN_HEADROOM_DB;
  4. active runs = smoothed >= threshold; gaps shorter than BRIDGE_S are bridged; runs shorter than
     MIN_RUN_S are dropped (clicks, noise bursts); optionally, isolated short trailing runs
     (< TAIL_MAX_S, more than TAIL_GAP_S after the previous run) are pruned;
  5. t_on = first run start, t_ac = last run end (+ window length, same convention as v1).
`reliable` is False when the clip's peak-to-floor SNR is below FLOOR_MARGIN_DB + MIN_HEADROOM_DB
(the threshold had to be capped, so the offset is a guess).

Defaults were picked by a grid search (floor pct x margin x smoothing x min-run x rel_db x tail pruning)
minimising the share of clips whose t_ac is inconsistent with the forced-aligned last word.

This is still an energy rule: babble / music noise louder than floor + margin is counted as speech.
"""
import numpy as np

SAMPLE_RATE = 16000
from indic_turn_former.audio.acoustic import HOP_S, WIN_S, frame_db

REL_DB = -40.0
FLOOR_DBFS = -70.0
FLOOR_PCT = 10.0
FLOOR_MARGIN_DB = 6.0
MIN_HEADROOM_DB = 6.0
SMOOTH_FRAMES = 5          # 50 ms
BRIDGE_S = 0.15
MIN_RUN_S = 0.10
TAIL_MAX_S = 0.20
TAIL_GAP_S = 0.3


def _smooth(db: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return db
    p = 10 ** (db / 10)
    pad = k // 2
    pp = np.pad(p, (pad, k - 1 - pad), mode="edge")
    c = np.convolve(pp, np.ones(k) / k, mode="valid")
    return 10 * np.log10(np.maximum(c, 1e-20))


def _runs(mask: np.ndarray) -> list[list[int]]:
    """[start, end) frame index pairs of True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return [list(x) for x in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def active_runs(db: np.ndarray, *, rel_db=REL_DB, floor_pct=FLOOR_PCT, margin_db=FLOOR_MARGIN_DB,
                headroom_db=MIN_HEADROOM_DB, smooth=SMOOTH_FRAMES, bridge_s=BRIDGE_S, min_run_s=MIN_RUN_S,
                tail_max_s=TAIL_MAX_S, tail_gap_s=TAIL_GAP_S) -> tuple[list[list[int]], dict]:
    """Active (speech-like) runs as [start, end) frame indices on the 10 ms hop grid, plus levels."""
    s = _smooth(db, smooth)
    peak = float(s.max())
    floor = float(np.percentile(s, floor_pct))
    thr = max(peak + rel_db, floor + margin_db, FLOOR_DBFS)
    reliable = thr <= peak - headroom_db
    thr = min(thr, peak - headroom_db)
    runs = _runs(s >= thr)
    gap, minrun = int(round(bridge_s / HOP_S)), int(round(min_run_s / HOP_S))
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    kept = [r for r in merged if r[1] - r[0] >= minrun] or merged
    # trailing-burst pruning: an isolated last run (< tail_max_s long, > tail_gap_s after the previous
    # run) is a breath / click / handling noise far more often than a word
    tmax, tgap = int(round(tail_max_s / HOP_S)), int(round(tail_gap_s / HOP_S))
    while len(kept) > 1 and kept[-1][1] - kept[-1][0] < tmax and kept[-1][0] - kept[-2][1] > tgap:
        kept.pop()
    lv = {"peak_dbfs": round(peak, 2), "floor_dbfs": round(floor, 2), "thr_dbfs": round(thr, 2),
          "snr_db": round(peak - floor, 2), "reliable": bool(reliable)}
    return kept, lv


def offsets_from_db(db: np.ndarray, dur: float, **kw) -> dict:
    """kw: any active_runs() parameter."""
    kept, out = active_runs(db, **kw)
    if not kept:
        return {"t_on": None, "t_ac": None, "trail_s": dur, "n_runs": 0, **out}
    t_on = kept[0][0] * HOP_S
    t_ac = min((kept[-1][1] - 1) * HOP_S + WIN_S, dur)
    return {"t_on": round(t_on, 3), "t_ac": round(t_ac, 3), "trail_s": round(dur - t_ac, 3),
            "n_runs": len(kept), **out}


def offsets(wav: np.ndarray, sr: int = SAMPLE_RATE, **kw) -> dict:
    """t_on / t_ac in seconds (None if no active frames), plus levels, SNR and a reliability flag."""
    return offsets_from_db(frame_db(wav, sr), len(wav) / sr, **kw)
