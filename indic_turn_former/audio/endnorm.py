"""End normalization: remove the leading / trailing-silence shortcut at source.

Every clip -- complete and incomplete alike, nothing here may look at endpoint_bool -- is rebuilt as

    [ lead pad ][ real audio crop_start .. crop_end ][ tail pad ]
    |<------- lead_total_s ------->|<-- speech span -->|<------- tail_total_s ------->|
                                   ^ t_speech_start_norm == lead_total_s
                                                       ^ t_speech_end_norm == lead_total_s + span

speech span  = [min(v2 t_on, fa_first_start), max(v2 t_ac, fa_last_end)]  (fa_* optional; NaN/None = absent;
               v2 = indic_turn_former.audio.acoustic_v2 on the whole raw clip)
crop         = span widened by guard_s of real audio on each side, clipped to the clip
lead / tail  = synthetic pads; their lengths make the total non-speech before the span exactly lead_total_s
               and after it exactly tail_total_s (pad = total - real guard that was available).
So every normalized clip starts lead_total_s before its speech and ends tail_total_s after it. The span is
never cut, so an aligned word is never cut.

Pad statistics come from the whole raw clip (stats_region="clip"):
  quiet set    = the floor_pct (3) % of 25 ms / 10 ms frames with the lowest 50 ms-smoothed level (a low
                 percentile, so that it sits in real background even for clips with only ~5% non-speech -- with
                 10% it drifted into speech for hard-cut / tightly-trimmed clips and the pad level became
                 class-dependent);
  target level = mean power of the quiet set + level_offset_db (4 dB: the median gap between the quiet-set
                 mean and the mean power of real trailing silence, measured on 580 smoke clips with >= 0.6 s
                 of v2 trailing silence; a constant, so class-independent); the pad is gain-matched to it.
  pad_source "own"    : the clip's own non-speech audio (smoothed level < the clip's v2 threshold and
                        <= quiet-set mean + own_max_db, >= margin_s from any v2 active run, runs >= min_seg_s), cut into
                        random pieces, each scaled to the same RMS (piece_level_eq; otherwise a piece with
                        speech residue sticks out and v2 calls it speech), looped with piece_xfade_s
                        equal-power crossfades.
                        Used when >= min_own_s of such audio exists.
  pad_source "shaped" : Gaussian noise shaped to the mean power spectrum of the clip's quietest floor_pct % of
                        frames (never plain white noise).
  (stats_region="span" -- statistics from the speech span only -- was tried and rejected: a low percentile of
  speech-only audio sits inside speech, pads came out 5-10 dB above the real floor and the trail / lead of
  the normalized clip became class-dependent.)
Joints between real audio and pads are joint_xfade_s equal-power crossfades placed inside the pad's time
budget: real sample k of the crop lands at exactly lead_n + k, so the time map is exact.

Time map: t_norm = t_orig + shift_s, shift_s = lead_s - crop_start (seconds, sample-exact; lead_s = synthetic
lead pad length). Randomness is seeded by sha256(clip id): fully deterministic.
"""
import hashlib
import math

import numpy as np

SAMPLE_RATE = 16000

from indic_turn_former.audio import acoustic, acoustic_v2

CONFIG = {
    "lead_total_s": 0.5,    # non-speech before the speech span in the normalized clip
    "tail_total_s": 1.5,    # non-speech after the speech span (> the 1280 ms TTE bin)
    "guard_s": 0.08,        # real audio kept on each side of the span (when the clip has it)
    "joint_xfade_s": 0.02,  # real <-> pad crossfade (inside the guard whenever the guard exists)
    "piece_xfade_s": 0.01,  # crossfade between looped noise pieces
    "stats_region": "clip",  # "clip" (default) or "span": where the pad level / spectrum / pieces come from
    "floor_pct": 3.0,       # quiet set = this % of frames with the lowest smoothed level
    "level_offset_db": 4.0,  # target = quiet-set mean power + this (median real-trailing-silence calibration)
    "own_max_db": 9.0,      # own-noise frames: smoothed level <= quiet-set mean power + this
    "margin_s": 0.03,       # own-noise frames keep this distance from any v2 active run
    "min_seg_s": 0.03,      # shortest own-noise run that is used
    "min_own_s": 0.15,      # own noise needed to use pad_source="own"
    "min_piece_s": 0.12,    # shortest looped piece (shorter segments are used whole)
    "pad_mode": "auto",     # "auto": own noise when >= min_own_s exists, else shaped; "shaped": always shaped
    "piece_level_eq": True,  # scale every own-noise piece to the same RMS before looping
    "shape_nfft": 512,
}


def expected_enc_frames(n_samples: int) -> int:
    """Encoder frames for a clip of n_samples at 16 kHz (== indic_turn_former.frontend.enc_frames):
    mel frames = n // 160, then three causal stride-2 convs (left pad 2, right pad 1): L -> L // 2 + 1, three times."""
    x = int(n_samples) // 160
    for _ in range(3):
        x = x // 2 + 1
    return x


def clip_seed(clip_id: str) -> int:
    return int.from_bytes(hashlib.sha256(str(clip_id).encode()).digest()[:8], "little")


def _valid(x) -> bool:
    if x is None:
        return False
    try:
        return not math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def _xfade_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Equal-power (fade_out, fade_in) of length n: level-preserving for uncorrelated signals."""
    t = (np.arange(n) + 0.5) / n
    return np.cos(0.5 * np.pi * t).astype(np.float32), np.sin(0.5 * np.pi * t).astype(np.float32)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _env(wav: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    db = acoustic.frame_db(wav, sr)
    return db, acoustic_v2._smooth(db, acoustic_v2.SMOOTH_FRAMES)


def analyse(wav: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """acoustic_v2 offsets / levels of the whole raw clip (what defines the speech span)."""
    db = acoustic.frame_db(wav, sr)
    return {"off": acoustic_v2.offsets_from_db(db, len(wav) / sr)}


def pad_stats(region: np.ndarray, cfg: dict, sr: int = SAMPLE_RATE) -> dict:
    """Target level, quiet frames and own-noise segments (sample ranges into `region`)."""
    hop, win = int(acoustic.HOP_S * sr), int(acoustic.WIN_S * sr)
    db, s = _env(region, sr)
    kept, lv = acoustic_v2.active_runs(db)
    n = len(s)
    q = max(1, int(round(n * cfg["floor_pct"] / 100)))
    quiet = np.argsort(s, kind="stable")[:q]
    quiet_db = float(10 * np.log10(np.mean(10 ** (db[quiet] / 10)) + 1e-20))
    target_db = quiet_db + cfg["level_offset_db"]
    active = np.zeros(n, dtype=bool)
    m = int(round(cfg["margin_s"] / acoustic.HOP_S))
    for a, b in kept:
        active[max(0, a - m):min(n, b + m)] = True
    cand = (s < lv["thr_dbfs"]) & (s <= quiet_db + cfg["own_max_db"]) & ~active
    min_seg = int(round(cfg["min_seg_s"] / acoustic.HOP_S))
    segs = [(a * hop, min(len(region), (b - 1) * hop + win)) for a, b in _runs(cand) if b - a >= min_seg]
    return {"target_db": target_db, "quiet": quiet, "own_segs": segs,
            "own_s": sum(b - a for a, b in segs) / sr, "hop": hop}


def _own_noise(region, segs, n, rng, cfg, sr) -> np.ndarray:
    lens = np.array([b - a for a, b in segs], dtype=float)
    p = lens / lens.sum()
    xf = int(cfg["piece_xfade_s"] * sr)
    fo, fi = _xfade_curves(xf)
    min_piece = int(cfg["min_piece_s"] * sr)
    pieces, total = [], 0
    while total < n:
        a, b = segs[rng.choice(len(segs), p=p)]
        L = b - a
        pl = L if L <= min_piece else int(rng.integers(min_piece, L + 1))
        st = a + int(rng.integers(0, L - pl + 1))
        piece = region[st:st + pl].astype(np.float32)
        if cfg["piece_level_eq"]:      # every piece at the same RMS: no louder pieces for v2 to call "speech"
            rms = float(np.sqrt(np.mean(piece.astype(np.float64) ** 2)))
            if rms > 1e-8:
                piece = piece / rms
        pieces.append(piece)
        total += pl - (xf if len(pieces) > 1 and pl > 2 * xf else 0)
    out = pieces[0]
    for piece in pieces[1:]:
        if len(out) >= xf and len(piece) > 2 * xf:
            out = np.concatenate([out[:-xf], out[-xf:] * fo + piece[:xf] * fi, piece[xf:]])
        else:
            out = np.concatenate([out, piece])
    return out[:n]


def _shaped_noise(region, quiet, hop, n, rng, cfg) -> np.ndarray:
    """Unit-RMS Gaussian noise with the mean power spectrum of the quietest frames."""
    nfft = cfg["shape_nfft"]
    w = np.hanning(nfft)
    padded = np.pad(region.astype(np.float64), (0, nfft))
    frames = np.stack([padded[i * hop:i * hop + nfft] * w for i in quiet])
    psd = np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0)
    psd = np.convolve(psd, np.ones(5) / 5, mode="same") + 1e-20
    nn = max(n, 2)
    spec = np.fft.rfft(rng.standard_normal(nn))
    amp = np.sqrt(np.interp(np.linspace(0, 1, len(spec)), np.linspace(0, 1, len(psd)), psd))
    y = np.fft.irfft(spec * amp, nn)[:n]
    return (y / max(np.sqrt(np.mean(y ** 2)), 1e-20)).astype(np.float32)


def _match_power(x: np.ndarray, target_db: float) -> tuple[np.ndarray, float]:
    """Gain so that the pad's mean power equals target_db (dBFS)."""
    p = float(np.mean(x.astype(np.float64) ** 2)) if len(x) else 0.0
    if p <= 1e-20:
        return x, 1.0
    g = float(np.sqrt(10 ** (target_db / 10) / p))
    return (x * g).astype(np.float32), g


def normalize(wav: np.ndarray, clip_id: str, fa_first_start=None, fa_last_end=None,
              sr: int = SAMPLE_RATE, analysis: dict | None = None, cfg: dict | None = None
              ) -> tuple[np.ndarray, dict]:
    """Returns (normalized float32 wav, info). info: crop_start, crop_end, lead_s, tail_s, shift_s,
    duration_norm_s, n_samples_norm, pad_source, used_fa, t_speech_start_norm, t_speech_end_norm, plus
    diagnostics (span_start/end, v2_t_on/t_ac, target_dbfs, own_noise_s, pad_gain, pad_dbfs).
    `analysis` = analyse(wav) if the caller already has it; `cfg` overrides CONFIG keys."""
    cfg = {**CONFIG, **(cfg or {})}
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    dur = len(wav) / sr
    off = (analysis or analyse(wav, sr))["off"]
    rng = np.random.default_rng(clip_seed(clip_id))

    starts = [off["t_on"]] if off["t_on"] is not None else []
    ends = [off["t_ac"]] if off["t_ac"] is not None else []
    fa_ok = _valid(fa_first_start) and _valid(fa_last_end) and float(fa_last_end) > float(fa_first_start)
    if fa_ok:
        starts.append(min(max(float(fa_first_start), 0.0), dur))
        ends.append(min(max(float(fa_last_end), 0.0), dur))
    span_start = min(starts) if starts else 0.0
    span_end = max(ends) if ends else dur
    if span_end <= span_start:          # degenerate: keep the whole clip
        span_start, span_end = 0.0, dur

    ss, se = int(round(span_start * sr)), int(round(span_end * sr))
    g = int(round(cfg["guard_s"] * sr))
    cs, ce = max(0, ss - g), min(len(wav), se + g)
    real = wav[cs:ce]
    lead_n = int(round(cfg["lead_total_s"] * sr)) - (ss - cs)
    tail_n = int(round(cfg["tail_total_s"] * sr)) - (ce - se)
    xf = min(int(round(cfg["joint_xfade_s"] * sr)), len(real) // 2)

    region = wav[ss:se] if cfg["stats_region"] == "span" else wav
    if len(region) < int(acoustic.WIN_S * sr) * 4:   # tiny span: fall back to the whole clip
        region = wav
    P = pad_stats(region, cfg, sr)
    use_own = cfg["pad_mode"] == "auto" and P["own_s"] >= cfg["min_own_s"]
    need = lead_n + tail_n + 2 * xf
    if use_own:
        pad = _own_noise(region, P["own_segs"], need, rng, cfg, sr)
        pad, gain = _match_power(pad, P["target_db"])
    else:
        pad = _shaped_noise(region, P["quiet"], P["hop"], need, rng, cfg)
        pad, gain = _match_power(pad, P["target_db"])
    lead_pad, tail_pad = pad[:lead_n + xf], pad[lead_n + xf:]

    out = np.zeros(lead_n + len(real) + tail_n, dtype=np.float32)
    out[:lead_n] = lead_pad[:lead_n]
    out[lead_n:lead_n + len(real)] = real
    if xf:
        fo, fi = _xfade_curves(xf)
        out[lead_n:lead_n + xf] = lead_pad[lead_n:] * fo + real[:xf] * fi
        e = lead_n + len(real)
        out[e - xf:e] = real[-xf:] * fo + tail_pad[:xf] * fi
    out[lead_n + len(real):] = tail_pad[xf:xf + tail_n]

    def t(n_samples: int) -> float:     # sample-exact seconds (1/16000 = 0.0000625 needs 7 decimals)
        return round(n_samples / sr, 7)

    info = {
        "crop_start": t(cs), "crop_end": t(ce), "lead_s": t(lead_n), "tail_s": t(tail_n),
        "shift_s": t(lead_n - cs), "duration_norm_s": t(len(out)), "n_samples_norm": len(out),
        "pad_source": "own" if use_own else "shaped", "used_fa": bool(fa_ok),
        "t_speech_start_norm": t(ss - cs + lead_n), "t_speech_end_norm": t(se - cs + lead_n),
        "span_start": t(ss), "span_end": t(se), "v2_t_on": off["t_on"], "v2_t_ac": off["t_ac"],
        "target_dbfs": round(P["target_db"], 2), "own_noise_s": round(P["own_s"], 3), "pad_gain": round(gain, 6),
        "pad_dbfs": round(10 * np.log10(np.mean(pad.astype(np.float64) ** 2) + 1e-20), 2),
    }
    return out, info


def to_pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
