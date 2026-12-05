"""Acoustic offset t_ac: end of the last stretch of audio within REL_DB of the clip's loudest frame."""
import numpy as np

SAMPLE_RATE = 16000

WIN_S = 0.025
HOP_S = 0.010
REL_DB = -40.0          # "-40 dB envelope"
FLOOR_DBFS = -70.0      # never call anything quieter than this "speech", whatever the peak


def frame_db(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """RMS level in dBFS of 25 ms windows every 10 ms (window i starts at i * 10 ms)."""
    win, hop = int(WIN_S * sr), int(HOP_S * sr)
    if len(wav) < win:
        wav = np.pad(wav, (0, win - len(wav)))
    n = 1 + (len(wav) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(wav[idx].astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-10))


def offsets(wav: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """t_on / t_ac in seconds (None if the clip is silent), plus the levels used."""
    db = frame_db(wav, sr)
    peak = float(db.max())
    thr = max(peak + REL_DB, FLOOR_DBFS)
    active = np.flatnonzero(db >= thr)
    dur = len(wav) / sr
    if len(active) == 0:
        return {"t_on": None, "t_ac": None, "peak_dbfs": peak, "thr_dbfs": thr, "trail_s": dur}
    t_on = active[0] * HOP_S
    t_ac = min(active[-1] * HOP_S + WIN_S, dur)
    return {"t_on": round(t_on, 3), "t_ac": round(t_ac, 3), "peak_dbfs": round(peak, 2),
            "thr_dbfs": round(thr, 2), "trail_s": round(dur - t_ac, 3)}
