"""Prepare one data source for training: end-normalize every clip and build its per-frame targets.

Input  <source>/clips.csv (see docs/DATA_FORMAT.md):
    id, audio, language, label (complete | incomplete | unknown), [split], [group], [text], [words]
Output <source>/prepared/
    audio/<id>.flac   end-normalized 16 kHz mono: 0.5 s of the clip's own background before the speech, the speech,
                      1.5 s of background after it (indic_turn_former.audio.endnorm)
    manifest.csv      one row per clip (id, language, split, label, endpoint, end_known, n_samples, n_frames,
                      end_frame, t_speech_end, shift_s, audio, text)
    targets.npz       per-frame stop / tail_mask / tte_bin / state_mask / pause / vad (indic_turn_former.targets)

Splits: the `split` column if given (train | dev | test); otherwise a deterministic 5 % dev split by hash of `group`
(e.g. speaker or recording id, keeps dev speaker-disjoint) or of `id`. Test clips are never used for training.

    python train/prepare_source.py data/my_source --procs 8 [--silero]
"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_turn_former import frontend as fe  # noqa: E402
from indic_turn_former import targets as T  # noqa: E402
from indic_turn_former.audio import endnorm  # noqa: E402

DEV_FRAC = 0.05
_W = {}


def dev_bucket(key: str) -> float:
    return int(hashlib.sha1(str(key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _init(src: str, out: str, silero: bool) -> None:
    _W.update(src=Path(src), out=Path(out), vad=T.SileroProbs() if silero else None)


def _load(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != fe.SR:
        import torch
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), sr, fe.SR).numpy()
    return wav


def _one(r: dict):
    try:
        wav = _load(_W["src"] / r["audio"])
        words = json.loads(r["words"]) if isinstance(r.get("words"), str) and r["words"].strip() else None
        timed = [w for w in (words or []) if w[1] is not None and w[2] is not None]
        fa0, fa1 = (timed[0][1], timed[-1][2]) if timed else (None, None)
        wn, info = endnorm.normalize(wav, r["id"], fa_first_start=fa0, fa_last_end=fa1)
        rel = f"audio/{r['id']}.flac"
        sf.write(_W["out"] / rel, endnorm.to_pcm16(wn), fe.SR, subtype="PCM_16")
        n_s = len(wn)
        n = int(fe.enc_frames(n_s))
        tg = T.clip_targets(n, float(info["t_speech_end_norm"]), r["label"])
        shift = float(info["shift_s"])
        tg["pause"] = T.pause_frames(n, tg["end_frame"], words, shift)
        probs = _W["vad"](wn) if _W["vad"] is not None else None
        tg["vad"] = T.vad_labels(n, words, shift, probs)
        row = {"id": r["id"], "n_samples": n_s, "n_frames": n, "end_frame": tg.pop("end_frame"),
               "t_speech_end": round(float(info["t_speech_end_norm"]), 4), "shift_s": round(shift, 5), "audio": rel}
        return row, tg, ""
    except Exception as e:                      # one bad file must not stop a large source
        return {"id": r["id"]}, None, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--silero", action="store_true",
                    help="use Silero VAD to confirm silence labels (pip install silero-vad onnxruntime); without it, "
                         "VAD labels come from word timings only and silence is never asserted")
    a = ap.parse_args()
    src = Path(a.source)
    out = src / "prepared"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(src / "clips.csv", keep_default_na=False, dtype=str)
    for c in ("id", "audio", "language", "label"):
        assert c in clips, f"clips.csv needs a '{c}' column"
    assert clips["id"].is_unique, "ids must be unique"
    assert clips["label"].isin(["complete", "incomplete", "unknown"]).all(), "label: complete | incomplete | unknown"
    if "split" not in clips or (clips["split"] == "").all():
        key = clips["group"] if "group" in clips else clips["id"]
        clips["split"] = np.where(key.map(dev_bucket) < DEV_FRAC, "dev", "train")
    clips = clips.sort_values("id").reset_index(drop=True)
    with Pool(a.procs, initializer=_init, initargs=(str(src), str(out), a.silero)) as pool:
        res = pool.map(_one, clips.to_dict("records"), chunksize=16)
    bad = [(r["id"], err) for r, _, err in res if err]
    if bad:
        print(f"skipped {len(bad)} clips, e.g. {bad[:3]}", flush=True)
    good = [(r, tg) for r, tg, err in res if not err]
    rows = pd.DataFrame([r for r, _ in good])
    man = clips.drop(columns=["audio"]).merge(rows, on="id", how="inner")    # audio = the normalized copy
    man["endpoint"] = man["label"].eq("complete")
    man["end_known"] = man["label"].ne("unknown")
    if "text" not in man:
        man["text"] = ""
    cols = ["id", "language", "split", "label", "endpoint", "end_known", "n_samples", "n_frames", "end_frame",
            "t_speech_end", "shift_s", "audio", "text"]
    man[cols].to_csv(out / "manifest.csv", index=False)
    tgs = {r["id"]: tg for r, tg in good}
    order = man["id"].tolist()
    lens = np.array([len(tgs[i]["stop"]) for i in order])
    arrays = {k: np.concatenate([tgs[i][k] for i in order]) for k in ("stop", "tail_mask", "tte_bin", "state_mask",
                                                                      "pause", "vad")}
    np.savez(out / "targets.npz", ids=np.array(order, dtype=object), n_frames=lens,
             offsets=np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64), **arrays)
    hours = man["n_samples"].astype(float).sum() / fe.SR / 3600
    print(f"{src}: {len(man):,} clips, {hours:,.1f} h normalized audio -> {out}")
    print(pd.crosstab([man["split"], man["language"]], man["label"]).to_string())
    v = arrays["vad"]
    print(f"VAD labels: speech {np.mean(v == 1):.1%}, silence {np.mean(v == 0):.1%}, unknown {np.mean(v == -1):.1%}; "
          f"pause frames {arrays['pause'].sum():,}")


if __name__ == "__main__":
    main()
