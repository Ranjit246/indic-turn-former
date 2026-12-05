"""Training / dev data: prepared sources (train/prepare_source.py), crops, batching and the language-balanced mix.

A prepared source directory holds
    manifest.csv   id, language, split, label, endpoint, end_known, telephony, n_samples, n_frames, end_frame, audio
    targets.npz    ids, offsets, n_frames + per-frame stop, tail_mask, tte_bin, state_mask, pause, vad (indic_turn_former.targets)
    tokens.npz     (optional) ids, offsets, lengths, tokens, vocab_size: CTC targets (train/tokenize_sources.py)

Crops. A clip of n frames whose speech ends at frame e is cut to k frames: training k ~ U{e + 1 .. n} (the decision is
always due, the clip ends somewhere in the 1.5 s tail), dev k = min(n, e + 13) (about 1 s after the speech end). k frames
need 1280 k - 961 samples (the largest count with exactly k frames), except k == n, which keeps the whole file.

Mix spec (JSON, train/build_mix.py writes one):
    {"mode": "all" | "budget", "epoch_hours": 2000, "max_repeat": 3.0,
     "class_share": {"turn": 0.5, "sentence": 0.2, "monologue": 0.3},
     "language_share": {"hin": 0.4, ...}            (budget mode, optional; default equal per language)
     "group_share": {"new": 0.95, "replay": 0.05}    (budget mode, optional; continual training)
     "sources": [{"path": "data/src1/prepared", "class": "turn", "weight": 1.0, "telephony": false,
                  "group": "new", "languages": ["hin"]}, ...]}
  all     every training clip every epoch; a (language, class, source) part below its balanced share (equal share per
          language, class shares inside it) is topped up with repeats, at most max_repeat x its own audio
  budget  epoch_hours per epoch: split by group, then language, then class, then source weight; each part is drawn
          without replacement (repeated up to max_repeat x when small) and redrawn every epoch
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from indic_turn_former import frontend as fe

DEV_TAIL = 13


class SourceDataset(Dataset):
    def __init__(self, root, split: str, crop: str = "random", seed: int = 0, ctc: bool = True,
                 dev_tail: int = DEV_TAIL):
        self.root, self.split, self.crop, self.seed, self.dev_tail, self.epoch = Path(root), split, crop, seed, dev_tail, 0
        man = pd.read_csv(self.root / "manifest.csv", keep_default_na=False)
        man["row"] = np.arange(len(man))
        df = man[man["split"] == split].reset_index(drop=True)
        z = np.load(self.root / "targets.npz", allow_pickle=True)
        assert (z["ids"] == man["id"].to_numpy()).all(), "targets.npz order != manifest order"
        self._t = {k: z[k] for k in ("stop", "tail_mask", "tte_bin", "state_mask", "pause", "vad")}
        rows = df["row"].to_numpy()
        self.ids = df["id"].to_numpy(dtype=object)
        self.language = df["language"].to_numpy(dtype=object)
        self.endpoint = df["endpoint"].astype(str).str.lower().eq("true").to_numpy()
        self.end_known = df["end_known"].astype(str).str.lower().eq("true").to_numpy()
        self.n_frames = df["n_frames"].to_numpy(np.int64)
        self.end_frame = df["end_frame"].to_numpy(np.int64)
        self.n_samples = df["n_samples"].to_numpy(np.int64)
        self.audio = df["audio"].to_numpy(dtype=object)
        self.off = z["offsets"][rows]
        self.tok = None
        tp = self.root / "tokens.npz"
        if ctc and tp.exists():
            t = np.load(tp, allow_pickle=True)
            assert (t["ids"] == man["id"].to_numpy()).all(), "tokens.npz order != manifest order"
            self.tok = (t["offsets"][rows], t["lengths"][rows], t["tokens"])
            self.vocab_size = int(t["vocab_size"])

    def __len__(self) -> int:
        return len(self.ids)

    def lengths(self) -> np.ndarray:
        return self.n_frames

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def choose_k(self, i: int) -> int:
        n, e = int(self.n_frames[i]), int(self.end_frame[i])
        if self.crop == "none":
            return n
        if self.crop == "fixed":
            return min(n, e + self.dev_tail)
        rng = np.random.default_rng([self.seed, self.epoch, i])
        return int(rng.integers(min(e + 1, n), n + 1))

    def __getitem__(self, i: int) -> dict:
        n, e = int(self.n_frames[i]), int(self.end_frame[i])
        k = self.choose_k(i)
        ns = int(self.n_samples[i]) if k == n else fe.samples_for_frames(k)
        wav, sr = sf.read(self.root / self.audio[i], frames=ns, dtype="float32", always_2d=False)
        assert sr == fe.SR and len(wav) == ns and fe.enc_frames(ns) == k, (self.ids[i], sr, len(wav), ns, k)
        o = int(self.off[i])
        sl = {key: self._t[key][o:o + k].copy() for key in self._t}
        if self.tok is not None:
            to, tl, tt = self.tok
            toks = tt[int(to[i]):int(to[i]) + int(tl[i])].astype(np.int64)
        else:
            toks = np.zeros(0, np.int64)
        return {"wav": wav, "n_samples": ns, "n_frames": k, "end_frame": e, "tail_frames": k - e,
                "stop": sl["stop"].astype(np.float32), "tail_mask": sl["tail_mask"], "tte_bin": sl["tte_bin"].astype(np.int64),
                "state_mask": sl["state_mask"], "pause_mask": sl["pause"], "vad": sl["vad"].astype(np.float32),
                "ctc_tokens": toks, "ctc_valid": len(toks) > 0, "endpoint": bool(self.endpoint[i]),
                "end_known": bool(self.end_known[i]), "id": self.ids[i], "language": self.language[i], "index": int(i)}


def _pad(arrs, length: int, fill, dtype) -> torch.Tensor:
    out = np.full((len(arrs), length), fill, dtype=dtype)
    for b, a in enumerate(arrs):
        out[b, :len(a)] = a
    return torch.from_numpy(out)


def collate(items: list[dict]) -> dict:
    S = max(it["n_samples"] for it in items)
    T = max(it["n_frames"] for it in items)
    U = max([len(it["ctc_tokens"]) for it in items] + [1])
    n_frames = torch.tensor([it["n_frames"] for it in items], dtype=torch.long)
    out = {"wav": _pad([it["wav"] for it in items], S, 0.0, np.float32),
           "wav_lens": torch.tensor([it["n_samples"] for it in items], dtype=torch.long),
           "n_frames": n_frames,
           "frame_mask": torch.arange(T)[None, :] < n_frames[:, None],
           "stop": _pad([it["stop"] for it in items], T, 0.0, np.float32),
           "tail_mask": _pad([it["tail_mask"] for it in items], T, False, bool),
           "state_mask": _pad([it["state_mask"] for it in items], T, False, bool),
           "pause_mask": _pad([it["pause_mask"] for it in items], T, False, bool),
           "tte_bin": _pad([it["tte_bin"] for it in items], T, -1, np.int64),
           "vad": _pad([it["vad"] for it in items], T, -1.0, np.float32),
           "end_frame": torch.tensor([it["end_frame"] for it in items], dtype=torch.long),
           "ctc_tokens": _pad([it["ctc_tokens"] for it in items], U, 0, np.int64),
           "ctc_lens": torch.tensor([len(it["ctc_tokens"]) for it in items], dtype=torch.long),
           "ctc_valid": torch.tensor([it["ctc_valid"] for it in items], dtype=torch.bool),
           "endpoint": torch.tensor([it["endpoint"] for it in items], dtype=torch.bool),
           "end_known": torch.tensor([it["end_known"] for it in items], dtype=torch.bool),
           "id": [it["id"] for it in items], "language": [it["language"] for it in items]}
    if "aug_params" in items[0]:
        out["aug_params"] = [it["aug_params"] for it in items]
    return out


class BucketBatchSampler(Sampler):
    """Duration-bucketed batches: shuffle, cut into pools of `pool_batches` batches, sort each pool by length, batch it
    (as many clips as keep n_clips * longest <= max_frames, or batch_size clips), shuffle the batch order.
    Deterministic for a given (seed, epoch); shuffle=False sorts globally."""

    def __init__(self, lengths, batch_size: int = 32, max_frames: int | None = None, shuffle: bool = True,
                 seed: int = 0, pool_batches: int = 50):
        self.lengths, self.batch_size, self.max_frames = np.asarray(lengths), batch_size, max_frames
        self.shuffle, self.seed, self.pool_batches, self.epoch = shuffle, seed, pool_batches, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _batches(self, idx: np.ndarray) -> list[list[int]]:
        out, cur, cur_max = [], [], 0
        for i in idx[np.argsort(self.lengths[idx], kind="stable")]:
            L = int(self.lengths[i])
            full = (len(cur) >= self.batch_size if self.max_frames is None
                    else (len(cur) + 1) * max(cur_max, L) > self.max_frames)
            if cur and full:
                out.append(cur)
                cur, cur_max = [], 0
            cur.append(int(i))
            cur_max = max(cur_max, L)
        if cur:
            out.append(cur)
        return out

    def _all(self) -> list[list[int]]:
        if not self.shuffle:
            return self._batches(np.arange(len(self.lengths)))
        rng = np.random.default_rng([self.seed, self.epoch])
        perm = rng.permutation(len(self.lengths))
        pool = self.batch_size * self.pool_batches
        batches = [b for s in range(0, len(perm), pool) for b in self._batches(perm[s:s + pool])]
        return [batches[j] for j in rng.permutation(len(batches))]

    def __iter__(self):
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())


def select_frames(n_frames: np.ndarray, pool, target_frames: float, seed: int, max_repeat: float = 3.0) -> np.ndarray:
    """Indices from `pool` totalling ~target_frames frames, drawn without replacement; a smaller pool is repeated
    (fresh permutation each pass) up to max_repeat times its own size. Sorted; may contain repeats."""
    pool = np.asarray(pool, dtype=np.int64)
    if len(pool) == 0 or target_frames <= 0:
        return np.zeros(0, np.int64)
    nf = n_frames[pool]
    target = min(float(target_frames), float(nf.sum()) * max_repeat)
    rng = np.random.default_rng([seed, 0x5E1])
    out, got = [], 0.0
    while got < target:
        perm = rng.permutation(len(pool))
        cum = np.cumsum(nf[perm])
        k = min(int(np.searchsorted(cum, target - got)) + 1, len(perm))
        out.append(pool[perm[:k]])
        got += float(nf[perm[:k]].sum())
    return np.sort(np.concatenate(out))


class ConcatTrainDataset(Dataset):
    def __init__(self, parts: list):
        assert parts
        self.parts = parts
        self.refresh()

    def refresh(self) -> None:
        self._sizes = np.array([len(p) for p in self.parts], dtype=np.int64)
        self._offsets = np.concatenate([[0], np.cumsum(self._sizes)[:-1]])

    def __len__(self) -> int:
        return int(self._sizes.sum())

    def lengths(self) -> np.ndarray:
        return np.concatenate([p.lengths() for p in self.parts])

    def set_epoch(self, epoch: int) -> None:
        for p in self.parts:
            p.set_epoch(epoch)

    def __getitem__(self, i: int):
        part = int(np.searchsorted(self._offsets, i, side="right")) - 1
        return self.parts[part][int(i - self._offsets[part])]


def load_spec(path) -> dict:
    spec = json.loads(Path(path).read_text())
    base = Path(path).resolve().parent
    for s in spec["sources"]:
        p = Path(s["path"])
        s["path"] = str(p if p.is_absolute() else (base / p).resolve())
        s.setdefault("class", "turn")
        s.setdefault("weight", 1.0)
        s.setdefault("telephony", False)
        s.setdefault("group", "main")
    spec.setdefault("mode", "all")
    spec.setdefault("max_repeat", 3.0)
    spec.setdefault("class_share", {"turn": 0.5, "sentence": 0.2, "monologue": 0.3})
    return spec


def plan_mix(spec: dict, bases: dict) -> list[dict]:
    """-> parts [{source, language, class, telephony, pool (indices into the source's train set), target (frames)}]."""
    parts = []
    for s in spec["sources"]:
        b = bases[s["path"]]
        langs = s.get("languages") or sorted(set(b.language))
        for lg in langs:
            pool = np.flatnonzero(b.language == lg)
            if len(pool):
                parts.append({"source": s["path"], "language": lg, "class": s["class"], "weight": float(s["weight"]),
                              "telephony": bool(s["telephony"]), "group": s["group"], "pool": pool,
                              "own": float(b.n_frames[pool].sum())})
    cs, mr = spec["class_share"], float(spec["max_repeat"])

    def split_lang(ps, lang_frames):
        classes = sorted({p["class"] for p in ps})
        tot = sum(cs.get(c, 0.0) for c in classes) or 1.0
        for p in ps:
            cw = sum(q["weight"] for q in ps if q["class"] == p["class"])
            p["target"] = lang_frames * cs.get(p["class"], 0.0) / tot * p["weight"] / cw

    if spec["mode"] == "all":
        langs = sorted({p["language"] for p in parts})
        per_lang = sum(p["own"] for p in parts) / len(langs)
        for lg in langs:
            split_lang([p for p in parts if p["language"] == lg], per_lang)
        for p in parts:
            p["target"] = max(p["own"], min(p["target"], mr * p["own"]))
    else:
        total = float(spec["epoch_hours"]) * 3600 / fe.FRAME_S
        gs = spec.get("group_share") or {g: 1.0 for g in {p["group"] for p in parts}}
        gsum = sum(gs.get(g, 0.0) for g in {p["group"] for p in parts}) or 1.0
        for g in sorted({p["group"] for p in parts}):
            gp = [p for p in parts if p["group"] == g]
            langs = sorted({p["language"] for p in gp})
            ls = spec.get("language_share") or {}
            others = [lg for lg in langs if lg not in ls]
            rest = float(ls.get("rest", 0.0)) / max(1, len(others)) if ls else 1.0
            lw = {lg: float(ls[lg]) if lg in ls else rest for lg in langs}
            lsum = sum(lw.values()) or 1.0
            for lg in langs:
                split_lang([p for p in gp if p["language"] == lg], total * gs.get(g, 0.0) / gsum * lw[lg] / lsum)
    return parts
