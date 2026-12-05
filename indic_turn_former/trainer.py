"""Training loop shared by train/train.py (from scratch / multilingual) and finetune/finetune.py (from a released model).

Per epoch: every (source, language) part of the mix spec is (re)drawn (indic_turn_former.data.plan_mix), clips are cropped
around their speech end, augmented (tail extension, optional room echo / real noise, telephony chain on the GPU),
batched by duration (max_frames per micro-batch, grad accumulation to eff_batch clips) and trained with AdamW, bf16
autocast, cosine LR with linear warmup and an optional final cooldown to 0. After every epoch: dev evaluation per
source, best.pt on a new best selection score, early stopping after `patience` epochs without one. last.pt is saved
every ckpt_every steps; rerunning the same command resumes from it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from indic_turn_former import data as D
from indic_turn_former import frontend as fe
from indic_turn_former import losses as L
from indic_turn_former import metrics as M
from indic_turn_former.augment import TelephonyConfig, WavTransformDataset, augment_batch
from indic_turn_former.augment_real import RealAug
from indic_turn_former.model import EndpointerModel, ModelConfig, config_dict


def build_parser(**defaults) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", required=True, help="mix spec JSON (train/build_mix.py)")
    ap.add_argument("--out", required=True, help="run directory (checkpoints, logs)")
    ap.add_argument("--init", default=None, help="initialise the weights from a checkpoint or a released model file")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt in --out")
    # model (ignored with --init: the checkpoint's own config is used)
    ap.add_argument("--d-model", type=int, default=176)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--left-ctx", type=int, default=160)
    ap.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5, help="early stop after N epochs without a new best (0 = off)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of the scheduled steps")
    ap.add_argument("--cooldown-steps", type=int, default=0,
                    help="end the run with a cosine decay from the current LR to 0 over this many steps (0 = off)")
    ap.add_argument("--max-frames", type=int, default=24000, help="clips x longest clip frames per micro-batch")
    ap.add_argument("--micro-per-step", type=int, default=2, help="micro-batches accumulated per optimizer step")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    # losses
    ap.add_argument("--weights", default="1.0,0.3,0.1,0.3", help="state,tte,ctc,vad loss weights")
    ap.add_argument("--pause-weight", type=float, default=32.0)
    ap.add_argument("--early-tail-weight", type=float, default=3.0)
    ap.add_argument("--early-tail-frames", type=int, default=4)
    # augmentation
    ap.add_argument("--aug-p", type=float, default=0.8, help="telephony augmentation probability (0 = off)")
    ap.add_argument("--tail-ext-p", type=float, default=0.5)
    ap.add_argument("--tail-ext-max-s", type=float, default=2.0)
    ap.add_argument("--noise-manifest", action="append", default=[],
                    help="JSONL of noise / music / speech recordings for real-noise augmentation (repeatable)")
    ap.add_argument("--no-room", action="store_true", help="disable synthetic room echo")
    # data loading / bookkeeping
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--dev-limit", type=int, default=1200, help="dev clips per source (seeded subset; 0 = all)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke tests)")
    ap.add_argument("--mel-stats-batches", type=int, default=50)
    ap.set_defaults(**defaults)
    return ap


def lr_factor(step: int, total: int, warmup_frac: float, cool: dict) -> float:
    warm = max(1, int(round(total * warmup_frac)))

    def base(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    if cool and step >= cool["start"]:
        prog = min(1.0, (step - cool["start"]) / max(1, cool["end"] - cool["start"]))
        return cool["f0"] * 0.5 * (1 + math.cos(math.pi * prog))
    return base(step)


def param_groups(model, wd):
    decay, no = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 and "rel_bias" not in n else no).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no, "weight_decay": 0.0}]


def save(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def estimate_mel_stats(model, ds, device, n_batches: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))[:n_batches * 16]
    s = s2 = cnt = 0
    for b in range(0, len(idx), 16):
        batch = D.collate([ds[int(i)] for i in idx[b:b + 16]])
        wav, lens = batch["wav"].to(device), batch["wav_lens"].to(device)
        if "aug_params" in batch:
            wav = augment_batch(wav, lens, batch["aug_params"])
        mel = model.mel(wav, normalize=False)
        m = torch.arange(mel.shape[1], device=device)[None] < (lens // fe.HOP)[:, None]
        x = mel[m].double()
        s, s2, cnt = s + x.sum(0), s2 + (x ** 2).sum(0), cnt + x.shape[0]
    mean = s / cnt
    model.mel.mean.copy_(mean.float())
    model.mel.std.copy_((s2 / cnt - mean ** 2).clamp_min(1e-6).sqrt().float())


def main(argv=None, **defaults):
    a = build_parser(**defaults).parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    amp = not a.no_amp and device.type == "cuda"
    w = dict(zip(("state", "tte", "ctc", "vad"), map(float, a.weights.split(","))))
    lcfg = L.LossConfig(w_state=w["state"], w_tte=w["tte"], w_ctc=w["ctc"], w_vad=w["vad"],
                        early_tail_weight=a.early_tail_weight, early_tail_frames=a.early_tail_frames,
                        pause_weight=a.pause_weight)

    # ---- data
    spec = D.load_spec(a.mix)
    use_ctc = w["ctc"] > 0
    bases = {s["path"]: D.SourceDataset(s["path"], "train", "random", a.seed, ctc=use_ctc) for s in spec["sources"]}
    vocab = {b.vocab_size for b in bases.values() if b.tok is not None}
    assert len(vocab) <= 1, f"sources were tokenized with different vocabularies: {vocab}"
    ctc_vocab = vocab.pop() if (vocab and use_ctc) else 0
    if use_ctc and not ctc_vocab:
        print("no tokens.npz in any source: CTC loss off", flush=True)
        lcfg.w_ctc = 0.0
    parts = D.plan_mix(spec, bases)
    real = RealAug(a.noise_manifest, p_rir=0.0 if a.no_room else 0.2) if (a.noise_manifest or not a.no_room) else None
    wds = []
    for p in parts:
        tel = TelephonyConfig(p=0.0 if p["telephony"] else a.aug_p)
        wds.append(WavTransformDataset(bases[p["source"]], "train_gpu", tel, seed=a.seed, indices=p["pool"][:1],
                                       tail_ext_p=a.tail_ext_p, tail_ext_max_frames=round(a.tail_ext_max_s / fe.FRAME_S),
                                       real_aug=real))

    def draw(epoch: int) -> D.ConcatTrainDataset:
        for p, wd in zip(parts, wds):
            wd.indices = D.select_frames(bases[p["source"]].n_frames, p["pool"], p["target"], a.seed + 1000 * epoch,
                                         float(spec["max_repeat"]))
        return D.ConcatTrainDataset(wds)

    dev_sets = {}
    for s in spec["sources"]:
        try:
            d = D.SourceDataset(s["path"], "dev", "fixed", a.seed, ctc=use_ctc)
        except Exception:
            continue
        if len(d):
            idx = np.arange(len(d)) if not a.dev_limit or a.dev_limit >= len(d) else \
                np.sort(np.random.default_rng([a.seed, 99]).permutation(len(d))[:a.dev_limit])
            dev_sets[Path(s["path"]).parent.name if Path(s["path"]).name == "prepared" else Path(s["path"]).name] = \
                Subset(d, idx)
    hours = {}
    for p in parts:
        hours[p["language"]] = hours.get(p["language"], 0.0) + p["target"] * fe.FRAME_S / 3600
    print(f"mix ({spec['mode']}): {sum(hours.values()):,.1f} h per epoch; per language "
          + json.dumps({k: round(v, 1) for k, v in sorted(hours.items())}) + f"; dev sets {len(dev_sets)}", flush=True)

    # ---- model
    last_p, best_p = out / "last.pt", out / "best.pt"
    resume = last_p.exists() and not a.fresh
    if resume:
        mcfg = ModelConfig.from_dict(torch.load(last_p, map_location="cpu", weights_only=False)["model_cfg"])
        model = EndpointerModel(mcfg)
    elif a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        mcfg = ModelConfig.from_dict({**ck["model_cfg"], "ctc_vocab": ctc_vocab})
        model = EndpointerModel(mcfg)
        sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()
              if not (k.startswith("head_ctc") and ck["model_cfg"].get("ctc_vocab") != ctc_vocab)}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith("head_ctc") for k in missing), (missing, unexpected)
        print(f"init from {a.init}" + (" (new CTC head)" if missing else ""), flush=True)
    else:
        mcfg = ModelConfig(d_model=a.d_model, n_layers=a.layers, n_heads=a.heads, left_ctx=a.left_ctx,
                           dropout=a.dropout, ctc_vocab=ctc_vocab, vad_head=True)
        model = EndpointerModel(mcfg)
    model = model.to(device)
    opt = torch.optim.AdamW(param_groups(model, a.weight_decay), lr=a.lr, betas=(0.9, 0.98), eps=1e-8)

    sampler_for = lambda ds: D.BucketBatchSampler(ds.lengths(), 64, a.max_frames, shuffle=True, seed=a.seed)  # noqa: E731
    steps_per_epoch = math.ceil(len(list(iter(sampler_for(draw(0))))) / a.micro_per_step)
    total_steps = a.epochs * steps_per_epoch if not a.max_steps else min(a.max_steps, a.epochs * steps_per_epoch)
    st = {"epoch": 0, "batch": 0, "step": 0, "best": None, "bad": 0, "cool": None, "done": False}
    if resume:
        ck = torch.load(last_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        st.update(ck["state"])
        print(f"resumed: epoch {st['epoch']} batch {st['batch']} step {st['step']}", flush=True)
        if st["done"]:
            print("run already finished")
            return
    elif not a.init:
        estimate_mel_stats(model, draw(0), device, a.mel_stats_batches, a.seed)
    if a.cooldown_steps and not st["cool"]:
        st["cool"] = {"start": st["step"], "end": st["step"] + a.cooldown_steps,
                      "f0": lr_factor(st["step"], total_steps, a.warmup, None)}
    run_info = {"args": vars(a), "model_cfg": config_dict(mcfg), "loss": lcfg.to_dict(), "steps_per_epoch": steps_per_epoch,
                "params_shipped": model.param_count(), "hours_per_epoch": hours}
    (out / "config.json").write_text(json.dumps(run_info, indent=1, default=str))
    print(f"model {model.param_count():,} params (+ CTC head {model.param_count(False) - model.param_count():,}); "
          f"{steps_per_epoch} steps / epoch, {total_steps} scheduled", flush=True)

    def checkpoint(path):
        save(path, {"model": model.state_dict(), "model_cfg": config_dict(mcfg), "optimizer": opt.state_dict(),
                    "state": st, "loss_cfg": lcfg.to_dict()})

    heads = ("state", "tte", "vad") + (("ctc",) if lcfg.w_ctc > 0 else ())
    log = open(out / "train_log.jsonl", "a")
    model.train()
    while st["epoch"] < a.epochs and not st["done"]:
        ep = st["epoch"]
        train_ds = draw(ep)
        train_ds.set_epoch(ep)
        sampler = sampler_for(train_ds)
        sampler.set_epoch(ep)
        batches = list(iter(sampler))
        dl = DataLoader(train_ds, batch_sampler=batches[st["batch"]:], collate_fn=D.collate, num_workers=a.workers,
                        prefetch_factor=a.prefetch if a.workers else None, pin_memory=device.type == "cuda")
        win, t0, micro = {"n": 0}, time.time(), 0
        opt.zero_grad(set_to_none=True)
        for batch in dl:
            batch = M.to_device(batch, device)
            if "aug_params" in batch:
                batch["wav"] = augment_batch(batch["wav"], batch["wav_lens"], batch["aug_params"])
            ex = fe.exact_frames_t(batch["wav_lens"])           # never train on a frame that reads right padding
            batch["frame_mask"] = batch["frame_mask"] & (torch.arange(batch["frame_mask"].shape[1], device=device)[None]
                                                         < ex[:, None])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                o = model(batch["wav"], batch["wav_lens"], which=heads)
            total, parts_ = L.compute(o, batch, lcfg)
            (total / a.micro_per_step).backward()
            for k, v in parts_.items():
                win[k] = win.get(k, 0.0) + float(v)
            win["n"] += 1
            st["batch"] += 1
            micro += 1
            last_of_epoch = st["batch"] == len(batches)
            if micro == a.micro_per_step or last_of_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
                f = lr_factor(st["step"], total_steps, a.warmup, st["cool"])
                for g in opt.param_groups:
                    g["lr"] = a.lr * f
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
                st["step"] += 1
                if st["step"] % a.log_every == 0:
                    row = {"step": st["step"], "epoch": ep, "lr": a.lr * f, "s_per_step": (time.time() - t0) / a.log_every,
                           **{f"loss_{k}": v / win["n"] for k, v in win.items() if k != "n"}}
                    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                          flush=True)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    win, t0 = {"n": 0}, time.time()
                stop = (a.max_steps and st["step"] >= a.max_steps) or (st["cool"] and st["step"] >= st["cool"]["end"])
                if stop:
                    st["done"] = True
                    break
                if st["step"] % a.ckpt_every == 0 and not last_of_epoch:
                    checkpoint(last_p)
        del dl
        res = {}
        for name, ds in dev_sets.items():
            bs = D.BucketBatchSampler(ds.dataset.lengths()[ds.indices], 64, None, shuffle=False)
            dl = DataLoader(ds, batch_sampler=list(iter(bs)), collate_fn=D.collate, num_workers=min(4, a.workers))
            res[name] = M.run_dev(model, dl, device, lcfg, amp)
        score = M.selection_score(res)
        improved = st["best"] is None or (score == score and score > st["best"])
        if improved:
            st["best"], st["bad"] = score, 0
        else:
            st["bad"] += 1
        print(f"epoch {ep}: select {score:.4f}{' *' if improved else ''} | "
              + " | ".join(f"{k}: " + ", ".join(f"{m}={v:.4f}" for m, v in r.items()) for k, r in res.items()), flush=True)
        with open(out / "epochs.jsonl", "a") as f:
            f.write(json.dumps({"epoch": ep, "step": st["step"], "select": score, "improved": improved, "dev": res},
                               default=float) + "\n")
        if st["batch"] >= len(batches):
            st["epoch"] += 1
            st["batch"] = 0
        if improved:
            checkpoint(best_p)
        if a.patience and st["bad"] >= a.patience:
            print(f"early stop: no improvement for {a.patience} epochs", flush=True)
            st["done"] = True
        st["done"] = st["done"] or st["epoch"] >= a.epochs
        checkpoint(last_p)
    print(f"done: best select {st['best']}", flush=True)
