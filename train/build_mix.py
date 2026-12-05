"""Write a mix spec (the training data plan read by train.py / finetune.py; format in indic_turn_former/data.py).

Each --source is PATH:CLASS[:WEIGHT][:tel], with CLASS turn | sentence | monologue and 'tel' for real telephone audio
(no simulated telephony on it). --replay sources form a second group for continual training (--replay-share of every
epoch).

    # multilingual training: every clip every epoch, languages balanced (the released model's recipe)
    python train/build_mix.py --out runs/mix.json --mode all \
        --source data/conv_hin/prepared:turn --source data/read_tam/prepared:sentence ...
    # fine-tune: 2,000 h per epoch, chosen language shares, other languages replayed at 3 % each
    python train/build_mix.py --out runs/ft.json --mode budget --epoch-hours 2000 \
        --language-share eng=0.3,hin=0.4,rest=0.3 --class-share turn=0.7,sentence=0.2,monologue=0.1 --source ...
"""
import argparse
import json
from pathlib import Path


def parse_source(s: str, group: str) -> dict:
    f = s.split(":")
    d = {"path": f[0], "class": f[1] if len(f) > 1 else "turn", "weight": 1.0, "telephony": False, "group": group}
    for x in f[2:]:
        if x == "tel":
            d["telephony"] = True
        else:
            d["weight"] = float(x)
    assert d["class"] in ("turn", "sentence", "monologue"), d
    return d


def kv(s: str) -> dict:
    return {k: float(v) for k, v in (x.split("=") for x in s.split(","))} if s else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", default=[])
    ap.add_argument("--replay", action="append", default=[], help="replay source (continual training)")
    ap.add_argument("--replay-share", type=float, default=0.05)
    ap.add_argument("--mode", choices=["all", "budget"], default="all")
    ap.add_argument("--epoch-hours", type=float, default=2000.0)
    ap.add_argument("--max-repeat", type=float, default=3.0)
    ap.add_argument("--class-share", default="turn=0.5,sentence=0.2,monologue=0.3")
    ap.add_argument("--language-share", default="", help="e.g. eng=0.3,hin=0.4,rest=0.3 (budget mode)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    srcs = [parse_source(s, "new" if a.replay else "main") for s in a.source] + \
           [parse_source(s, "replay") for s in a.replay]
    for s in srcs:                                  # store paths relative to the spec file
        s["path"] = str(Path(s["path"]).resolve().relative_to(out.parent)) \
            if Path(s["path"]).resolve().is_relative_to(out.parent) else str(Path(s["path"]).resolve())
    spec = {"mode": a.mode, "epoch_hours": a.epoch_hours, "max_repeat": a.max_repeat, "class_share": kv(a.class_share),
            "sources": srcs}
    if a.language_share:
        spec["language_share"] = kv(a.language_share)
    if a.replay:
        assert a.mode == "budget", "replay needs --mode budget"
        spec["group_share"] = {"new": 1.0 - a.replay_share, "replay": a.replay_share}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1))
    print(f"{len(srcs)} sources -> {out}")


if __name__ == "__main__":
    main()
