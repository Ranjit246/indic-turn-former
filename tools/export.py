"""Export a training checkpoint (best.pt) as a deployable model file for indic_turn_former.streaming.Endpointer.

Keeps the trunk and the state / time-to-end / VAD heads in fp16 (the CTC head is training-only) plus the streaming
settings and operating points. Operating points are copied from --ops-from (e.g. the released model file) or set to
the released defaults; re-tune them on your own labelled turns if your audio differs.

    python tools/export.py runs/ft/best.pt --out my_endpointer.pt [--ops-from indic_turn_former_v1.pt]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_OPS = {
    "utterance": {"rule": "P_stop >= theta for k consecutive frames", "k": 1,
                  "theta": {"eng": 0.71, "hin": 0.75, "pooled": 0.71}},
    "pause": {"rule": "only while an external VAD reports silence s (seconds): "
                      "1 - (1 - P_stop) * (1 - min(s / s_max, 1)) >= theta", "default_budget": "5%",
              "budgets": {"2%": {"s_max": 2.0, "theta": 0.675, "k": 1}, "5%": {"s_max": 2.0, "theta": 0.5, "k": 1},
                          "10%": {"s_max": 3.0, "theta": 0.3, "k": 1}}},
    "pause_own": {"rule": "as 'pause', with s from the model's own VAD", "default_budget": "5%",
                  "budgets": {"2%": {"s_max": 2.0, "theta": 0.55, "k": 1}, "5%": {"s_max": 3.0, "theta": 0.325, "k": 1},
                              "10%": {"s_max": 3.0, "theta": 0.225, "k": 1}}},
    "prefill": {"rule": "P_stop * P(TTE < 320 ms) >= gamma: start the LLM speculatively", "gamma": 0.2},
    "vad": {"rule": "speaking = P(speech) >= conf; n_frames speaking frames start a turn, n_frames non-speaking "
                    "frames stop it; a pause starts at the first non-speaking frame", "conf": 0.5, "n_frames": 2},
}
KEEP = ("mel.", "sub.", "layers.", "head_state.", "head_tte.", "head_vad.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ops-from", default=None, help="model file whose operating points to copy")
    ap.add_argument("--name", default="indic-turn-former")
    ap.add_argument("--version", default="custom")
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = {k: (v.half() if v.is_floating_point() and not k.startswith("mel.") else v)
          for k, v in ck["model"].items() if k.startswith(KEEP)}
    cfg = dict(ck["model_cfg"], ctc_vocab=0)
    ops = torch.load(a.ops_from, map_location="cpu", weights_only=False)["meta"]["operating_points"] \
        if a.ops_from else DEFAULT_OPS
    meta = {"name": a.name, "version": a.version,
            "stream": {"sample_rate": 16000, "samples_per_frame": 1280, "frame_s": 0.08, "start_offset_samples": 1080,
                       "note": "the 80 ms frame grid starts 1080 samples (67.5 ms) into the stream"},
            "operating_points": ops}
    torch.save({"model": sd, "model_cfg": cfg, "meta": meta}, a.out)
    n = sum(v.numel() for v in sd.values())
    print(f"{a.out}: {n:,} parameters, {Path(a.out).stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
