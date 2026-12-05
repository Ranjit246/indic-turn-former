"""End-to-end smoke test of the recipe on a tiny synthetic dataset (CPU, ~2 minutes):
prepare 2 sources -> prefix cuts -> tokenizer -> mix spec -> train a few steps -> resume -> fine-tune with replay ->
export -> stream with the Endpointer.

    python tests/test_pipeline.py [work dir]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT)


def synth_source(d: Path, lang: str, n: int, seed: int) -> None:
    """Harmonic 'syllables' separated by short gaps, with word timings and pseudo-text."""
    rng = np.random.default_rng(seed)
    (d / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        sr, t0, words, x = 16000, 0.4, [], [np.zeros(int(0.4 * 16000))]
        for w in range(int(rng.integers(4, 9))):
            dur = float(rng.uniform(0.2, 0.45))
            t = np.arange(int(dur * sr)) / sr
            f0 = rng.uniform(100, 220)
            x.append((0.2 * np.sin(2 * np.pi * f0 * t) * np.hanning(len(t))).astype(np.float32))
            words.append([f"w{int(rng.integers(30))}", round(t0, 3), round(t0 + dur, 3)])
            gap = float(rng.choice([0.05, 0.08, 0.3]))
            x.append(np.zeros(int(gap * sr)))
            t0 += dur + gap
        x.append(np.zeros(int(0.6 * sr)))
        wav = np.concatenate(x) + 0.003 * rng.standard_normal(sum(map(len, x)))
        sf.write(d / "audio" / f"{lang}{i}.wav", wav.astype(np.float32), sr)
        rows.append({"id": f"{lang}{i}", "audio": f"audio/{lang}{i}.wav", "language": lang,
                     "label": ["complete", "incomplete", "unknown"][i % 3], "split": "dev" if i % 5 == 0 else "train",
                     "text": " ".join(w[0] for w in words), "words": json.dumps(words)})
    import pandas as pd
    pd.DataFrame(rows).to_csv(d / "clips.csv", index=False)


def main(work: Path) -> None:
    for lang, seed in (("hin", 0), ("tam", 1)):
        synth_source(work / lang, lang, 40, seed)
    run("train/make_prefix_cuts.py", work / "tam", "--out", work / "tam_cuts")
    run("train/prepare_source.py", work / "hin", "--procs", "2", "--silero")
    run("train/prepare_source.py", work / "tam_cuts", "--procs", "2")
    srcs = [work / "hin" / "prepared", work / "tam_cuts" / "prepared"]
    run("train/train_tokenizer.py", *srcs, "--vocab", "30", "--out", work / "tok" / "bpe")
    run("train/build_mix.py", "--out", work / "mix.json", "--mode", "all",
        "--source", f"{srcs[0]}:turn", "--source", f"{srcs[1]}:sentence")
    common = ["--workers", "0", "--max-frames", "2000", "--log-every", "2", "--ckpt-every", "2", "--mel-stats-batches", "2"]
    run("train/train.py", "--mix", work / "mix.json", "--out", work / "run", "--epochs", "2", "--max-steps", "6",
        "--layers", "2", "--left-ctx", "32", *common)
    run("train/train.py", "--mix", work / "mix.json", "--out", work / "run", "--epochs", "2", "--max-steps", "6",
        *common)                                                   # resumes and finds the run finished
    run("tools/export.py", work / "run" / "best.pt", "--out", work / "model.pt")
    run("train/build_mix.py", "--out", work / "ft.json", "--mode", "budget", "--epoch-hours", "0.02",
        "--source", f"{srcs[0]}:turn", "--replay", f"{srcs[1]}:sentence", "--replay-share", "0.2")
    run("finetune/finetune.py", "--init", work / "model.pt", "--mix", work / "ft.json", "--out", work / "ft",
        "--epochs", "1", "--max-steps", "3", *common)
    run("tools/export.py", work / "ft" / "best.pt", "--out", work / "model_ft.pt", "--ops-from", work / "model.pt")
    sys.path.insert(0, str(ROOT))
    from indic_turn_former.streaming import Endpointer
    ep = Endpointer(str(work / "model_ft.pt"), preset="pause")
    wav = sf.read(work / "hin" / "audio" / "hin0.wav", dtype="float32")[0]
    evs = [e for o in range(0, len(wav), 320) for e in ep.feed(wav[o:o + 320])]
    assert len(evs) == (len(wav) - 1080 - 200) // 1280 + 1, len(evs)
    print(f"OK: {len(evs)} streamed frames, pipeline complete")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="eot_smoke_")))
