"""Make 'incomplete' examples from complete sentences: cut a complete clip at a word boundary well before its end.

For every complete clip with word timings, at most one cut: keep words [0 .. i-1] with min_keep <= i <= N - 2 (at least
two words still to come), the gap after word i-1 >= 40 ms and the cut time >= 0.4 s; chosen uniformly (seeded). The cut
audio ends in the middle of that gap (never inside a word) and is labelled 'incomplete'; it copies the parent's split
and group, so splits stay speaker-disjoint. Optionally restrict cut points to words a sentence cannot end on (articles,
prepositions, conjunctions, ...) with --dangling (one word per line): such prefixes are incomplete with very high
precision. For verb-final languages, dropping >= 2 words is already a strong signal.

    python train/make_prefix_cuts.py data/my_sentences --out data/my_sentences_cuts [--dangling words_en.txt]
Writes <out>/clips.csv (+ audio): the parents (unchanged) and the cuts; prepare <out> instead of the original.
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
import soundfile as sf

MIN_GAP_S, MIN_CUT_S = 0.04, 0.40


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dangling", default=None, help="file with one cut-point word per line (lowercase)")
    ap.add_argument("--min-keep", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.source), Path(a.out)
    (out / "cut_audio").mkdir(parents=True, exist_ok=True)
    dangling = set(Path(a.dangling).read_text().split()) if a.dangling else None
    clips = pd.read_csv(src / "clips.csv", keep_default_na=False, dtype=str)
    rng = random.Random(a.seed)
    rows = []
    for r in clips.to_dict("records"):
        parent = dict(r, audio=str((src / r["audio"]).resolve()))
        rows.append(parent)
        if r["label"] != "complete" or not r.get("words"):
            continue
        words = json.loads(r["words"])
        n = len(words)
        cands = []
        for i in range(a.min_keep, n - 1):
            prev, nxt = words[i - 1], words[i]
            if prev[2] is None or nxt[1] is None:
                continue
            gap = nxt[1] - prev[2]
            cut = prev[2] + gap / 2
            if gap >= MIN_GAP_S and cut >= MIN_CUT_S and (dangling is None or prev[0].lower() in dangling):
                cands.append((i, cut))
        if not cands:
            continue
        i, cut = rng.choice(cands)
        wav, sr = sf.read(src / r["audio"], dtype="float32", always_2d=True)
        rel = f"cut_audio/{r['id']}__cut{i}.flac"
        sf.write(out / rel, wav[:int(round(cut * sr))], sr, subtype="PCM_16")
        kept = words[:i]
        rows.append(dict(r, id=f"{r['id']}__cut{i}", audio=rel, label="incomplete", words=json.dumps(kept),
                         text=" ".join(w[0] for w in kept)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "clips.csv", index=False)
    print(f"{len(clips):,} clips + {int((df['label'] == 'incomplete').sum()) - int((clips['label'] == 'incomplete').sum()):,}"
          f" prefix cuts -> {out / 'clips.csv'}")


if __name__ == "__main__":
    main()
