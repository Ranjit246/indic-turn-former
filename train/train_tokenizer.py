"""Train the native-script CTC vocabulary (auxiliary loss only) from the transcripts of prepared sources, then write
tokens.npz into every source.

Text comes from TRAIN splits only, sampled equally per language (up to --per-lang sentences each) so small languages
get their own pieces. The released model used an 8,000-piece vocabulary over 12 languages.

    python train/train_tokenizer.py data/*/prepared --vocab 8000 --out runs/tokenizer/bpe
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_turn_former import tokenizer as tk  # noqa: E402


def tokenize_sources(sources, model_path: str) -> None:
    t = tk.Tokenizer(model_path)
    for s in sources:
        man = pd.read_csv(Path(s) / "manifest.csv", keep_default_na=False)
        toks = [t.encode(x) for x in man["text"]]
        np.savez(Path(s) / "tokens.npz", ids=man["id"].to_numpy(dtype=object), vocab_size=t.vocab_size,
                 **tk.pack(toks))
        print(f"{s}: {sum(map(len, toks)):,} tokens, {np.mean([len(x) > 0 for x in toks]):.1%} clips with text")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="prepared source directories")
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--per-lang", type=int, default=200_000)
    ap.add_argument("--out", required=True, help="model prefix, e.g. runs/tokenizer/bpe")
    ap.add_argument("--tokens-only", action="store_true", help="reuse an existing <out>.model, only write tokens.npz")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    model = a.out + ".model"
    if not a.tokens_only:
        by_lang = {}
        for s in a.sources:
            man = pd.read_csv(Path(s) / "manifest.csv", keep_default_na=False)
            man = man[(man["split"] == "train") & (man["text"].str.strip() != "")]
            for lg, g in man.groupby("language"):
                by_lang.setdefault(lg, []).extend(tk.normalize(x) for x in g["text"])
        rng = random.Random(a.seed)
        text = []
        for lg, items in sorted(by_lang.items()):
            items = [x for x in items if x]
            text += rng.sample(items, min(a.per_lang, len(items)))
            print(f"{lg}: {min(a.per_lang, len(items)):,} sentences")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tk.train(text, a.vocab, a.out)
    tokenize_sources(a.sources, model)


if __name__ == "__main__":
    main()
