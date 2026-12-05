"""Native-script CTC vocabulary for the auxiliary CTC head (training only; the shipped model has no CTC head).

One SentencePiece BPE over the text of every language, sampled equally per language so small languages get their own
pieces. split_by_unicode_script: no piece straddles two scripts. CTC blank = id 0, <unk> = id 1, no byte fallback.

Text normalisation: lowercase, punctuation-free words (apostrophes / hyphens inside a word kept), Unicode NFC, no
zero-width characters, no <...> / [...] tags.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

BLANK_ID, UNK_ID = 0, 1
BPE_KW = dict(model_type="bpe", character_coverage=1.0, byte_fallback=False,
              pad_id=BLANK_ID, pad_piece="<blk>", unk_id=UNK_ID, unk_piece="<unk>", bos_id=-1, eos_id=-1,
              split_by_unicode_script=True, split_digits=False)
_KEEP_INSIDE = {"'", "’", "-"}
_TAGS = re.compile(r"<[^>]*>|\[[^\]]*\]")
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍﻿­⁠"))


def words(text) -> list[str]:
    """Transcript -> lowercase, punctuation-free words (any script)."""
    if not isinstance(text, str):
        return []
    out = []
    for tok in re.split(r"\s+", _TAGS.sub(" ", text).lower()):
        tok = "".join(c for c in tok if not unicodedata.category(c).startswith("P") or c in _KEEP_INSIDE)
        tok = tok.strip("'’-")
        if tok:
            out.append(tok)
    return out


def normalize(text) -> str:
    s = unicodedata.normalize("NFC", " ".join(words(text))).translate(_INVISIBLE)
    return " ".join(s.split())


def train(sentences, vocab_size: int, model_prefix: str, threads: int = 8) -> str:
    import sentencepiece as spm
    spm.SentencePieceTrainer.train(sentence_iterator=iter([s for s in sentences if s]), model_prefix=model_prefix,
                                   vocab_size=vocab_size, minloglevel=2, num_threads=threads, **BPE_KW)
    return model_prefix + ".model"


class Tokenizer:
    def __init__(self, model_path: str):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        assert self.sp.piece_to_id("<blk>") == BLANK_ID

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text) -> list[int]:
        t = normalize(text)
        return self.sp.encode(t) if t else []


def pack(token_lists) -> dict:
    lengths = np.array([len(t) for t in token_lists], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    flat = np.concatenate([np.asarray(t, np.int32) for t in token_lists]) if lengths.sum() else np.zeros(0, np.int32)
    return {"offsets": offsets, "lengths": lengths, "tokens": flat}
