"""Train the endpointer (from scratch, or continue from a checkpoint with --init). Defaults = the released model's
multilingual stage: 40 epochs max, early stop after 5 without a new best, LR 1e-4 (cosine, 5 % warmup), AdamW wd 0.01,
24,000 frames per micro-batch x 2, losses state 1.0 / tte 0.3 / ctc 0.1 / vad 0.3, pause weight 32, early-tail
weight 3 over 4 frames, telephony augmentation p 0.8, tail extension p 0.5 up to 2 s, room echo.

    python train/train.py --mix runs/mix.json --out runs/stage2 [--init runs/stage1/best.pt] [--noise-manifest n.jsonl]
    # finish a long run: decay the LR to 0 over the next N steps, evaluate and stop
    python train/train.py --mix runs/mix.json --out runs/stage2 --cooldown-steps 36000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_turn_former.trainer import main  # noqa: E402

if __name__ == "__main__":
    main()
