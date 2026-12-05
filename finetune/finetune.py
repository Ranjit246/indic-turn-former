"""Fine-tune the released model (or any checkpoint) on your own data, with replay of earlier data.

Same trainer as train/train.py with fine-tuning defaults: --init required, LR 3e-5 (cosine, 5 % warmup, down to 0),
5 epochs, no early stopping (the best epoch on dev is kept as best.pt). Everything else (losses, augmentation, batch)
is the training recipe. The released file has no CTC head: a new one is created for your tokenizer's vocabulary, or
pass --weights 1.0,0.3,0,0.3 to train without CTC.

    python finetune/finetune.py --init indic_turn_former_v1.pt --mix runs/ft.json --out runs/ft
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_turn_former.trainer import main  # noqa: E402

if __name__ == "__main__":
    if "--init" not in sys.argv:
        sys.exit("finetune.py needs --init <released model file or checkpoint>")
    main(lr=3e-5, epochs=5, patience=0)
