# Fine-tuning and continual training

Start from the released model (`indic_turn_former_v1.pt`) instead of training from scratch. Three common
cases, all with `finetune.py` (the training loop of `train/` with fine-tuning defaults: LR 3e-5 cosine to 0,
5 epochs, best epoch on dev kept).

Data preparation is the same as for training (`docs/DATA_FORMAT.md`, `train/prepare_source.py`).

## A. Adapt to your domain or a language you care most about

This is how the released model itself was finished (stage 3 of `train/README.md`): emphasise some languages, replay
the rest.

```bash
python train/build_mix.py --out runs/ft.json --mode budget --epoch-hours 2000 \
    --language-share eng=0.3,hin=0.4,rest=0.3 --class-share turn=0.7,sentence=0.2,monologue=0.1 \
    --source data/my_domain_hin/prepared:turn --source data/my_domain_eng/prepared:turn \
    --source data/older_all_languages/prepared:sentence         # replay of the other languages
python finetune/finetune.py --init indic_turn_former_v1.pt --mix runs/ft.json --out runs/ft
python tools/export.py runs/ft/best.pt --out my_endpointer.pt --ops-from indic_turn_former_v1.pt
```

In the released model this stage improved the emphasised languages and, through replay, kept (and slightly
improved) the others.

## B. Continual training: new data or a new language, without forgetting

Train on the new data and replay a small share (~5 %) of the earlier data every epoch:

```bash
python train/build_mix.py --out runs/continual.json --mode budget --epoch-hours 1500 \
    --source data/new_language/prepared:turn --source data/new_language_read_cuts/prepared:sentence \
    --replay data/old_mix_a/prepared:turn --replay data/old_mix_b/prepared:sentence --replay-share 0.05
python finetune/finetune.py --init indic_turn_former_v1.pt --mix runs/continual.json --out runs/continual
```

- `--replay-share 0.05` gives the replay group 5 % of every epoch; inside each group, languages and classes are
  balanced as in training.
- A **new language** only needs a `language` code: the model has no language input. Give it conversational turns
  (`turn`) and read sentences with prefix cuts (`sentence`).
- The released file has no CTC head. A new head is created for your tokenizer (`train/train_tokenizer.py`), or train
  without it: `--weights 1.0,0.3,0,0.3`.
- Keep a **frozen test set per language** (never trained on) and compare every new model on exactly the same clips;
  accept a new model only if no existing language drops (e.g. no dev AUC drop larger than 0.005).

## C. Re-tune only the operating points

If the model is right but the timing is not (your users pause longer, or cut-ins are costlier), keep the weights and
change the thresholds: `Endpointer(..., budget="2%")` for fewer cut-ins, or pass `theta=` / `k=` directly; pick them
on a sample of your own labelled turns.

## Fine-tuning settings

| setting | value |
|---|---|
| initialisation | `--init` released file or any `best.pt` (mel normalisation is inherited) |
| LR / schedule | 3e-5, cosine with 5 % warmup down to 0 |
| epochs | 5, no early stop, best dev epoch kept |
| everything else | as in training: losses 1.0 / 0.3 / 0.1 / 0.3, pause weight 32, early-tail weight 3, augmentation unchanged |
