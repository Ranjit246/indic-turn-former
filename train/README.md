# Training recipe

This folder trains the endpointer from scratch (or continues from a checkpoint). The defaults of `train.py` are the
exact settings of the released model's multilingual stage.

## 1. How the released model was built

Three stages, same architecture and losses throughout (`indic_turn_former/model.py`, `indic_turn_former/losses.py`).

| stage | starts from | data per epoch | schedule | result |
|---|---|---|---|---|
| **1. Bilingual base** | random init | Hindi + English, same target / augmentation recipe; the VAD head was added at the end (first trained with the trunk frozen, then jointly) | AdamW, cosine LR | a Hindi–English end-of-turn + VAD model |
| **2. Multilingual** | stage 1 | all 12 languages, **every clip every epoch**, language-balanced (`--mode all`): ~19,200 h of unique audio, ~23,200 h per epoch after balancing | LR 1e-4, cosine over 40 epochs with 5 % warmup, early stop patience 5; 17 full epochs, then the LR was **annealed to 0** over ~19k steps (~0.75 epoch) | best dev score at the end of the anneal |
| **3. English + Hindi fine-tune** | stage 2 | ~1,780 h per epoch: English 30 %, Hindi 40 %, the other 10 languages 3 % each (replay); class shares turn 0.7 / sentence 0.2 / monologue 0.1 | LR 3e-5, cosine with 5 % warmup, 5 epochs, best epoch on dev (4) | **the released model** |

Early iterations of stage 1 also used an auxiliary feature-distillation loss from a larger speech encoder; later
iterations showed no loss without it, so it is not part of this recipe (`train.py` trains without any teacher).

Stage 2 hours per epoch, after language balancing (unique audio is repeated up to 3× for smaller languages):

| asm | ben | eng | guj | hin | kan | mal | mar | ory | pan | tam | tel | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,290 | 1,871 | 1,736 | 1,974 | 3,131 | 1,840 | 2,239 | 1,721 | 1,448 | 1,398 | 2,662 | 1,856 | **23,165** |

Stage 3 hours per epoch: English 419, Hindi 761, every other language 60 (total 1,779).

Training data mixes three kinds of speech (class shares 0.5 / 0.2 / 0.3 in stage 2): conversational turns with real
turn ends (`turn`), single read sentences plus word-boundary prefix cuts of them (`sentence`), and long-form speech
with unknown ends (`monologue`). Audio that is not already telephone-band goes through the simulated telephone channel
with probability 0.8.

## 2. What the model learns from each frame

Every clip is **end-normalized** first (0.5 s of its own background, the speech, 1.5 s of its own background), so
complete and incomplete clips end the same way acoustically and the model has to decide from the speech itself.
Per 80 ms frame (`indic_turn_former/targets.py`):

| target | head | loss weight | notes |
|---|---|---|---|
| end of turn (1 after the speech end of complete clips, else 0) | `head_state` | 1.0 | frames inside real mid-turn pauses × **32**; the first 4 frames after a real turn end × **3** (commit early); no supervision after the speech end of `unknown` clips |
| time to end (< 80 / 160 / 320 / 640 / 1280 ms / later) | `head_tte` (CORAL, 5 thresholds) | 0.3 | complete clips only; drives speculative LLM start |
| speech / silence of the last 80 ms | `head_vad` | 0.3 | from word timings; silence only where an independent VAD agrees |
| native-script tokens | `head_ctc` (8,000-piece BPE over all scripts) | 0.1 | auxiliary, training only, not in the released file |

Training crops end at a random frame in the 1.5 s tail (the decision is always due); dev crops end 13 frames (~1 s)
after the speech end.

## 3. Augmentation (training clips only)

| step | probability | settings |
|---|---|---|
| tail extension: loop the clip's own background after the speech | 0.5 | up to +2 s (2–3 s of silence must mean what 1 s means) |
| room echo (synthetic impulse response) | 0.2 | RT60 0.15–0.7 s |
| background noise / music recordings (`--noise-manifest`) | 0.35 (music 25 % of those) | SNR 5–25 dB |
| background talker (`--noise-manifest`, category `speech`) | 0.1 | SNR 10–25 dB below the main speaker |
| telephone channel (batched, on the training device) | 0.8 (0 for sources marked `:tel`) | gain −12…+6 dB, handset EQ ±6 dB, line noise (white / pink / mains hum, SNR 15–40 dB), 200–350 Hz high-pass, 3.2–3.7 kHz low-pass, 8 kHz, G.711 μ-law (0.9), packet loss 1–5 % (0.1), back to 16 kHz |

## 4. Optimisation

AdamW (β 0.9 / 0.98, weight decay 0.01, none on biases / norms / attention position bias), gradient clip 1.0, bf16
autocast, micro-batches of ≤ 24,000 frames (clips × longest clip) bucketed by duration, 2 micro-batches per step,
cosine LR with linear warmup over 5 % of the schedule, optional final anneal (`--cooldown-steps`). Model selection
after every epoch on dev: the mean over dev sets of the end-of-turn AUC (complete vs incomplete at ~1 s after the
speech end) and the pause AUC (just after real turn ends vs inside real mid-turn pauses).

## 5. Run it

```bash
pip install -e ".[train]"          # from the repository root

# 1. one folder per source with clips.csv (docs/DATA_FORMAT.md); prefix cuts for sentence sources
python train/make_prefix_cuts.py data/read_hin --out data/read_hin_cuts
python train/prepare_source.py data/conv_hin --procs 8 --silero        # repeat for every source

# 2. CTC vocabulary over all sources (train splits only), tokens.npz into every source
python train/train_tokenizer.py data/*/prepared --vocab 8000 --out runs/tokenizer/bpe

# 3. the data plan: every clip every epoch, languages balanced
python train/build_mix.py --out runs/stage2.json --mode all \
    --source data/conv_hin/prepared:turn --source data/conv_8khz_hin/prepared:turn:tel \
    --source data/read_hin_cuts/prepared:sentence --source data/talks_tam/prepared:monologue   # ...

# 4. train (resumable: rerun the same command after an interruption)
python train/train.py --mix runs/stage2.json --out runs/stage2 --noise-manifest noise.jsonl
# optional: finish with an LR anneal to 0 over the next N steps (usually a final gain)
python train/train.py --mix runs/stage2.json --out runs/stage2 --cooldown-steps 20000

# 5. deployable file
python tools/export.py runs/stage2/best.pt --out my_endpointer.pt --ops-from indic_turn_former_v1.pt
```

`tests/test_pipeline.py` runs all of this on a tiny synthetic dataset in about two minutes on a CPU.

## 6. Practical notes

- **Mix by language, not by corpus size.** Without balancing, the largest languages dominate; balanced multilingual
  training was what made the smaller languages work.
- **End-normalize everything**, including test copies; otherwise trailing-silence length leaks the label.
- **Weight real pauses.** Frames inside real mid-turn pauses (×32) are what stop the model from cutting in on a
  speaker who is thinking; they need word timings.
- **Anneal at the end.** The final LR anneal gave the last improvement of the multilingual stage.
- **Shared capacity:** a 4.6M-parameter model covering 12 languages lost some English / Hindi single-utterance
  accuracy in stage 2; a short fine-tune with 3 % replay per other language (stage 3) won it back without hurting the
  other languages.
- One fixed batch order per epoch: a crash on a specific batch (e.g. out of memory) repeats on every resume; lower
  `--max-frames` instead of retrying.
