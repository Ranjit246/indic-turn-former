# Indic TurnFormer

**Streaming semantic end-of-turn detection and voice activity detection in one 4.6M-parameter model, for 11 Indian languages
and English:** Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, English.

A voice agent has to decide, every time the caller goes quiet, whether the turn is over or the caller is only
pausing. A fixed silence timeout is either slow or rude; a separate VAD plus a turn classifier that re-reads the last
8 seconds at every pause is heavy and was built mostly for English. This model listens to the caller's audio once, as
it streams, and every 80 ms outputs:

| output | meaning | use |
|---|---|---|
| `p_speech` | is the caller speaking right now | replaces the VAD |
| `p_stop` | has the caller **finished** (vs pausing mid-sentence) | end-of-turn decision |
| time-to-end | will the turn end within 80 / 160 / 320 / 640 / 1280 ms | start the LLM speculatively |

No ASR, no text, no language input. 8.9 MB, ~4.2 ms of CPU per 80 ms frame on one thread (5 % of real time, laptop CPU).

## Quick start

```bash
pip install git+https://github.com/Ranjit246/indic-turn-former.git    # code + model (8.9 MB), straight from GitHub
indic-turn-former caller_turn.wav                                     # per-frame timeline and where the turn ends
```

Or clone it: `git clone https://github.com/Ranjit246/indic-turn-former.git && cd indic-turn-former && pip install -e .`
(add `".[train]"` instead of `.` for the training recipe).

The model file ships in the repository (`indic_turn_former/weights/indic_turn_former_v1.pt`, 8.9 MB).

```python
from indic_turn_former import Endpointer

ep = Endpointer(preset="pause")                       # bundled model, built-in VAD, 5 % cut-in budget
for chunk in caller_audio_16k():                      # float32 mono 16 kHz, any chunk size
    for ev in ep.feed(chunk):                         # one event per 80 ms frame
        if ev.prefill:                                # P_stop * P(end within 320 ms) >= 0.2
            llm.start_speculatively()
        if ev.fired:                                  # end of turn
            agent.respond()
            ep.reset()
```

CPU-only servers: install the CPU build of PyTorch first. The code is Apache-2.0; the model weights are licensed
for **non-commercial use** (CC BY-NC 4.0, see [License](#license)).

| option | values |
|---|---|
| `preset` | `pause` (decide during the caller's pauses, the agent use case) or `utterance` (one pre-segmented utterance: `P_stop >= theta`) |
| `budget` | `2%` / `5%` (default) / `10%`: the share of mid-turn pauses the setting may cut in on (fewer cut-ins = a little more waiting) |
| `vad` | `own` (default, the built-in VAD) or `external`: pass `silence_s` (seconds since your VAD reported silence) to `feed()` |
| telephony | 8 kHz audio: upsample to 16 kHz first; the model is trained with a simulated telephone channel |

## How it works

```
16 kHz audio ─► causal log-mel (80) ─► causal conv ×8 (one frame / 80 ms) ─► 6 × causal Conformer (d 176, 4 heads,
                                                                              12.8 s attention window, no lookahead)
                                                                                 │
                       ┌───────────────────────────┬─────────────────────────────┼──────────────────────────┐
                       ▼                           ▼                             ▼                          ▼
              P(speech) (VAD head)       P(turn end) (state head)     time-to-end (CORAL, 6 bins)   CTC (training only)
                       │                           │
                       ▼                           ▼
        VAD state machine (P ≥ 0.5,      inside a pause of s seconds:
        2 frames to start / stop)  ──►   1 − (1 − P_stop)·(1 − min(s / s_max, 1)) ≥ θ   ──►  end of turn
```

- **Everything is causal.** The streaming output equals the offline output (`tests/test_streaming.py`: max difference
  4e-6 on the released model), so what you measure offline is what you get live.
- **The pause rule** commits almost immediately when the model is confident the sentence is finished, and waits up to
  `s_max` seconds when it is not. `(s_max, θ)` per budget are stored in the model file.
- **One model, all languages.** There is no language input; the model was trained language-balanced on all 12
  languages.

Full details (no pretrained base model; every layer, shape and parameter count): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Where it fits

Turn-taking systems are often sorted by where the decision is made: **L0** a separate module outside the dialogue
model, **L1** a small predictor reading the dialogue model's hidden states, **L2** the decision emitted as part of the
model's output tokens (as in full-duplex speech models such as Moshi), **L3** both speakers in one shared internal
space. Indic TurnFormer is an **L0** system, but a semantic one: it decides from the speech whether the speaker has
*finished*, not only whether they went silent, and it is its own VAD. Being outside the dialogue model, it works with
any ASR / LLM / TTS stack, including closed API models, and its time-to-end output lets the agent start the LLM before
the turn ends.

## Repository layout

| path | what |
|---|---|
| `indic_turn_former/` | the library: model (+ `weights/`), streaming `Endpointer`, CLI, targets, data / mixing, augmentation, losses, trainer |
| [`train/`](train/README.md) | the training recipe that built the released model: data preparation, tokenizer, mix, training (stages, hyperparameters, hours per language) |
| [`finetune/`](finetune/README.md) | fine-tuning the released model: domain / language emphasis, continual training with replay, new languages |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the full architecture: every layer, shape and parameter count, streaming, decision rules, file format |
| [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) | the input format for your own data |
| `tools/export.py` | training checkpoint → deployable model file |
| `configs/` | example data plans (multilingual, fine-tune, continual with replay), input table and noise manifest |
| `tests/` | streaming == offline, and a 2-minute end-to-end run of the whole recipe on synthetic data |

## Training in brief

Three stages, same architecture and losses ([details](train/README.md)):

1. **Bilingual base** on Hindi + English; a VAD head added at the end.
2. **Multilingual**: all 12 languages, every clip every epoch, language-balanced (~19,200 h of unique audio,
   ~23,200 h per epoch after balancing), 17 epochs + a final learning-rate anneal to zero.
3. **English + Hindi fine-tune**: 4 epochs, English 30 % / Hindi 40 % / every other language 3 % replay.

Targets come from the audio and its word timings only: every clip is end-normalized (the same 1.5 s of its own
background after the speech, complete or not), real mid-turn pauses are weighted 32×, and the VAD learns speech /
silence from word timings confirmed by an independent VAD. Augmentation: simulated telephone channel, room echo,
background noise / music / talkers, and longer silences.

## Limitations

- Designed for **one speaker's side** of a conversation (the user of a voice agent); far-field / meeting audio,
  overlapping speech and children's speech are untested.
- Validate on your own traffic (shadow mode) before relying on it in production.

## License

- **Code** (everything except the model file): Apache-2.0, see [`LICENSE`](LICENSE).
- **Model weights** (`indic_turn_former/weights/indic_turn_former_v1.pt`): **CC BY-NC 4.0**, see
  [`LICENSE-MODEL`](LICENSE-MODEL): free for research and other **non-commercial** use, with attribution. The
  restriction comes from the licences of the training data. Models you train yourself with this code are yours to
  license.

## Citation

```bibtex
@misc{indic_turn_former_2026,
  title  = {Indic TurnFormer: streaming semantic end-of-turn detection and VAD for 11 Indian languages and English},
  year   = {2026},
  note   = {Model v1.0, 4.6M parameters}
}
```
