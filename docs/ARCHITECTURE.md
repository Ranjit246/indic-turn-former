# Architecture

Indic TurnFormer is a small **causal Conformer** trained from scratch for this task. There is **no pretrained base
model** inside it (no Whisper, wav2vec2 or LLM backbone): every weight was learned with the losses in
[`train/README.md`](../train/README.md). Code: [`indic_turn_former/frontend.py`](../indic_turn_former/frontend.py),
[`indic_turn_former/model.py`](../indic_turn_former/model.py), [`indic_turn_former/streaming.py`](../indic_turn_former/streaming.py).

```
16 kHz mono audio
   │
   ▼
Causal log-mel front end ─────────── 80 Slaney mel bins, 25 ms window, 10 ms hop, pre-emphasis 0.97,
   │                                 per-bin mean / std normalisation (fixed buffers)
   ▼
Causal conv subsampling ×8 ───────── conv2d 3×3 s2 → [depthwise 3×3 s2 + pointwise] × 2, ReLU, 128 channels,
   │                                 Linear(128 × 10 → 176): one frame per 80 ms
   ▼
6 × causal Conformer block (d 176) ── macaron FFN ½ · causal MHSA (4 heads, relative-position bias, last 160 frames =
   │                                 12.8 s) · causal conv module (GLU + depthwise k 9) · macaron FFN ½ · LayerNorm
   ▼
h_t (176) every 80 ms
   ├──► head_state  176 → 64 → 1   P(turn end)                    ┐
   ├──► head_tte    176 → 64 → 5   P(time to end > 80/160/320/640/1280 ms)   ├ shipped
   ├──► head_vad    176 → 64 → 1   P(speech in the last 80 ms)    ┘
   └──► head_ctc    176 → V        native-script BPE tokens (V = 8,000)        training only
```

## 1. Front end (`frontend.py`)

| step | setting |
|---|---|
| input | 16 kHz mono float32 (8 kHz telephone audio is upsampled first) |
| pre-emphasis | y[n] = x[n] − 0.97 x[n − 1] |
| framing | 400-sample (25 ms) Hann window, 160-sample (10 ms) hop, 512-point FFT; mel frame m covers samples [160 m − 200, 160 m + 200), zeros before the start |
| mel | 80 Slaney-scale bins, 0–8 kHz, log(power + 2⁻²⁴) |
| normalisation | (log-mel − mean) / std per bin; mean / std are fixed buffers estimated once on augmented training audio and stored in the model file |

## 2. Subsampling (×8 in time and frequency)

| layer | shape | parameters |
|---|---|---|
| conv2d 3×3, stride 2, 1 → 128 channels, ReLU | | 1,280 |
| depthwise conv2d 3×3, stride 2 + pointwise 1×1, ReLU | 128 → 128 | 17,792 |
| depthwise conv2d 3×3, stride 2 + pointwise 1×1, ReLU | 128 → 128 | 17,792 |
| Linear (128 channels × 10 frequency bins → 176) | 1,280 → 176 | 225,456 |
| **total** | | **262,320** |

Causality: every level pads two frames on the left and one on the right in time, so length L → L // 2 + 1 three
times. Encoder frame j reads samples < 1280 j + 200 only: **no lookahead** (0.0125 s past the frame start).

## 3. Conformer block (× 6, d_model 176)

```
x = x + ½ · FFN(x)                     LayerNorm → Linear 176→704 → SiLU → Dropout → Linear 704→176 → Dropout
x = x + MHSA(x)                        LayerNorm → QKV (176→528) → 4 heads × 44 → causal attention over keys
                                       [j − 160, j] with a learned per-head bias for every distance 0..160
                                       (no absolute positions) → Linear 176→176 → Dropout
x = x + Conv(x)                        LayerNorm → Linear 176→352 → GLU → causal depthwise conv1d k 9 (8 frames of
                                       left context) → LayerNorm → SiLU → Linear 176→176 → Dropout
x = x + ½ · FFN(x)
x = LayerNorm(x)
```

| part | parameters |
|---|---|
| FFN (each of 2) | 249,040 |
| MHSA (incl. 4 × 161 relative-position biases) | 125,604 |
| convolution module | 95,920 |
| final LayerNorm | 352 |
| **one block** | **719,956** |
| **6 blocks** | **4,319,736** |

LayerNorm only (no BatchNorm) and causal everything, so a frame's output never depends on later audio. Dropout 0.1 in
training.

## 4. Heads

| head | shape | output | parameters |
|---|---|---|---|
| `head_state` | 176 → 64 (SiLU) → 1 | logit of P(turn end) | 11,393 |
| `head_tte` | 176 → 64 (SiLU) → 1 shared weight + 5 ordered biases (CORAL) | cumulative logits P(time to end > b) for b = 80 / 160 / 320 / 640 / 1280 ms → 6 bins | 11,397 |
| `head_vad` | 176 → 64 (SiLU) → 1 | logit of P(speech in the 80 ms the frame just heard) | 11,393 |
| `head_ctc` (training only) | 176 → 8,000 | CTC over a native-script BPE vocabulary of all 12 languages (blank = 0) | 1,416,000 |

## 5. Size

| | parameters |
|---|---|
| subsampling | 262,320 |
| 6 Conformer blocks | 4,319,736 |
| 3 shipped heads | 34,183 |
| **released model** | **4,616,239** (+ 160 normalisation constants), 8.9 MB in fp16 |
| with the training-only CTC head | 6,032,239 |

## 6. Streaming

- `EndpointerModel.stream_step` consumes any number of new samples and emits each 80 ms frame as soon as the samples it
  reads (< 1280 j + 200) have arrived. Its output equals the offline forward pass on the same audio
  (`tests/test_streaming.py`: max difference 4 × 10⁻⁶ on the released model).
- State per stream: the last 160 keys / values of every attention layer, 8 frames of convolution context per layer,
  the subsampling caches and a short sample buffer: 362,089 floats (~1.4 MB).
- The frame grid starts 1,080 samples (67.5 ms) into the stream (`start_offset_samples` in the model file), the
  alignment the operating points were tuned with.
- Compute: ~4.2 ms of CPU per 80 ms frame on one thread (about 5 % of real time).

## 7. Decision layer (outside the network, `streaming.py`)

The network outputs probabilities; the commit decision is a small rule whose settings are stored in the model file.

| piece | rule |
|---|---|
| built-in VAD | speaking = P(speech) ≥ 0.5; 2 frames (160 ms) to start or stop a turn (Pipecat-style state machine); a pause starts at the first non-speaking frame |
| `pause` preset | only inside a pause of s seconds: 1 − (1 − P_stop) · (1 − min(s / s_max, 1)) ≥ θ. Budgets: 2 % (s_max 2.0 s, θ 0.55), 5 % (3.0 s, 0.325), 10 % (3.0 s, 0.225) with the built-in VAD; separate values for an external VAD |
| `utterance` preset | P_stop ≥ θ for k consecutive frames (θ 0.71, Hindi 0.75; k 1) |
| prefill | P_stop · P(time to end < 320 ms) ≥ 0.2: start the LLM speculatively |

## 8. Model file

`torch.load(...)` gives a dict: `model` (state dict, fp16 except the mel buffers), `model_cfg` (the `ModelConfig`
above: n_mels 80, sub_channels 128, d_model 176, n_layers 6, n_heads 4, ff_mult 4, conv_kernel 9, left_ctx 160,
head_hidden 64, vad_head true), and `meta` (name, version, languages, streaming settings, operating points).
`tools/export.py` writes the same format from a training checkpoint.
