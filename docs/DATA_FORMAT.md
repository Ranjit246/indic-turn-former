# Data format

The recipe trains from any number of **sources**. A source is a folder of audio clips plus one `clips.csv`. Every
clip is one stretch of a single speaker's speech that ends either at a real end of turn, somewhere mid-turn, or at a
point whose status is unknown.

```
data/my_source/
  clips.csv
  audio/...            any format soundfile can read (wav, flac, ogg/opus); any sample rate (resampled to 16 kHz)
```

## `clips.csv`

| column | required | meaning |
|---|---|---|
| `id` | yes | unique clip id |
| `audio` | yes | path to the clip, relative to the source folder (or absolute) |
| `language` | yes | ISO 639-3 code: `asm ben eng guj hin kan mal mar ory pan tam tel` (any code works for new languages) |
| `label` | yes | `complete`: the clip ends at a real end of turn / sentence. `incomplete`: the speaker continues after the clip end (the clip was cut mid-turn). `unknown`: the end is not a known turn boundary (e.g. a segment of long-form speech): no end-of-turn supervision after the speech end, but the clip still trains the VAD and CTC heads |
| `split` | no | `train`, `dev` or `test`. Default: a deterministic 5 % dev split by hash of `group` (or `id`) |
| `group` | no | speaker or recording id: keeps the default dev split speaker-disjoint |
| `text` | no | transcript in the native script (auxiliary CTC loss) |
| `words` | no | JSON list `[[word, start_s, end_s], ...]` on the raw clip timeline (forced alignment). Used for the speech span, real mid-turn pause frames, word-level VAD labels and prefix cuts. `null` times are allowed for unaligned words |

Example:

```csv
id,audio,language,label,split,group,text,words
c001,audio/c001.wav,hin,complete,train,spk17,आज मौसम बहुत अच्छा है,"[[""आज"",0.42,0.70],[""मौसम"",0.74,1.10],[""बहुत"",1.14,1.42],[""अच्छा"",1.46,1.80],[""है"",1.84,2.00]]"
c002,audio/c002.wav,hin,incomplete,train,spk17,मैं सोच रहा था कि,"[[""मैं"",0.30,0.48],[""सोच"",0.52,0.80],[""रहा"",0.84,1.02],[""था"",1.06,1.20],[""कि"",1.24,1.36]]"
c003,audio/c003.wav,tam,unknown,train,spk03,,
```

## What kind of data helps

| class (mix spec) | what it is | label | teaches |
|---|---|---|---|
| `turn` | conversational turns with real turn ends, ideally with the real pauses inside them | `complete` / `incomplete` | the end-of-turn decision on spontaneous speech, real hold pauses |
| `sentence` | single read / scripted sentences, plus word-boundary prefix cuts of them (`train/make_prefix_cuts.py`) | `complete` / `incomplete` | syntax / prosody of finished vs unfinished sentences in every language |
| `monologue` | long-form speech segments | usually `unknown` | VAD, mid-turn pauses, robustness |

Mark real telephone audio with `:tel` in the mix spec so it is not band-limited a second time.

## Prepared layout (written by `train/prepare_source.py`)

```
data/my_source/prepared/
  audio/<id>.flac      end-normalized clip (0.5 s background, speech, 1.5 s background)
  manifest.csv         id, language, split, label, endpoint, end_known, n_samples, n_frames, end_frame,
                       t_speech_end, shift_s, audio, text
  targets.npz          per-frame stop, tail_mask, tte_bin, state_mask, pause, vad (indic_turn_former/targets.py)
  tokens.npz           CTC tokens (train/train_tokenizer.py)
```

**End normalization** (`indic_turn_former/audio/endnorm.py`) rebuilds every clip, complete and incomplete alike, as
`[0.5 s of the clip's own background][speech][1.5 s of the clip's own background]`. Without it, a model learns the
length of the trailing silence in each corpus instead of whether the speaker has finished.
