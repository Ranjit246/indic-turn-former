# Example configs

| file | what |
|---|---|
| `clips.example.csv` | the per-source input table (`docs/DATA_FORMAT.md`) |
| `multilingual.example.json` | data plan for multilingual training from scratch (stage 2 of the released model): every clip every epoch, languages balanced |
| `finetune_en_hi.example.json` | data plan for a language-emphasis fine-tune (stage 3 of the released model) |
| `continual_replay.example.json` | data plan for continual training: new data 95 %, replay of earlier data 5 % |
| `noise_manifest.example.jsonl` | background noise / music / talker recordings for `--noise-manifest` |

Paths in the JSON files are relative to the file itself. `train/build_mix.py` writes the same format from the command line.
