"""indic-turn-former (or python -m indic_turn_former.cli): print the per-frame timeline of a wav file and where the end of turn is committed.

    indic-turn-former caller_turn.wav                       # 'pause' preset, built-in VAD, 5 % budget
    indic-turn-former caller_turn.wav --budget 2%           # fewer cut-ins, a little slower
    indic-turn-former utterance.wav --preset utterance      # one pre-segmented utterance
    indic-turn-former caller_turn.wav --all                 # keep printing after the first commit (multi-turn audio)
"""
import argparse


def main(argv=None) -> None:
    import soundfile as sf
    from indic_turn_former.streaming import TTE_LABELS, Endpointer
    ap = argparse.ArgumentParser(prog="indic-turn-former", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--model", default=None, help="model file (default: indic_turn_former_v1.pt in this repository)")
    ap.add_argument("--preset", default="pause", choices=["pause", "utterance"])
    ap.add_argument("--budget", default=None, choices=["2%", "5%", "10%"], help="pause preset")
    ap.add_argument("--lang", default="pooled", choices=["eng", "hin", "pooled"], help="utterance preset theta")
    ap.add_argument("--chunk-ms", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="reset after each commit and continue to the end")
    a = ap.parse_args(argv)
    wav, sr = sf.read(a.wav, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != 16000:
        import torch
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), sr, 16000).numpy()
    ep = Endpointer(a.model, preset=a.preset, budget=a.budget, lang=a.lang)
    step, base, commits = 16000 * a.chunk_ms // 1000, 0.0, 0
    for o in range(0, len(wav), step):
        for ev in ep.feed(wav[o:o + step]):
            bar = "#" * int(ev.p_stop * 30)
            print(f"{base + ev.t_s:7.2f}s  speech {ev.p_speech:.2f}  pause {ev.silence_s:4.2f}s  P_stop {ev.p_stop:.3f} "
                  f"{bar:<30s} tte {TTE_LABELS[ev.tte_bin]:>7s}{'   << END OF TURN' if ev.fired else ''}")
            if ev.fired:
                commits += 1
                if not a.all:
                    return
                base += ev.t_s
                ep.reset()
    if not commits:
        print("(no end of turn committed before the end of the audio)")


if __name__ == "__main__":
    main()
