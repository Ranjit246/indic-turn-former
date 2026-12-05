"""indic-turn-former: streaming semantic end-of-turn detection + voice activity detection for 11 Indian languages and English.

    from indic_turn_former import Endpointer
    ep = Endpointer()                       # bundled model, 'pause' preset, built-in VAD, 5 % cut-in budget
    for chunk in audio_16k_float32():
        for ev in ep.feed(chunk):
            if ev.fired:
                ...                         # the caller finished their turn
"""
from pathlib import Path

__version__ = "1.0.0"
MODEL_FILE = "indic_turn_former_v1.pt"


def default_model_path() -> str:
    """The model file in indic_turn_former/weights/ (GitHub repo) or next to the package (Hugging Face repo)."""
    here = Path(__file__).resolve().parent
    for p in (here / "weights" / MODEL_FILE, here.parent / MODEL_FILE):
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"{MODEL_FILE} not found: pass the model path explicitly")


def __getattr__(name):                      # lazy: importing indic_turn_former does not load torch until needed
    if name == "Endpointer":
        from indic_turn_former.streaming import Endpointer
        return Endpointer
    if name == "FrameEvent":
        from indic_turn_former.streaming import FrameEvent
        return FrameEvent
    if name == "load_model":
        from indic_turn_former.model import load_model
        return load_model
    raise AttributeError(name)


__all__ = ["Endpointer", "FrameEvent", "load_model", "default_model_path", "__version__"]
