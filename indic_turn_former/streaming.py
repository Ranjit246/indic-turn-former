"""Streaming semantic end-of-turn detection for voice agents.

Feed 16 kHz mono float32 audio in chunks of any size; for every 80 ms frame you get P(turn end), the time-to-end bin,
P(speech) from the built-in VAD and the commit decision. ~5 ms per frame on one CPU thread.

    from indic_turn_former import Endpointer
    ep = Endpointer(preset="pause")                                      # bundled model, built-in VAD, 5 % budget
    for chunk in caller_audio():                                         # any length, 16 kHz float32
        for ev in ep.feed(chunk):
            if ev.prefill:                                               # P_stop * P(TTE < 320 ms) >= gamma
                start_llm_speculatively()
            if ev.fired:                                                 # end of turn committed
                respond(); ep.reset()

Presets (operating points stored in the model file):
  pause      decide during the caller's pauses. Only while the VAD reports silence s (seconds),
             score = 1 - (1 - P_stop) * (1 - min(s / s_max, 1)) >= theta. Budget '2%' / '5%' (default) / '10%' = the
             share of mid-turn pauses the setting may cut in on. vad="own" (default): s comes from the model's own VAD;
             vad="external": pass silence_s from your VAD to feed().
  utterance  P_stop >= theta for k frames, for pre-segmented single utterances.

8 kHz telephony input: upsample to 16 kHz first (the model is trained with telephone-band augmentation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from indic_turn_former.model import coral_probs, load_model

SR = 16000
SPF = 1280                      # samples per 80 ms frame
READ_AHEAD = 200                # frame j reads samples < SPF * j + READ_AHEAD
TTE_LABELS = ("<80ms", "<160ms", "<320ms", "<640ms", "<1.28s", ">=1.28s")


@dataclass
class FrameEvent:
    frame: int                  # frame index (80 ms grid, after the start offset)
    t_s: float                  # stream time at which this decision is available (s since stream start)
    p_stop: float               # P(turn end)
    tte_bin: int                # 0:<80ms 1:<160 2:<320 3:<640 4:<1280 5:>=1280
    score: float                # what the commit rule thresholds (== p_stop for 'utterance')
    fired: bool                 # end of turn committed at this frame
    p_end_soon: float = 0.0     # P(TTE < 320 ms)
    prefill: bool = False       # P_stop * P(TTE < 320 ms) >= gamma: start the LLM speculatively
    p_speech: float = float("nan")  # built-in VAD: P(speech in the 80 ms this frame just heard)
    speaking: bool = False      # built-in VAD state: the caller is inside a turn
    silence_s: float = 0.0      # the pause length the 'pause' rule used at this frame (0 = not in a pause)


class OwnVAD:
    """The model's P(speech) through a Pipecat-style VAD state machine on 80 ms frames: speaking = P(speech) >= conf;
    n speaking frames start a turn, n non-speaking frames stop it. A pause starts at the first non-speaking frame after
    speech and lasts until a confirmed restart; the silence at frame j is 0.08 (j + 1) - pause onset."""
    QUIET, STARTING, SPEAKING, STOPPING = range(4)

    def __init__(self, conf: float = 0.5, n: int = 2):
        self.conf, self.n = conf, n
        self.st, self.n_start, self.n_stop, self.onset = self.QUIET, 0, 0, None

    def step(self, j: int, p: float) -> float:
        speaking = p >= self.conf
        Q, S1, S, S0 = self.QUIET, self.STARTING, self.SPEAKING, self.STOPPING
        if speaking:
            if self.st == Q:
                self.st, self.n_start = S1, 1
            elif self.st == S1:
                self.n_start += 1
            elif self.st == S0:
                self.st, self.n_stop, self.onset = S, 0, None
        else:
            if self.st == S1:
                self.st, self.n_start = Q, 0
            elif self.st == S:
                self.st, self.n_stop, self.onset = S0, 1, 0.08 * j
            elif self.st == S0:
                self.n_stop += 1
        if self.st == S1 and self.n_start >= self.n:
            self.st, self.n_start, self.onset = S, 0, None
        if self.st == S0 and self.n_stop >= self.n:
            self.st, self.n_stop = Q, 0
        if self.onset is None or self.st == S1:
            return 0.0
        return 0.08 * (j + 1) - self.onset

    @property
    def speaking(self) -> bool:
        return self.st != self.QUIET


class Endpointer:
    def __init__(self, model_path: str | None = None, preset: str = "pause", budget: str | None = None, lang: str = "pooled",
                 vad: str | None = None, theta: float | None = None, k: int | None = None,
                 gamma: float | None = None, device: str = "cpu", threads: int = 1):
        if device == "cpu":
            torch.set_num_threads(threads)
        if model_path is None:                           # the model bundled with the package
            from indic_turn_former import default_model_path
            model_path = default_model_path()
        self.model, ck = load_model(model_path, device)
        self.meta, self.device, self.preset = ck["meta"], device, preset
        op = self.meta["operating_points"]
        self.has_vad = "vad" in op and self.model.head_vad is not None
        self.vad = vad or ("own" if self.has_vad else "external")
        if self.vad == "own" and not self.has_vad:
            raise ValueError("this model file has no VAD head: use vad='external' and pass silence_s")
        if preset == "utterance":
            o = op["utterance"]
            self.theta = theta if theta is not None else o["theta"].get(lang, o["theta"]["pooled"])
            self.k = k if k is not None else int(o["k"])
            self.s_max = None
        elif preset == "pause":
            key = "pause_own" if self.vad == "own" else "pause"
            o = op[key]["budgets"][budget or op[key]["default_budget"]]
            self.theta = theta if theta is not None else o["theta"]
            self.k = k if k is not None else int(o["k"])
            self.s_max = float(o["s_max"])
        else:
            raise ValueError(f"unknown preset {preset!r} (pause | utterance)")
        self.gamma = gamma if gamma is not None else op.get("prefill", {}).get("gamma", 0.2)
        self.reset()

    def reset(self) -> None:
        """Start a new turn / stream."""
        self.state = self.model.init_state(1, device=self.device)
        self._buf = np.zeros(0, np.float32)
        self._skip = int(self.meta["stream"]["start_offset_samples"])
        self._frames = self._fed = self._above = 0
        self._fired = False
        if self.has_vad:
            v = self.meta["operating_points"]["vad"]
            self._vad = OwnVAD(float(v["conf"]), int(v["n_frames"]))

    def _score(self, p: float, s: float | None) -> float:
        if self.preset == "utterance":
            return p
        s = 0.0 if s is None else s
        if s <= 0:
            return 0.0                                   # only inside pauses: never fire while the caller speaks
        return 1.0 - (1.0 - p) * (1.0 - min(s / self.s_max, 1.0))

    @torch.no_grad()
    def feed(self, chunk: np.ndarray, silence_s: float | None = None) -> list[FrameEvent]:
        """chunk: float32 mono 16 kHz, any length. silence_s: seconds since your VAD reported silence (only used with
        vad='external'). Returns one FrameEvent per completed 80 ms frame."""
        chunk = np.asarray(chunk, dtype=np.float32)
        if self._skip:                                   # the frame grid starts start_offset_samples into the stream
            n = min(self._skip, len(chunk))
            self._skip -= n
            chunk = chunk[n:]
            if not len(chunk):
                return []
        self._buf = np.concatenate([self._buf, chunk])
        avail = self._fed + len(self._buf)
        n_frames = (avail - READ_AHEAD) // SPF + 1 - self._frames if avail >= READ_AHEAD else 0
        if n_frames <= 0:
            return []
        x = torch.from_numpy(self._buf).unsqueeze(0).to(self.device)
        self._fed += len(self._buf)
        self._buf = np.zeros(0, np.float32)
        which = ("state", "tte") + (("vad",) if self.has_vad else ())
        out, self.state = self.model.stream_step(self.state, x, which=which, n_frames=n_frames)
        pv = torch.sigmoid(out["vad"].float())[0].tolist() if self.has_vad else [float("nan")] * n_frames
        p = torch.sigmoid(out["state"].float())[0].tolist()
        tte = out["tte"].float()[0]
        tte_bin = (torch.sigmoid(tte) >= 0.5).sum(-1).tolist()
        soon = (1.0 - coral_probs(tte)[..., 3:].sum(-1)).tolist()
        evs = []
        s = silence_s
        for j in range(n_frames):
            if self.has_vad:
                s_own = self._vad.step(self._frames, pv[j])
                if self.vad == "own":
                    s = s_own
            sc = self._score(p[j], s)
            self._above = self._above + 1 if sc >= self.theta else 0
            fired = (not self._fired) and self._above >= self.k
            self._fired |= fired
            self._frames += 1
            evs.append(FrameEvent(self._frames - 1, (self._frames * SPF) / SR, float(p[j]), int(tte_bin[j]),
                                  float(sc), fired, float(soon[j]), p[j] * soon[j] >= self.gamma, float(pv[j]),
                                  self._vad.speaking if self.has_vad else False, float(s or 0.0)))
        return evs
