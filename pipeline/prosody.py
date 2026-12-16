"""
Prosody plan: how each beat should be spoken.

Why
---
Every beat used to be synthesised at one fixed speed (1.12x), separated by an identical
0.30 s gap, and then "dead-air compression" squeezed every gap down to 150 ms. With an
offline voice like Kokoro, which has no expressive controls, that produced the flat,
breathless delivery viewers hear as monotonous.

What this module decides (deterministic, offline, provider-agnostic)
-------------------------------------------------------------------
* Pace by narrative role: the hook is a touch quicker, the key idea and the proof slow
  down so they land, the loop line settles.
* Sentence-level delivery for local voices: each sentence is synthesised on its own so
  short punchy sentences can be slower, questions get a real pause after them, and long
  explanatory sentences flow slightly faster.
* Designed pauses between beats: a longer beat before the "aha" and before the proof, a
  short one elsewhere. These are kept (never compressed away).
* A tiny per-video jitter (seeded by the spec id) so two videos never share the exact
  same rhythm.

The plan is pure data; pipeline.audio_synthesizer executes it.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

ROLE_BY_POSITION = {1: "hook", 2: "stakes", 3: "key_idea", 4: "how_it_works", 5: "proof", 6: "loop_close"}

# Multipliers on the base speed. Kept within +-8% so the voice stays the same person.
ROLE_PACE = {
    "hook": 1.04,
    "stakes": 1.00,
    "key_idea": 0.93,
    "how_it_works": 0.98,
    "proof": 0.95,
    "loop_close": 0.95,
}
# Silence after the beat (seconds). The pause BEFORE a beat is the previous beat's pause,
# so the beats before the key idea and the proof get the longest ones.
ROLE_PAUSE_AFTER = {
    "hook": 0.42,
    "stakes": 0.50,         # breath before the "aha"
    "key_idea": 0.34,
    "how_it_works": 0.46,   # breath before the proof
    "proof": 0.40,
    "loop_close": 0.10,     # loops straight back into the hook
}
SENTENCE_GAP = 0.16
QUESTION_GAP = 0.34
COLON_GAP = 0.24
LOCAL_PROVIDERS = {"kokoro", "pocket", "local", "edge", "offline"}

SPEED_LIMITS = (0.80, 1.25)


@dataclass
class Segment:
    text: str
    speed: float
    gap_after: float


@dataclass
class BeatPlan:
    beat_id: int
    role: str
    speed: float
    segments: List[Segment]
    pause_after: float


@dataclass
class ProsodyPlan:
    seed: int
    base_speed: float
    split_sentences: bool
    beats: List[BeatPlan] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "base_speed": self.base_speed,
            "split_sentences": self.split_sentences,
            "beats": [
                {"beat_id": b.beat_id, "role": b.role, "speed": b.speed, "pause_after": b.pause_after,
                 "segments": [s.__dict__ for s in b.segments]}
                for b in self.beats
            ],
        }


def spec_seed(spec: Dict[str, Any]) -> int:
    key = str(spec.get("id") or spec.get("title") or "short")
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)


def beat_role(beat: Dict[str, Any], position: int) -> str:
    role = str(beat.get("role") or "").strip().lower()
    return role if role in ROLE_PACE else ROLE_BY_POSITION.get(position, "how_it_works")


def split_sentences(text: str) -> List[str]:
    """Split narration into sentences without breaking numbers like 3.5 or 'e.g.'."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if not t:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", t)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Glue very short fragments ("Why?") onto the previous sentence's delivery unit only
        # when they would be under two words; a one-word question is still its own unit.
        out.append(p)
    return out


def _sentence_pace(sentence: str) -> float:
    words = len(sentence.split())
    pace = 1.0
    if sentence.endswith("?"):
        pace *= 0.97
    if words <= 6:
        pace *= 0.96      # short punchy line: let it land
    elif words >= 15:
        pace *= 1.02      # long explanatory line: keep momentum
    if re.search(r"\d", sentence):
        pace *= 0.98      # numbers are easier to catch slightly slower
    return pace


def _gap_after_sentence(sentence: str) -> float:
    if sentence.endswith("?"):
        return QUESTION_GAP
    if sentence.endswith(":"):
        return COLON_GAP
    return SENTENCE_GAP


def build_prosody_plan(
    spec: Dict[str, Any],
    base_speed: float,
    provider: Optional[str] = None,
    split: Optional[bool] = None,
) -> ProsodyPlan:
    """
    Build the delivery plan for a spec. `split` forces sentence-level synthesis on/off;
    by default it is on for local voices (free to call) and off for paid APIs, which get
    the whole beat plus neighbouring text as context instead.
    """
    seed = spec_seed(spec)
    rng = np.random.default_rng(seed)
    mode = os.getenv("PROSODY_SENTENCE_SPLIT", "local").strip().lower()
    prov = str(provider or "").strip().lower()
    if split is None:
        if mode in ("1", "true", "always", "on"):
            split = True
        elif mode in ("0", "false", "never", "off"):
            split = False
        else:
            split = prov in LOCAL_PROVIDERS
    plan = ProsodyPlan(seed=seed, base_speed=float(base_speed), split_sentences=bool(split))

    beats = [b for b in spec.get("beats", []) or [] if isinstance(b, dict)]
    # Per-video rhythm: one global nudge (+-3%) and a small per-beat jitter (+-1.5%).
    global_nudge = 1.0 + float(rng.uniform(-0.03, 0.03))
    for i, beat in enumerate(beats, start=1):
        text = str(beat.get("text", "")).strip()
        role = beat_role(beat, int(beat.get("beat_id", i) or i))
        beat_speed = base_speed * ROLE_PACE[role] * global_nudge * (1.0 + float(rng.uniform(-0.015, 0.015)))
        beat_speed = float(np.clip(beat_speed, *SPEED_LIMITS))

        segments: List[Segment] = []
        sentences = split_sentences(text) if split else [text]
        for j, sent in enumerate(sentences):
            last = j == len(sentences) - 1
            speed = beat_speed * (_sentence_pace(sent) if split else 1.0)
            if role == "loop_close" and last and split:
                speed *= 0.97    # settle on the final line
            segments.append(Segment(
                text=sent,
                speed=round(float(np.clip(speed, *SPEED_LIMITS)), 3),
                gap_after=0.0 if last else _gap_after_sentence(sent),
            ))
        is_last_beat = i == len(beats)
        pause = ROLE_PAUSE_AFTER[role] * (1.0 + float(rng.uniform(-0.12, 0.12)))
        if text.endswith("?") and not is_last_beat:
            pause = max(pause, QUESTION_GAP + 0.12)
        if is_last_beat:
            pause = ROLE_PAUSE_AFTER["loop_close"]
        plan.beats.append(BeatPlan(
            beat_id=int(beat.get("beat_id", i) or i), role=role, speed=round(beat_speed, 3),
            segments=segments or [Segment(text=text, speed=round(beat_speed, 3), gap_after=0.0)],
            pause_after=round(pause, 3),
        ))
    return plan


def trim_silence(samples: np.ndarray, sr: int, threshold_db: float = -42.0,
                 keep_ms: float = 35.0) -> np.ndarray:
    """Trim leading/trailing TTS silence (keeps a few ms so consonants are not clipped)."""
    if samples is None or len(samples) == 0:
        return samples
    x = np.asarray(samples, dtype=np.float32)
    frame = max(1, int(sr * 0.010))
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    peak = float(np.max(rms)) or 1e-6
    thresh = peak * (10 ** (threshold_db / 20.0))
    voiced = np.where(rms > thresh)[0]
    if len(voiced) == 0:
        return x
    keep = int(sr * keep_ms / 1000.0)
    start = max(0, voiced[0] * frame - keep)
    end = min(len(x), (voiced[-1] + 1) * frame + keep)
    out = x[start:end].copy()
    # 5 ms fades avoid clicks at the cut points
    fade = min(len(out) // 2, int(sr * 0.005))
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out
