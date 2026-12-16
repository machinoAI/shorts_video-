"""
Chooses a diagram-gallery design for a beat (see manim_engine/primitives/diagram_gallery.py).

Why: the engine's 18 built-in diagrams came back in nearly every short, because 4 uploads a
day x 5 diagram beats is more slots than there were designs. The director now swaps a beat's
diagram for a gallery design whenever that diagram appeared in one of the last few videos.

How a design is picked for a beat:
  * keyword match between the beat (spoken text, visual focus, key terms) and the design
    family's keywords, so a beat about retrieval gets a retrieval picture, not a robot arm;
  * families that only make sense for their topic need at least one keyword hit; a few
    neutral families (steps, pipeline chevrons, spotlight, before/after) can go anywhere;
  * a small bonus for families that suit the beat's role (hook, stakes, ...);
  * strong penalty for designs used in the last 6 videos, milder up to 15, and for
    families used in the last 2 videos; never the same family twice in one video;
  * a seeded jitter, so equal candidates rotate between videos deterministically.

Labels come from the beat itself (subject / key terms / its own words), never invented.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# How each family takes labels from the beat:
#   phrases: key terms of the beat become the node labels (structure is generic)
#   words:   consecutive words of the narration become the tokens
#   head:    only the headline label comes from the beat; the rest is the design's own
#            illustrative wording (its structure has fixed meaning: GPU tiers, robot parts...)
#   fixed:   the design's illustrative wording only
LABEL_MODES = {
    "graph_net": "phrases", "feedback_cycle": "phrases", "steps": "phrases", "chevrons": "phrases",
    "venn": "phrases",
    "token_conveyor": "words", "attention_arcs": "words",
    "prob_bars": "fixed", "heatmap": "fixed", "wave_signal": "fixed", "gpu_hierarchy": "fixed",
    "denoise": "fixed",
}
GENERIC_FAMILIES = {"steps", "chevrons", "spotlight", "before_after"}

ROLE_BONUS = {
    "hook": {"spotlight": 1.5, "before_after": 1.5, "gauge": 1.0, "balance": 1.0, "time_saved": 1.0,
             "growth": 1.0, "safety_guard": 0.8, "robot_scene": 0.8},
    "stakes": {"before_after": 1.5, "balance": 1.2, "gauge": 1.0, "time_saved": 1.0, "funnel": 0.6,
               "spotlight": 0.6, "gpu_hierarchy": 0.6},
    "key_idea": {"spotlight": 1.0, "venn": 1.0, "feedback_cycle": 0.8, "embedding_space": 0.8,
                 "attention_arcs": 0.8, "graph_net": 0.6, "layer_tower": 0.6},
    "how_it_works": {"steps": 1.5, "chevrons": 1.2, "feedback_cycle": 1.0, "token_conveyor": 0.8,
                     "retrieval": 0.8, "draft_verify": 0.8, "gate_router": 0.8, "split_merge": 0.8,
                     "tool_use": 0.8, "neural_layers": 0.6, "queue_batch": 0.6},
    "proof": {"trend_curve": 1.2, "gauge": 1.0, "growth": 1.0, "time_saved": 1.0, "before_after": 0.8,
              "funnel": 0.4},
}

# Everyday or very broad words: they hint at a topic but do not decide it on their own
# ("search a library", "independent samples"). One specific keyword, or three of these,
# is needed before a topic-specific family is used.
WEAK_KEYWORDS = {
    # comparison / sequence words
    "before", "after", "new", "old", "previous", "traditional", "versus", "compare", "step", "steps",
    "stage", "stages", "process", "procedure", "phase", "workflow", "sequence", "progress", "method",
    "flow", "pipeline", "framework", "system", "overview", "produces", "transforms", "turns into",
    # everyday words that also have a technical meaning
    "time", "data", "text", "space", "input", "value", "score", "level", "levels", "best", "key",
    "important", "different", "unique", "focus", "select", "choose", "chosen", "map", "path", "search",
    "sample", "samples", "scale", "scales", "scaling", "compute", "cost", "test", "check", "checks",
    "game", "signal", "physical", "visual", "view", "views", "scene", "deep", "hit", "miss", "plan",
    "planning", "goal", "explore", "stack", "stacked", "filter", "filters", "rank", "network", "stream",
    "split", "speed", "fast", "faster", "slow", "quick", "improve", "improves", "better", "grow",
    "grows", "growth", "efficiency", "accuracy", "boost", "reduce", "save", "budget", "power", "energy",
    "generate", "generation", "image", "images", "render", "action", "actions", "control", "task",
    "tool", "tools", "agent", "context", "word", "words", "memory", "store", "stored", "page", "buffer",
    "slot", "slots", "loop", "cycle", "layer", "layers", "hidden", "weights", "node", "nodes", "edge",
    "edges", "link", "connected", "tier", "inside", "common", "shared", "combine", "combines", "merge",
    "blend", "overlap", "parallel", "average", "fork", "join", "branches", "branch", "queue", "wait",
    "waiting", "users", "load", "deploy", "server", "wave", "sound", "listen", "speak", "voice",
    "examples", "collect", "benchmark", "vote", "judge", "proof", "validate", "accept", "reject",
    "propose", "proposal", "narrow", "few", "candidates", "retrieve", "index", "fetch", "sources",
    "knowledge", "lookup", "iterate", "iteration", "retry", "refine", "foundation", "built on", "subset",
    "union", "unify", "unified", "hybrid", "special case", "price", "pay", "worth", "sacrifice",
    "heavier", "lighter", "outweigh", "compromise", "balance", "route", "journey", "travel",
    "directions", "trajectory", "arm", "likely", "chance", "guess", "predict", "prediction",
    "confidence", "message", "messages", "history", "window", "remember", "forget", "switch",
    "conditional", "assign", "requests", "traffic", "team", "roles", "worker", "manager", "society",
    "delegate", "coordinate", "execute", "safe", "defense", "guard", "security", "robust", "protect",
    "risk", "seconds", "hours", "minutes", "delay", "instant", "winner", "standout", "critical",
    "outlier", "rising", "momentum", "accelerate", "compound", "options", "decision", "chain",
    "meaning", "distance", "similar", "trend", "training", "law", "reuse", "overlap", "workers",
    "smaller", "shrink", "cheaper", "efficient", "relate", "relationship", "correlation", "level",
    "label", "labels", "music", "policy", "adversarial", "replaces", "distribution",
}
STRONG_WEIGHT, WEAK_WEIGHT, MIN_TOPIC_SCORE = 2.0, 0.75, 2.0

RECENT_STRONG = 6     # videos: a design seen this recently is almost never reused
RECENT_MILD = 15
FAMILY_RECENT = 2

_WORD = re.compile(r"[a-z0-9][a-z0-9'\-]*")
_SPOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def _beat_text(beat: Dict[str, Any]) -> str:
    svo = beat.get("svo_action") or {}
    hl = beat.get("highlight_words") or {}
    parts = [beat.get("text", ""), beat.get("visual_focus", ""), beat.get("headline", ""),
             svo.get("subject", ""), svo.get("action_verb", ""), svo.get("direct_object", ""),
             " ".join(k for k in (hl.keys() if isinstance(hl, dict) else hl) if isinstance(k, str))]
    return " ".join(str(p or "") for p in parts).lower()


def _matched(keywords: Iterable[str], text: str, words: Set[str]) -> List[str]:
    found = []
    for k in keywords:
        k = k.lower()
        if " " in k or "-" in k:
            if re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", text):
                found.append(k)
        elif k in words or (k + "s") in words or (k + "es") in words:
            found.append(k)
    return found


def keyword_hits(keywords: Iterable[str], text: str, words: Optional[Set[str]] = None) -> int:
    words = words if words is not None else set(_WORD.findall(text))
    return len(_matched(keywords, text, words))


def keyword_score(keywords: Iterable[str], text: str, words: Optional[Set[str]] = None,
                  focus: str = "") -> float:
    """Specific keywords count fully; everyday words (WEAK_KEYWORDS) count a little; a keyword
    that is also in the beat's visual focus (what the shot should show) counts 1.5x."""
    words = words if words is not None else set(_WORD.findall(text))
    focus_words = set(_WORD.findall(focus))
    total = 0.0
    for k in _matched(keywords, text, words):
        w = WEAK_WEIGHT if k in WEAK_KEYWORDS else STRONG_WEIGHT
        if focus and _matched([k], focus, focus_words):
            w *= 1.5
        total += w
    return total


def _clean(s: Any, n: int = 22) -> str:
    s = re.sub(r"[_\s]+", " ", str(s or "")).strip(" .,:;!?\"'")
    if len(s) > n:
        s = s[:n].rsplit(" ", 1)[0] if " " in s[:n] else s[:n]
    return s


def labels_for_beat(beat: Dict[str, Any], mode: str, topic: str = "") -> List[str]:
    """Labels for a gallery design, all taken from the beat (or its topic)."""
    from pipeline.layout_params import beat_roles
    r = beat_roles(beat, topic)
    head = _clean(r.get("SUBJ") or r.get("TOPIC") or topic)
    if mode == "fixed":
        return []
    if mode == "head":
        return [head] if head else []
    if mode == "words":
        spoken = [w for w in _SPOKEN.findall(str(beat.get("text", "")))]
        run: List[str] = []
        for i in range(max(1, len(spoken) - 4)):
            window = spoken[i:i + 5]
            if len(window) == 5 and all(len(w) <= 9 for w in window):
                run = window
                break
        if not run:
            run = [w[:9] for w in spoken[:5]]
        return ([head] if head else [""]) + run
    out: List[str] = []
    for key in ("SUBJ", "H1", "H2", "OBJ", "H3", "ACTION"):
        v = _clean(r.get(key))
        if v and v.lower() not in {x.lower() for x in out}:
            out.append(v)
    return out


def history_ages(history: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """{design key: videos ago}, {family: videos ago} (1 = the previous video)."""
    from manim_engine.primitives.diagram_gallery import GALLERY
    design_age: Dict[str, int] = {}
    family_age: Dict[str, int] = {}
    for ago, h in enumerate(reversed(list(history)), start=1):
        for layout in (h.get("layouts") or {}).values():
            if layout in GALLERY:
                design_age.setdefault(layout, ago)
                family_age.setdefault(GALLERY[layout].family, ago)
    return design_age, family_age


def pick_gallery_design(beat: Dict[str, Any], role: str, design_age: Dict[str, int],
                        family_age: Dict[str, int], used_families: Set[str], seed: int,
                        beat_id: int = 0) -> Optional[str]:
    from manim_engine.primitives.diagram_gallery import GALLERY
    text = _beat_text(beat)
    words = set(_WORD.findall(text))
    focus = str(beat.get("visual_focus") or "").lower()
    rng = random.Random(f"{seed}:{beat_id}")
    family_score: Dict[str, float] = {}
    best: Optional[Tuple[float, str]] = None
    for key in sorted(GALLERY):
        d = GALLERY[key]
        if d.family in used_families:
            continue
        if d.family not in family_score:
            family_score[d.family] = keyword_score(d.keywords, text, words, focus)
        match = family_score[d.family]
        if match < MIN_TOPIC_SCORE and d.family not in GENERIC_FAMILIES:
            continue
        score = 1.5 * min(match, 6.0) + ROLE_BONUS.get(role, {}).get(d.family, 0.0)
        age = design_age.get(key)
        if age is not None:
            score -= 8.0 if age <= RECENT_STRONG else (3.0 if age <= RECENT_MILD else 0.0)
        fage = family_age.get(d.family)
        if fage is not None and fage <= FAMILY_RECENT:
            score -= 2.5
        score += rng.uniform(0.0, 1.2)
        if best is None or score > best[0]:
            best = (score, key)
    return best[1] if best else None


def gallery_blueprint(key: str, beat: Dict[str, Any], title: str, sub: str, accent: str,
                      topic: str = "") -> Dict[str, Any]:
    from manim_engine.primitives.diagram_gallery import GALLERY
    d = GALLERY[key]
    labels = labels_for_beat(beat, LABEL_MODES.get(d.family, "head"), topic)
    return {"layout": key, "title": title, "sub": sub, "accent_color": accent, "params": {"labels": labels},
            "gallery_family": d.family}
