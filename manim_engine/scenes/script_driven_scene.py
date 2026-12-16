"""
The Model Verse — Script-Driven Dynamic Scene (Visual Engine 3.0)
Choreographs bespoke, script-generated vector illustrations and procedural kinetic motion.
Each beat visually explains the narrative and physical analogy directly, eliminating repetitive
monolithic templates and circular score gauges.
"""

import os
import sys
import json
import re
import importlib.util
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
import manim_engine.pillow_compat
from manim import *

from pipeline.config import (
    VIDEO_WIDTH, VIDEO_HEIGHT, FRAME_WIDTH, FRAME_HEIGHT, BG_CARBON,
    FONT_HELVETICA, CHANNEL_NAME, CHANNEL_HANDLE, CHANNEL_TAGLINE
)
from manim_engine.primitives.typography import CleanText, clean_text, word_safe_truncate, trim_words

# Alias Text -> CleanText so HUD headers and brand watermarks render with flawless subpixel typography
Text = CleanText

# 9:16 vertical video dimensions
config.pixel_width = VIDEO_WIDTH
config.pixel_height = VIDEO_HEIGHT
config.frame_width = FRAME_WIDTH
config.frame_height = FRAME_HEIGHT
config.background_color = BG_CARBON

from manim_engine.scheduler import KineticScheduler
from manim_engine.primitives.outro_card import create_chalkboard_brand_outro
from manim_engine.primitives.script_motifs import (
    MOTIF_REGISTRY,
    create_script_motif
)
from manim_engine.controllers import SpotlightStagingController, KineticCameraController
from manim_engine.primitives.particles import create_formula_sparkle_burst, create_formula_halo_pulse


# Per-video colour themes. The brand background stays; grid, accents, the hook card and the
# caption highlight change from video to video so consecutive uploads do not look identical.
SCENE_THEMES = [
    {"name": "cyan",   "grid": "#38BDF8", "dot": "#2D3748", "accent": "#38BDF8", "word": "#FDE047", "bg": "#0A0D14"},
    {"name": "mint",   "grid": "#34D399", "dot": "#27363A", "accent": "#34D399", "word": "#FDE047", "bg": "#0A0E12"},
    {"name": "amber",  "grid": "#F59E0B", "dot": "#3A3326", "accent": "#F59E0B", "word": "#38BDF8", "bg": "#0D0C10"},
    {"name": "violet", "grid": "#A78BFA", "dot": "#2F2B45", "accent": "#A78BFA", "word": "#FDE047", "bg": "#0C0B14"},
    {"name": "rose",   "grid": "#FB7185", "dot": "#3A2A33", "accent": "#FB7185", "word": "#FDE047", "bg": "#0D0B11"},
]
ROLE_BY_POSITION = {1: "hook", 2: "stakes", 3: "key_idea", 4: "how_it_works", 5: "proof", 6: "loop_close"}


class ScriptDrivenScene(MovingCameraScene):
    """
    Intelligent Script-Driven Visual Engine (Visual Engine 7.0).
    Directly binds bespoke vector designs and procedural geometric motifs to voiceover beats,
    with cognitive spotlight staging (100% focal illumination / 20% background dimming)
    and continuous kinetic camera breathing with punch-in zooms to eliminate static screens.
    """

    def construct(self):
        # 1. Load active specification & controllers
        self.spec = self.load_spec()
        # Figures that beats already request explicitly are reserved up front, so the
        # rotation in _next_paper_figure never hands the same figure to an earlier beat.
        self._used_figure_paths = set()
        for _b in self.spec.get("beats", []):
            _bp = _b.get("visual_blueprint") if isinstance(_b.get("visual_blueprint"), dict) else {}
            for _src in (_b, _b.get("motif_params") or {}, _bp, _bp.get("params") or {}):
                for _k in ("svg_path", "image_path", "paper_figure_path"):
                    if isinstance(_src, dict) and _src.get(_k):
                        self._used_figure_paths.add(str(_src[_k]))
        # Preview mode (scripts/preview_beats.py): render only some beats, shifting the
        # clock so the first previewed beat starts at t=0.
        self.preview_beats = self._parse_preview_beats()
        self.time_offset = self._preview_time_offset()
        self.scheduler = KineticScheduler(self.spec)
        self.spotlight_controller = SpotlightStagingController()
        self.kinetic_camera = KineticCameraController()

        import hashlib
        _seed = int(hashlib.sha1(str(self.spec.get("id", "short")).encode("utf-8")).hexdigest()[:8], 16)
        self.theme = SCENE_THEMES[_seed % len(SCENE_THEMES)]

        # 2. Setup 3b1b Chalkboard Canvas (#0A0D14 + dot matrix lattice)
        self.setup_chalkboard()

        # 3. Setup Persistent Brand Header & Formula Tray
        self.current_formula_mobj = None
        self.current_motif = None
        self.active_auxiliary_mobjects = []
        self.setup_header()

        # 3.5 Setup Synchronized Kinetic Subtitle Pill
        self.setup_kinetic_captions()

        # 3.6 On-screen hook card for the first ~2 seconds (keyword + open loop)
        self.setup_hook_card()

        # 4. Choreograph Each Beat with Script-Driven Visuals
        self.play_script_driven_choreography()

        # 5. Outro Brand Signature (skipped when previewing selected beats only)
        total_beats = len(self.spec.get("beats", []))
        if not self.preview_beats or total_beats in self.preview_beats:
            self.play_brand_outro()

    # ------------------------------------------------------------------ preview helpers

    def _parse_preview_beats(self) -> set:
        raw = os.environ.get("PREVIEW_BEATS", "").strip()
        if not raw:
            return set()
        out = set()
        for part in raw.split(","):
            part = part.strip()
            if part.isdigit():
                out.add(int(part))
        return out

    def _preview_time_offset(self) -> float:
        if not self.preview_beats:
            return 0.0
        starts = [float(b.get("start", 0.0)) for b in self.spec.get("beats", [])
                  if b.get("beat_id") in self.preview_beats and b.get("start") is not None]
        return min(starts) if starts else 0.0

    def use_timeline_engine(self) -> bool:
        """ANIMATION_ENGINE=legacy restores the old fade / pulse / breathing choreography."""
        return os.environ.get("ANIMATION_ENGINE", "timeline").strip().lower() != "legacy"

    # ------------------------------------------------------------------ word-synced choreography

    def play_timeline_beat(self, b: Dict[str, Any], beat_id: int, motif: Mobject,
                           beat_start: float, beat_end: float):
        """
        Plays one beat as a word-synced build:
          1. the diagram is fitted to the safe area (bigger) and VLM-critic patches applied,
          2. its build steps are revealed when the narration mentions them,
          3. the key element is emphasised on the anchor word (signal flow + outline),
          4. everything holds still in between and is cleared in the last ~0.35s.
        Times in the spec are audio times; self.time_offset shifts them in preview mode.
        """
        from manim_engine.choreography.timeline import plan_beat_timeline
        from manim_engine.choreography.builders import (
            get_build_steps, reveal_step, focus_animation, fit_to_safe_area, apply_layout_override
        )

        self._safe_reset_camera()
        persistent = set(self.mobjects)  # background, header, caption pill, ...

        tray = self._build_formula_tray_mobject(beat_id)
        has_formula = tray is not None and len(tray) > 0

        fit_to_safe_area(motif, has_formula)
        overrides = (self.spec.get("layout_overrides") or {}).get(str(beat_id), {}) or {}
        apply_layout_override(motif, overrides.get("hero_visual"))
        if has_formula:
            apply_layout_override(tray, overrides.get("math_formula"))

        steps = get_build_steps(motif)
        events = plan_beat_timeline(
            beat_start=beat_start,
            beat_end=beat_end,
            step_cues=[s.cues for s in steps],
            word_timings=b.get("word_timings") or [],
            anchor_word=(b.get("svo_action") or {}).get("anchor_word"),
            has_formula=has_formula,
            has_focus=True,
        )
        summary = ", ".join(
            f"{e.kind}{e.index if e.kind == 'step' else ''}@{e.time:.2f}" + (f"('{e.cue}')" if e.cue else "")
            for e in events
        )
        print(f"   🎞️ [Timeline] Beat {beat_id}: {len(steps)} build steps | {summary}")

        last_step_index = max((e.index for e in events if e.kind == "step"), default=0)
        motion_started = False
        frame = 1.0 / max(1.0, float(config.frame_rate))

        for ev in events:
            target = ev.time - self.time_offset
            now = self.renderer.time
            if target - now > frame:
                self.wait(target - now)

            try:
                if ev.kind == "step":
                    anims = [reveal_step(steps[ev.index], ev.run_time)]
                    if ev.with_formula and has_formula:
                        anims.append(FadeIn(tray, shift=UP * 0.12))
                    self.play(*anims, run_time=ev.run_time)
                    if ev.index == last_step_index and not motion_started and hasattr(motif, "start_continuous_motion"):
                        motif.start_continuous_motion()
                        motion_started = True
                    elif not hasattr(motif, "start_continuous_motion") and hasattr(type(motif), "start_live_motion"):
                        # Keep the diagram alive between cues: packets flow along the arrows
                        # that are on screen now (or a focus cursor tours bars/grids/stacks).
                        live = motif.start_live_motion(set(self.get_mobject_family_members()))
                        if live is not None and len(live.submobjects) > 0:
                            self.add(*live.submobjects)
                elif ev.kind == "focus":
                    self.play(focus_animation(motif, ev.run_time), run_time=ev.run_time)
                elif ev.kind == "exit":
                    if motion_started and hasattr(motif, "stop_continuous_motion"):
                        motif.stop_continuous_motion()
                    if hasattr(type(motif), "stop_live_motion"):
                        motif.stop_live_motion()
                    to_clear = [m for m in self.mobjects if m not in persistent]
                    if to_clear:
                        self.play(*[FadeOut(m) for m in to_clear], run_time=ev.run_time)
                        self.remove(*to_clear)
            except Exception as e:
                print(f"⚠️ [Timeline] Beat {beat_id} {ev.kind} event failed: {e}")
                if ev.kind == "step":
                    # Never leave a step invisible: show its mobjects directly.
                    for m in steps[ev.index].mobjects:
                        if m not in self.mobjects:
                            self.add(m)
                    if ev.with_formula and has_formula and tray not in self.mobjects:
                        self.add(tray)

        # Safety: nothing from this beat may leak into the next one.
        leftovers = [m for m in self.mobjects if m not in persistent]
        if leftovers:
            self.remove(*leftovers)
        self.current_motif = None
        self.current_formula_mobj = None

        remaining = (beat_end - self.time_offset) - self.renderer.time
        if remaining > frame:
            self.wait(remaining)

    def _next_paper_figure(self, figure_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Pick the requested figure, else the best-ranked figure not yet shown in this video."""
        if not hasattr(self, "_used_figure_paths"):
            self._used_figure_paths = set()
        figures = [f for f in (self.spec.get("paper_figures") or []) if isinstance(f, dict)]

        def on_disk(f: Dict[str, Any]) -> bool:
            return any(f.get(k) and os.path.exists(str(f.get(k))) for k in ("svg_path", "image_path"))

        def paths(f: Dict[str, Any]) -> set:
            return {str(f.get(k)) for k in ("svg_path", "image_path") if f.get(k)}

        available = [f for f in figures if on_disk(f)] or figures
        if not available:
            return None
        if figure_id:
            for f in available:
                if f.get("figure_id") == figure_id:
                    return f
        unused = [f for f in available if not (paths(f) & self._used_figure_paths)]
        if unused:
            return unused[0]
        # Every figure already shown once: cycle instead of repeating #1.
        self._figure_cycle = getattr(self, "_figure_cycle", -1) + 1
        return available[self._figure_cycle % len(available)]

    def track_auxiliary_mobject(self, *mobjects: Any):
        """Registers transient/auxiliary mobjects (particles, halos, overlays) to be cleaned up at beat exit."""
        for m in mobjects:
            if m is None:
                continue
            if isinstance(m, (list, tuple, set)):
                for item in m:
                    self.track_auxiliary_mobject(item)
            elif isinstance(m, Mobject):
                if m not in self.active_auxiliary_mobjects:
                    self.active_auxiliary_mobjects.append(m)

    def _safe_reset_camera(self):
        """Safely resets camera frame to default 9:16 mobile canvas dimensions if camera is initialized."""
        try:
            if hasattr(self, "renderer") and hasattr(self.renderer, "camera") and hasattr(self.renderer.camera, "frame"):
                self.camera.frame.set(width=FRAME_WIDTH, height=FRAME_HEIGHT).move_to(ORIGIN)
        except Exception:
            pass

    def load_spec(self) -> Dict[str, Any]:
        """Loads active spec from ACTIVE_SPEC_PATH or latest generated template."""
        spec_path = os.environ.get("ACTIVE_SPEC_PATH")
        spec_data = {}
        if spec_path and os.path.exists(spec_path):
            try:
                with open(spec_path, "r", encoding="utf-8") as f:
                    spec_data = json.load(f)
            except Exception as e:
                print(f"⚠️ Error loading ACTIVE_SPEC_PATH '{spec_path}': {e}")

        if not spec_data:
            templates = list((PROJECT_ROOT / "pipeline" / "templates").glob("*.json"))
            if templates:
                with open(templates[0], "r", encoding="utf-8") as f:
                    spec_data = json.load(f)

        return spec_data

    def setup_chalkboard(self):
        """Constructs the signature 3Blue1Brown carbon chalkboard with architectural matrix depth (Depth Layer 1)."""
        theme = getattr(self, "theme", SCENE_THEMES[0])
        self.camera.background_color = theme["bg"]
        bg_group = VGroup()

        # Subtle architectural coordinate grid lines
        grid_lines = VGroup()
        for x in np.arange(-3.6, 3.7, 1.8):
            grid_lines.add(Line([x, -7.0, 0], [x, 7.0, 0], stroke_width=0.75, stroke_opacity=0.07, color=theme["grid"]))
        for y in np.arange(-6.0, 6.1, 1.8):
            grid_lines.add(Line([-4.0, y, 0], [4.0, y, 0], stroke_width=0.75, stroke_opacity=0.07, color=theme["grid"]))
        bg_group.add(grid_lines)

        # Dot matrix lattice
        dots = VGroup()
        for x in np.arange(-3.6, 3.7, 0.9):
            for y in np.arange(-6.0, 6.1, 0.9):
                dots.add(Dot(point=[x, y, 0], radius=0.016, color=theme["dot"], fill_opacity=0.38))
        bg_group.add(dots)

        # Ambient corner crosshairs / telemetry ticks
        crosshairs = VGroup()
        for cx, cy in [(-3.6, 6.2), (3.6, 6.2), (-3.6, -6.2), (3.6, -6.2)]:
            ch = VGroup(
                Line([cx - 0.2, cy, 0], [cx + 0.2, cy, 0], stroke_width=1.0, stroke_opacity=0.25, color="#64748B"),
                Line([cx, cy - 0.2, 0], [cx, cy + 0.2, 0], stroke_width=1.0, stroke_opacity=0.25, color="#64748B")
            )
            crosshairs.add(ch)
        bg_group.add(crosshairs)

        bg_group.set_z_index(-10)
        self.dots = bg_group
        self.add(self.dots)

    def setup_header(self):
        """Places branded series banner in topmost safe zone (Depth Layer 3)."""
        from pipeline.config import resolve_track, TRACK_METADATA, TRACK_ACADEMIC
        track = resolve_track(self.spec.get("category"))
        badge = TRACK_METADATA.get(track, TRACK_METADATA[TRACK_ACADEMIC])["badge"]

        # Pill banner behind badge
        badge_txt = clean_text(badge, font_size=13, font=FONT_HELVETICA, color="#38BDF8", weight=BOLD)
        badge_pill = RoundedRectangle(
            corner_radius=0.1,
            width=badge_txt.width + 0.35,
            height=0.34,
            color="#0284C7",
            stroke_width=1.2,
            fill_color="#082F49",
            fill_opacity=0.85
        )
        badge_grp = VGroup(badge_pill, badge_txt)

        brand_txt = clean_text((CHANNEL_NAME or "machinoAI").upper(), font_size=18, font=FONT_HELVETICA, color="#10B981", weight=BOLD)
        divider = clean_text(" // ", font_size=15, font=FONT_HELVETICA, color="#475569")

        watermark = VGroup(brand_txt, divider, badge_grp).arrange(RIGHT, buff=0.14).move_to([0, 7.1, 0])
        self.header_group = watermark
        self.header_group.set_z_index(50)
        def update_header(mob, dt):
            cam_center = self.camera.frame.get_center()
            mob.move_to([cam_center[0], cam_center[1] + 7.1, 0])
        self.header_group.add_updater(update_header)
        self.add(self.header_group)

    def setup_kinetic_captions(self):
        """Constructs dynamically updating kinetic subtitle pill positioned at y = -3.85 (Depth Layer 3)."""
        try:
            from pipeline.subtitle_generator import generate_phrase_chunks
            self.caption_chunks = generate_phrase_chunks(self.spec.get("beats", []))
        except Exception as e:
            print(f"⚠️ Kinetic subtitle setup notice: {e}")
            self.caption_chunks = []

        self.caption_target_y = -3.45
        self.caption_container = VGroup().move_to([0, self.caption_target_y, 0])
        self.caption_container.set_z_index(60)
        self.add(self.caption_container)

        if not self.caption_chunks:
            return

        self.current_caption_idx = -1
        theme = getattr(self, "theme", SCENE_THEMES[0])
        self._caption_state = {"glyph_ranges": [], "words": [], "txt": None, "active": -2}

        def _glyph_ranges(text: str, n_glyphs: int):
            """Map each word to its glyph slice. Depending on the Manim version, Text keeps
            spaces as empty glyphs (one submobject per character) or drops them."""
            ranges = []
            if n_glyphs == len(text):
                for m in re.finditer(r"\S+", text):
                    ranges.append((m.start(), m.end()))
                return ranges
            pos = 0
            for w in text.split():
                ranges.append((pos, pos + len(w)))
                pos += len(w)
            return ranges if pos == n_glyphs else []

        def update_caption(mob, dt):
            t = self.renderer.time + getattr(self, "time_offset", 0.0)
            matched = False
            for i, c in enumerate(self.caption_chunks):
                if c["start"] <= t < c["end"]:
                    matched = True
                    if self.current_caption_idx != i:
                        self.current_caption_idx = i
                        raw_text = c["text"]
                        txt = Text(
                            raw_text,
                            font=FONT_HELVETICA,
                            font_size=19,
                            weight=BOLD,
                            color="#94A3B8",
                            disable_ligatures=True,  # one glyph per character, so words map to glyph slices
                        )
                        if txt.width > 6.0:
                            txt.scale_to_fit_width(6.0)
                        pill_w = min(6.5, txt.width + 0.65)
                        pill_h = 0.72
                        bg = RoundedRectangle(
                            corner_radius=0.18,
                            width=pill_w,
                            height=pill_h,
                            fill_color="#080C14",
                            fill_opacity=0.92,
                            stroke_color="#334155",
                            stroke_width=1.4
                        )
                        cam_center = self.camera.frame.get_center()
                        VGroup(bg, txt).move_to([cam_center[0], cam_center[1] + self.caption_target_y, 0]).set_z_index(60)
                        # Swap children directly (become() re-aligns families, which breaks
                        # per-glyph colouring when chunks have different lengths).
                        mob.remove(*mob.submobjects)
                        mob.add(bg, txt)
                        live_txt = txt
                        self._caption_state = {
                            "glyph_ranges": _glyph_ranges(raw_text, len(live_txt.submobjects)) if live_txt is not None else [],
                            "words": c.get("words") or [],
                            "txt": live_txt,
                            "active": -2,
                            "highlight": c.get("highlight_word", ""),
                        }
                        if not self._caption_state["glyph_ranges"] and live_txt is not None:
                            live_txt.set_color(WHITE)  # glyph mapping failed: plain white captions
                    # Word-by-word highlight: spoken words white, the current word in the theme
                    # colour, upcoming words dimmed.
                    st = self._caption_state
                    ranges, words, live_txt = st["glyph_ranges"], st["words"], st["txt"]
                    if ranges and live_txt is not None:
                        if words and len(words) == len(ranges):
                            active = -1
                            for wi, w in enumerate(words):
                                if t >= float(w.get("start", 0.0)) - 0.04:
                                    active = wi
                        else:
                            frac = (t - c["start"]) / max(0.05, c["end"] - c["start"])
                            active = min(len(ranges) - 1, int(frac * len(ranges)))
                        if active != st["active"]:
                            st["active"] = active
                            for wi, (g0, g1) in enumerate(ranges):
                                color = WHITE if wi < active else ("#94A3B8" if wi > active else theme["word"])
                                for g in live_txt.submobjects[g0:g1]:
                                    g.set_color(color)
                    break

            if not matched and self.current_caption_idx != -1:
                self.current_caption_idx = -1
                mob.remove(*mob.submobjects)

        self.caption_container.add_updater(update_caption)

    def _beat_role(self, beat_id: int) -> str:
        for i, b in enumerate(self.spec.get("beats", []), start=1):
            if b.get("beat_id", i) == beat_id:
                role = str(b.get("role") or "").strip().lower()
                if role:
                    return role
        return ROLE_BY_POSITION.get(beat_id, "how_it_works")

    def _is_proof_beat(self, beat_id: int) -> bool:
        return self._beat_role(beat_id) == "proof"

    def setup_hook_card(self, show_until: float = 1.9):
        """
        Big on-screen hook for the first ~2 seconds: the keyword viewers (and search) read
        before the diagram takes over. Driven by an updater on the audio clock, so it never
        delays the beat timeline; the diagram builds underneath a dimming scrim.
        """
        packaging = self.spec.get("packaging") if isinstance(self.spec.get("packaging"), dict) else {}
        text = str(packaging.get("on_screen_hook") or self.spec.get("hook_tag") or "").strip()
        if not text or getattr(self, "time_offset", 0.0) > 0.5:
            return
        theme = getattr(self, "theme", SCENE_THEMES[0])
        words = text.upper().split()
        lines, cur = [], ""
        for w in words:  # at most ~14 characters per line, 3 lines
            if cur and len(cur) + 1 + len(w) > 14:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            lines.append(cur)
        lines = lines[:3]
        title = VGroup(*[
            Text(line, font=FONT_HELVETICA, font_size=54, weight=BOLD,
                 color=(theme["accent"] if k == len(lines) - 1 else WHITE))
            for k, line in enumerate(lines)
        ]).arrange(DOWN, buff=0.22)
        if title.width > 7.4:
            title.scale_to_fit_width(7.4)
        bar = Rectangle(width=min(7.6, title.width + 0.4), height=0.08, fill_color=theme["accent"],
                        fill_opacity=1.0, stroke_width=0).next_to(title, DOWN, buff=0.35)
        scrim = Rectangle(width=9.4, height=10.0, fill_color=theme["bg"], fill_opacity=0.9,
                          stroke_width=0).move_to([0, 1.4, 0])
        card = VGroup(scrim, VGroup(title, bar).move_to([0, 1.6, 0]))
        card.set_z_index(70)
        state = {"scale": 1.0}

        def _alpha(t: float) -> float:
            if t < 0.18:
                return t / 0.18
            if t < show_until - 0.35:
                return 1.0
            return max(0.0, (show_until - t) / 0.35)

        def _update(mob, dt):
            t = self.renderer.time + getattr(self, "time_offset", 0.0)
            a = _alpha(t)
            mob[0].set_fill(opacity=0.9 * a)
            mob[1].set_opacity(a)
            # small pop-in, then a slow push
            target = 0.92 + 0.08 * min(1.0, t / 0.18) + 0.03 * min(1.0, t / show_until)
            mob[1].scale(target / state["scale"])
            state["scale"] = target

        card.add_updater(_update)
        _update(card, 0.0)
        self.add(card)
        self.hook_card = card

    def get_beat_duration(self, beat_id: int, default_dur: float = 6.0) -> float:
        """Calculates duration allotted to the specific beat."""
        for b in self.spec.get("beats", []):
            if b.get("beat_id") == beat_id:
                if "slot_duration" in b:
                    return float(b["slot_duration"])
                if "audio_duration" in b:
                    return float(b["audio_duration"]) + 0.35
                if "duration" in b:
                    return float(b["duration"])
        return default_dur

    def _build_formula_tray_mobject(self, beat_id: int) -> Optional[VGroup]:
        """
        Constructs the math formula badge for the given beat if an authentic formula exists.
        Renders inside a sleek frosted capsule positioned safely at y = -2.6 (Depth Layer 2),
        eliminating clutter and overlapping with subtitles or diagram motifs.
        Returns None if no formula exists for this beat.
        """
        # The benchmark composition already owns the lower third with its
        # metric, bars, delta badge, and synchronized narration caption.
        # A second formula tray there creates an avoidable collision and
        # repeats the same quantitative claim, so reserve Beat 5 for the
        # benchmark visual only.
        if self._is_proof_beat(beat_id):
            return None

        formulas = self.spec.get("math_formulas", [])
        matching_formula = None
        for f in formulas:
            if f.get("beat_id") == beat_id:
                matching_formula = f
                break

        if not matching_formula and beat_id <= len(formulas):
            candidate = formulas[beat_id - 1]
            if "beat_id" not in candidate:
                matching_formula = candidate

        if not matching_formula:
            return None

        math_mobj = None
        # Check for pre-rendered SVG math
        svg_filename = matching_formula.get("svg_filename") or matching_formula.get("filename") or ""
        svg_path = PROJECT_ROOT / "public" / "math_svgs" / svg_filename if svg_filename else None

        # Render on-the-fly via matplotlib mathtext if file is missing from disk
        if svg_filename and (not svg_path or not svg_path.exists()):
            latex_code = matching_formula.get("latex", "")
            if latex_code:
                try:
                    from scripts.generate_math_svgs import render_math_to_svg
                    render_math_to_svg(latex_code, svg_filename, fontsize=matching_formula.get("fontsize", 24))
                except Exception as e:
                    print(f"⚠️ On-the-fly math SVG generation failed: {e}")

        if svg_path and svg_path.exists():
            try:
                math_mobj = SVGMobject(str(svg_path))
                math_mobj.set_color_by_gradient("#38BDF8", "#34D399")
                if math_mobj.width > 5.5:
                    math_mobj.scale_to_fit_width(5.5)
                if math_mobj.height > 0.8:
                    math_mobj.scale_to_fit_height(0.8)
            except Exception:
                math_mobj = None

        if math_mobj is None:
            latex_code = matching_formula.get("latex", "")
            if latex_code:
                clean_tex = latex_code.strip().strip("$")
                clean_tex = clean_tex.replace(r"\implies", r"\to").replace(r"\iff", r"\leftrightarrow")
                clean_tex = clean_tex.replace(r"\ge ", r"\geq ").replace(r"\le ", r"\leq ")
                try:
                    math_mobj = MathTex(clean_tex, font_size=24, color="#38BDF8")
                    if math_mobj.width > 5.5:
                        math_mobj.scale_to_fit_width(5.5)
                    if math_mobj.height > 0.8:
                        math_mobj.scale_to_fit_height(0.8)
                except Exception:
                    try:
                        from manim_engine.primitives.typography import CleanText
                        # Never expose raw TeX source in a finished video.
                        # This fallback is intentionally human-readable when
                        # a third-party math parser rejects a formula.
                        readable = clean_tex
                        readable = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", readable)
                        readable = re.sub(r"\\text\{([^{}]*)\}", r"\1", readable)
                        readable = re.sub(r"\\(?:mathbb|mathbf|mathcal)\{([^{}]*)\}", r"\1", readable)
                        readable = readable.replace(r"\times", "×").replace(r"\geq", "≥").replace(r"\leq", "≤")
                        readable = readable.replace(r"\rightarrow", "→").replace(r"\to", "→")
                        readable = readable.replace("{", "").replace("}", "").replace("\\", "")
                        math_mobj = CleanText(readable[:42], font_size=16, color="#38BDF8")
                        if math_mobj.width > 5.5:
                            math_mobj.scale_to_fit_width(5.5)
                    except Exception:
                        math_mobj = None

        if math_mobj is None:
            return None

        # Wrap authentic formula in frosted glass capsule
        pill_w = min(6.4, max(3.5, math_mobj.width + 0.6))
        pill_h = min(0.9, max(0.65, math_mobj.height + 0.25))
        capsule_bg = RoundedRectangle(
            corner_radius=0.16,
            width=pill_w,
            height=pill_h,
            fill_color="#080C14",
            fill_opacity=0.92,
            stroke_color="#0284C7",
            stroke_width=1.2
        )
        tray_group = VGroup(capsule_bg, math_mobj)
        tray_group.set_z_index(45)
        # Benchmark compositions reserve the -2.6 region for their own
        # payoff annotation. Keep the formula tray below it but above the
        # subtitle safe zone to prevent visible overlap.
        tray_y = -3.0 if self._is_proof_beat(beat_id) else -2.6
        tray_group.move_to([0, tray_y, 0])
        return tray_group

    def display_math_formula(self, beat_id: int, run_time: float = 0.35):
        """Displays synchronized mathematical formula or key principle badge in the lower tray."""
        tray_group = self._build_formula_tray_mobject(beat_id)
        if tray_group is not None and len(tray_group) > 0:
            if self.current_formula_mobj:
                self.play(ReplacementTransform(self.current_formula_mobj, tray_group), run_time=run_time)
            else:
                self.play(FadeIn(tray_group, shift=UP * 0.15), run_time=run_time)
            self.current_formula_mobj = tray_group
        elif self.current_formula_mobj:
            self.play(FadeOut(self.current_formula_mobj, shift=DOWN * 0.15), run_time=run_time)
            self.current_formula_mobj = None

    def play_script_driven_choreography(self):
        """
        Executes sequential beat-by-beat visual storytelling using tailored procedural motifs
        and custom vector artwork that directly explains the narration, locked to millisecond audio timestamps.
        """
        beats = self.spec.get("beats", [])
        total_beats = len(beats)

        for i, b in enumerate(beats):
            beat_id = b.get("beat_id", i + 1)
            b_text = b.get("text", "")
            v_focus = b.get("visual_focus", "")

            # Reset active auxiliary mobjects tracking collection for the beat
            self.active_auxiliary_mobjects = []

            # Skip final outro beat, handled separately in play_brand_outro
            if beat_id == total_beats:
                continue
            if self.preview_beats and beat_id not in self.preview_beats:
                continue

            duration = self.get_beat_duration(beat_id, 6.5)
            motif_type = b.get("motif_type")
            motif_params = dict(b.get("motif_params", {}))
            kinetic_action = b.get("kinetic_action", "pulse")

            from manim_engine.primitives.visual_compositions import BLUEPRINT_COMPOSITION_REGISTRY

            # Visual Engine 4.0: Unpack visual_blueprint as the primary driver for bespoke composition
            visual_blueprint = b.get("visual_blueprint")
            if visual_blueprint and isinstance(visual_blueprint, dict):
                bp_layout = visual_blueprint.get("layout")
                motif_type = "visual_composition"
                motif_params["layout"] = bp_layout
                if visual_blueprint.get("title"):
                    motif_params["title"] = visual_blueprint["title"]
                if visual_blueprint.get("sub"):
                    motif_params["sub"] = visual_blueprint["sub"]
                if visual_blueprint.get("accent_color"):
                    motif_params["accent_color"] = visual_blueprint["accent_color"]
                if "params" in visual_blueprint and isinstance(visual_blueprint["params"], dict):
                    motif_params.update(visual_blueprint["params"])

            # Auto-enrich benchmark layouts with paper's empirical ground truth
            bm = self.spec.get("benchmark_comparison") or {}
            curr_layout = motif_params.get("layout")
            if curr_layout in ["horizontal_race_bars", "benchmark_race", "race_bars", "comparative_bars"]:
                motif_params["layout"] = "horizontal_race_bars"
                if not motif_params.get("contestants") and bm.get("contestants"):
                    motif_params["contestants"] = bm["contestants"]
                if not motif_params.get("metric_name") and bm.get("metric_name"):
                    motif_params["metric_name"] = bm["metric_name"]
                if not motif_params.get("unit") and bm.get("unit"):
                    motif_params["unit"] = bm["unit"]
                if not motif_params.get("delta_badge") and bm.get("delta_badge"):
                    motif_params["delta_badge"] = bm["delta_badge"]
                if not motif_params.get("title") and bm.get("title"):
                    motif_params["title"] = bm["title"]

            # Force Upgrade: Never render legacy repetitive canned motifs or generic placeholder cards!
            canned_legacy = [
                "prism_disentangler", "attention_routing", "tree_search",
                "memory_buffer", "custom_flow", "branching_outputs",
                "wave_collision", "radio_tuner", "subspace_vectors", "diffusion_denoise"
            ]

            # Visual Engine 4.0: Composable Visual Blueprint (First-class citizen)
            if self._is_proof_beat(beat_id):
                # The proof beat is the empirical payoff beat. Upgrade placeholder / data-less
                # numeric layouts to race bars ONLY when verified benchmark numbers exist;
                # otherwise keep the director's non-numeric visual (never invent contestants).
                needs_numbers = (
                    not visual_blueprint
                    or curr_layout in ["comparative_bars", "benchmark_bars", "comparison_side_by_side", None]
                    or (curr_layout == "horizontal_race_bars" and not motif_params.get("contestants"))
                )
                b_comp = None
                if needs_numbers:
                    from pipeline.benchmark_extractor import BenchmarkExtractor
                    b_comp = BenchmarkExtractor().extract_verified(self.spec)
                if b_comp is not None:
                    motif_type = "visual_composition"
                    motif_params["layout"] = "horizontal_race_bars"
                    motif_params["contestants"] = [
                        {
                            "name": c.name,
                            "value": c.value,
                            "display_val": c.raw_str,
                            "is_hero": c.is_hero,
                            "color": c.color
                        }
                        for c in b_comp.contestants
                    ]
                    motif_params["metric_name"] = b_comp.metric_name
                    motif_params["unit"] = b_comp.unit
                    motif_params["delta_badge"] = b_comp.delta_badge
                    if not motif_params.get("title") or motif_params.get("title") in ["THE PERFORMANCE GAP", "ARCHITECTURAL OVERVIEW"]:
                        motif_params["title"] = b_comp.title
                    if not motif_params.get("sub"):
                        motif_params["sub"] = "Quantitative empirical evaluation against frontier baselines"
                else:
                    motif_type = "visual_composition"
            elif motif_type == "visual_composition" or motif_type in BLUEPRINT_COMPOSITION_REGISTRY:
                pass
            elif motif_type in canned_legacy or not motif_type or motif_type not in MOTIF_REGISTRY:
                if beat_id == 3 and self.spec.get("paper_figures"):
                    motif_type = "paper_figure"
                else:
                    motif_type = "visual_composition"

            # Strict audio-synchronous timing anchors
            expected_start = float(b.get("start", self.renderer.time + self.time_offset))
            expected_end = expected_start + duration
            if self.renderer.time < expected_start - self.time_offset:
                wait_time = expected_start - self.time_offset - self.renderer.time
                if self.current_motif is not None:
                    self.play_ambient_micro_motion(self.current_motif, motif_type, wait_time)
                else:
                    self.wait(wait_time)

            print(f"🎬 [ScriptDrivenScene] Choreographing Beat {beat_id} -> Motif: '{motif_type}' [Target: {expected_start:.2f}s -> {expected_end:.2f}s | Dur: {duration:.2f}s]...")

            # Resolve SVG / Image asset for paper_figure or bespoke_svg
            if motif_type in ["paper_figure", "bespoke_svg", "dynamic_svg"]:
                current_svg = motif_params.get("svg_path") or b.get("svg_path") or b.get("paper_figure_path")
                current_img = motif_params.get("image_path") or b.get("image_path")
                if motif_type == "paper_figure" and self.spec.get("paper_figures") and not (current_svg or current_img):
                    # Rotate through the paper's figures instead of re-showing figure #1 in
                    # every figure beat (the main source of "same snapshot" repetition).
                    fig = self._next_paper_figure(motif_params.get("figure_id") or b.get("figure_id"))
                    if fig:
                        current_svg = fig.get("svg_path")
                        current_img = fig.get("image_path")
                        if fig.get("caption") and not motif_params.get("sub"):
                            motif_params["sub"] = str(fig["caption"])
                for used in (current_svg, current_img):
                    if used:
                        self._used_figure_paths.add(str(used))

                if current_svg and os.path.exists(current_svg):
                    motif_params["svg_path"] = current_svg
                if current_img and os.path.exists(current_img):
                    motif_params["image_path"] = current_img

                if not motif_params.get("title"):
                    motif_params["title"] = f"{word_safe_truncate(self.spec.get('title', 'AI').upper(), 22)}: BEAT {beat_id}"
                if not motif_params.get("sub"):
                    motif_params["sub"] = word_safe_truncate(v_focus, 55) or "Official architectural diagram tailored to narrative beat"
                if not motif_params.get("arxiv_id") and self.spec.get("arxiv_id"):
                    motif_params["arxiv_id"] = self.spec.get("arxiv_id")

            from manim_engine.primitives.visual_compositions import BaseBlueprintComposition

            # Instantiate Visual: Check for Bespoke Synthesized Module (Visual Engine 6.0)
            spec_clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", self.spec.get("id", "short")).lower()
            bespoke_module_path = PROJECT_ROOT / "manim_engine" / "generated" / spec_clean_id / f"beat_{beat_id}.py"
            motif = None

            bespoke_enabled = os.getenv("ENABLE_BESPOKE_VISUALS", "true").lower() in {"1", "true", "yes"}
            if bespoke_enabled and bespoke_module_path.exists() and not visual_blueprint:
                try:
                    mod_name = f"bespoke_{spec_clean_id}_beat_{beat_id}"
                    spec_import = importlib.util.spec_from_file_location(mod_name, str(bespoke_module_path))
                    mod = importlib.util.module_from_spec(spec_import)
                    spec_import.loader.exec_module(mod)
                    if hasattr(mod, "BespokeBeatVisual"):
                        motif = mod.BespokeBeatVisual()
                        print(f"   ✨ [Visual Engine 6.0] Successfully loaded bespoke visual from {bespoke_module_path.name}")
                except Exception as e:
                    print(f"⚠️ Error loading bespoke visual for Beat {beat_id}: {e}. Falling back to motif registry.")

            if motif is None:
                motif = create_script_motif(motif_type, motif_params)

            # Word-synced choreography (default): build the diagram step by step as the
            # narration mentions each part, emphasise the anchor word, hold still otherwise.
            if self.use_timeline_engine():
                self.play_timeline_beat(b, beat_id, motif, expected_start, expected_end)
                continue

            # Strict safe-zone enforcement to prevent overlapping with top headers or bottom subtitles
            if motif.width > 7.2:
                motif.scale_to_fit_width(7.2)
            if motif.height > 5.8:
                motif.scale_to_fit_height(5.8)

            if not isinstance(motif, BaseBlueprintComposition):
                motif.move_to([0, 0.75, 0])
            else:
                if motif.get_bottom()[1] < -2.40:
                    shift_up = -2.40 - motif.get_bottom()[1]
                    if motif.get_top()[1] + shift_up <= 6.2:
                        motif.shift(UP * shift_up)
                    else:
                        motif.scale_to_fit_height(8.4)
                        motif.move_to([0, 1.9, 0])

            motif.set_z_index(10)

            # Construct formula tray (if authentic formula exists)
            tray_group = self._build_formula_tray_mobject(beat_id)

            enter_time = min(0.75, duration * 0.18)

            # Cognitive Spotlight Staging
            spotlight_anims = []
            try:
                spotlight_anims = self.spotlight_controller.apply_spotlight(
                    scene=self,
                    motif=motif,
                    svo_action=b.get("svo_action"),
                    highlight_words=b.get("highlight_words"),
                    run_time=enter_time,
                    dim_opacity=0.55,
                    play_now=False
                )
                if getattr(self.spotlight_controller, "active_halo", None) is not None:
                    self.track_auxiliary_mobject(self.spotlight_controller.active_halo)
            except Exception as e:
                print(f"⚠️ Spotlight staging notice: {e}")

            # Formula Sparkle Burst & Halo Pulse (only on authentic formulas)
            particle_anims = []
            try:
                if tray_group is not None and len(tray_group) > 0 and beat_id in [3, 4, 5]:
                    burst_pts, burst_anim = create_formula_sparkle_burst(tray_group, color="#38BDF8", run_time=enter_time)
                    halo_box, halo_anim = create_formula_halo_pulse(tray_group, color="#38BDF8", run_time=enter_time)
                    self.add(burst_pts, halo_box)
                    self.track_auxiliary_mobject(burst_pts, halo_box)
                    particle_anims = [burst_anim, halo_anim]
            except Exception as e_p:
                print(f"⚠️ Particle entrance notice: {e_p}")

            # SEAMLESS CROSS-FADE ENTRANCE:
            # If a prior motif exists, cross-fade it smoothly into the new motif in the SAME self.play call.
            # ZERO black frames!
            old_motif = self.current_motif
            old_aux = list(self.active_auxiliary_mobjects)
            self.active_auxiliary_mobjects = []

            entrance_group = []
            if old_motif is not None:
                entrance_group.append(FadeOut(old_motif, shift=DOWN * 0.12))
                for aux_m in old_aux:
                    if aux_m is not None and aux_m in self.mobjects:
                        entrance_group.append(FadeOut(aux_m, shift=DOWN * 0.12))
                try:
                    if hasattr(self, "kinetic_camera") and self.kinetic_camera:
                        if hasattr(self, "renderer") and hasattr(self.renderer, "camera") and hasattr(self.renderer.camera, "frame"):
                            entrance_group.append(
                                self.kinetic_camera.get_reset_animation(self.camera.frame, run_time=enter_time)
                            )
                except Exception:
                    pass

            if hasattr(motif, "get_entrance_animation"):
                entrance_group.append(motif.get_entrance_animation(run_time=enter_time))
            else:
                entrance_group.append(FadeIn(motif, shift=UP * 0.12, run_time=enter_time))

            if tray_group is not None and len(tray_group) > 0:
                if self.current_formula_mobj:
                    entrance_group.append(ReplacementTransform(self.current_formula_mobj, tray_group))
                else:
                    entrance_group.append(FadeIn(tray_group, shift=UP * 0.12))
                self.current_formula_mobj = tray_group
            elif self.current_formula_mobj:
                entrance_group.append(FadeOut(self.current_formula_mobj, shift=DOWN * 0.12))
                self.current_formula_mobj = None

            if spotlight_anims:
                entrance_group.extend(spotlight_anims)
            if particle_anims:
                entrance_group.extend(particle_anims)

            self.play(*entrance_group, run_time=enter_time)

            if old_motif is not None:
                self.remove(old_motif)
            for aux_m in old_aux:
                if aux_m is not None:
                    self.remove(aux_m)

            self._safe_reset_camera()
            self.current_motif = motif

            # 3. Focal Kinetic Action & Cinematic Camera Staging
            action_time = min(1.3, duration * 0.26)
            camera_action_anim = None

            if self._is_proof_beat(beat_id):
                # Climax Peak: High-energy snap zoom framing the empirical victory / SOTA delta badge
                try:
                    camera_action_anim = self.kinetic_camera.get_hero_metric_snap_animation(
                        camera_frame=self.camera.frame,
                        target_point=motif.get_center(),
                        zoom_factor=0.76,
                        run_time=action_time
                    )
                except Exception as e:
                    print(f"⚠️ Hero metric snap notice: {e}")
            elif beat_id == 3 and motif_type in ["pipeline_stages", "split_flow", "branching_outputs"]:
                # Lateral Tracking Dolly: Smooth camera tracking pan across pipeline stages (Left to Right)
                try:
                    camera_action_anim = self.kinetic_camera.get_lateral_tracking_animation(
                        camera_frame=self.camera.frame,
                        start_x=-0.8,
                        end_x=0.8,
                        y=0.0,
                        run_time=action_time
                    )
                except Exception as e:
                    print(f"⚠️ Lateral tracking dolly notice: {e}")
            else:
                camera_action_anim = None

            try:
                if hasattr(motif, "get_kinetic_animation"):
                    kinetic_anim = motif.get_kinetic_animation(run_time=action_time)
                elif motif_type in ["paper_figure", "bespoke_svg", "dynamic_svg"] and hasattr(motif, "fig_mobj") and motif.fig_mobj:
                    kinetic_anim = motif.fig_mobj.animate(rate_func=there_and_back, run_time=action_time).scale(1.03)
                elif motif_type == "radio_tuner" and hasattr(motif, "needle"):
                    kinetic_anim = motif.needle.animate(rate_func=there_and_back, run_time=action_time).shift(RIGHT * 0.5)
                elif motif_type == "wave_collision" and hasattr(motif, "wave_c"):
                    kinetic_anim = motif.wave_c.animate(run_time=action_time).set_color("#FF2A55")
                elif motif_type == "subspace_vectors" and hasattr(motif, "angle_arc"):
                    badge_grp = VGroup(motif.badge_box, motif.badge_txt, motif.badge_sub) if hasattr(motif, "badge_txt") else motif.badge_box
                    kinetic_anim = AnimationGroup(motif.angle_arc.animate(rate_func=there_and_back, run_time=action_time).set_color("#34D399"), badge_grp.animate(rate_func=there_and_back, run_time=action_time).scale(1.04))
                elif motif_type == "prism_disentangler" and hasattr(motif, "out_beam1"):
                    kinetic_anim = AnimationGroup(motif.out_beam1.animate(rate_func=there_and_back, run_time=action_time).set_stroke(width=8.0), motif.out_beam2.animate(rate_func=there_and_back, run_time=action_time).set_stroke(width=8.0))
                elif motif_type == "branching_outputs" and hasattr(motif, "card1"):
                    kinetic_anim = AnimationGroup(motif.card1.animate(rate_func=there_and_back, run_time=action_time).scale(1.05), motif.card2.animate(rate_func=there_and_back, run_time=action_time).scale(1.05))
                elif motif_type == "tree_search" and hasattr(motif, "c1"):
                    kinetic_anim = AnimationGroup(motif.c1.animate(rate_func=there_and_back, run_time=action_time).scale(1.06), motif.c2.animate(rate_func=there_and_back, run_time=action_time).set_stroke(color="#991B1B"))
                elif motif_type == "diffusion_denoise" and hasattr(motif, "dots1"):
                    kinetic_anim = AnimationGroup(motif.dots1.animate(rate_func=there_and_back, run_time=action_time).set_opacity(0.3), motif.shape3.animate(rate_func=there_and_back, run_time=action_time).scale(1.15))
                elif motif_type == "attention_routing" and hasattr(motif, "lasers"):
                    kinetic_anim = motif.lasers.animate(rate_func=there_and_back, run_time=action_time).set_stroke(width=6.0, color="#34D399")
                elif motif_type == "memory_buffer" and hasattr(motif, "slots"):
                    kinetic_anim = motif.slots.animate(rate_func=there_and_back, run_time=action_time).set_stroke(color="#34D399")
                elif motif_type == "comparative_bars" and hasattr(motif, "fill_bar_a"):
                    kinetic_anim = AnimationGroup(motif.fill_bar_a.animate(rate_func=there_and_back, run_time=action_time).scale(1.03), motif.badge.animate(rate_func=there_and_back, run_time=action_time).scale(1.04))
                elif hasattr(motif, "box2"):
                    kinetic_anim = motif.box2.animate(rate_func=there_and_back, run_time=action_time).scale(1.04)
                else:
                    kinetic_anim = motif.animate(rate_func=there_and_back, run_time=action_time).scale(1.02)

                action_anims = [kinetic_anim]
                if camera_action_anim:
                    action_anims.append(camera_action_anim)
                self.play(*action_anims, run_time=action_time)
            except Exception as e:
                print(f"⚠️ Kinetic action warning for {motif_type}: {e}")
                self.wait(action_time)

            # 4. Continuous Ambient Micro-Motion (Strict Clock Alignment)
            remaining = max(0.0, expected_end - self.renderer.time)
            if remaining > 0.05:
                self.play_ambient_micro_motion(motif, motif_type, remaining)

    def clean_beat_exit(
        self,
        motif: Mobject,
        actual_exit: float = 0.2,
        camera_action_anim: Optional[Animation] = None,
        beat_id: int = 1
    ):
        """
        Executes clean exit for active beat:
        Fades out motif, formula tray, and all tracked auxiliary mobjects (particles, halos, overlays),
        purges them explicitly from self.mobjects, resets camera framing, and clears the active auxiliary tracking collection.
        """
        exit_anims = [FadeOut(motif, shift=DOWN * 0.15)]
        if self.current_formula_mobj:
            exit_anims.append(FadeOut(self.current_formula_mobj, shift=DOWN * 0.15))

        # Include all tracked auxiliary mobjects (particles, halos, overlays) in exit animation
        for aux_mob in self.active_auxiliary_mobjects:
            if aux_mob is not None and aux_mob in self.mobjects:
                exit_anims.append(FadeOut(aux_mob, shift=DOWN * 0.15))

        # Always reset camera framing to prevent cumulative drift
        try:
            if hasattr(self, "kinetic_camera") and self.kinetic_camera:
                if hasattr(self, "renderer") and hasattr(self.renderer, "camera") and hasattr(self.renderer.camera, "frame"):
                    reset_anim = self.kinetic_camera.get_reset_animation(self.camera.frame, run_time=actual_exit)
                    exit_anims.append(reset_anim)
        except Exception:
            pass

        self.play(*exit_anims, run_time=actual_exit)
        self.remove(motif)
        if self.current_formula_mobj:
            self.remove(self.current_formula_mobj)
            self.current_formula_mobj = None

        # Explicitly purge all tracked auxiliary mobjects from scene graph
        for aux_mob in self.active_auxiliary_mobjects:
            if aux_mob is not None:
                self.remove(aux_mob)
        self.active_auxiliary_mobjects.clear()
        if hasattr(self, "spotlight_controller") and hasattr(self.spotlight_controller, "active_halo"):
            self.spotlight_controller.active_halo = None
        self._safe_reset_camera()
        if getattr(self, "current_motif", None) == motif:
            self.current_motif = None

    def play_ambient_micro_motion(self, motif: Mobject, motif_type: str, remaining_time: float):
        """
        3Blue1Brown-Standard Continuous Ambient Micro-Motion:
        Eliminates 'dead screens' / static wait during remaining voiceover narration.
        Applies a gentle organic camera breathing with zero accumulated drift,
        coupled with contextual traveling energy pulses across active motif elements.
        """
        if remaining_time <= 0.05:
            return

        anims = []

        # 1. Continuous Organic Camera Breathing (zero drift accumulation via there_and_back)
        anims.append(
            self.kinetic_camera.get_ambient_drift_animation(
                camera_frame=self.camera.frame,
                duration=remaining_time,
                scale_factor=0.985,
                shift_vector=np.array([0.0, 0.04, 0.0])
            )
        )

        # 2. Contextual Traveling Energy & Shimmer on the Active Motif
        try:
            if hasattr(motif, "get_ambient_animation"):
                anims.append(motif.get_ambient_animation(run_time=remaining_time))
            elif motif_type == "wave_collision" and hasattr(motif, "wave_c"):
                anims.append(motif.wave_c.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(width=6.2, color="#F43F5E"))
            elif motif_type == "radio_tuner" and hasattr(motif, "needle"):
                anims.append(motif.needle.animate(rate_func=there_and_back, run_time=remaining_time).shift(RIGHT * 0.28))
            elif motif_type == "subspace_vectors" and hasattr(motif, "angle_arc"):
                anims.append(motif.angle_arc.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(color="#10B981", width=5.5))
            elif motif_type == "prism_disentangler" and hasattr(motif, "out_beam1") and hasattr(motif, "out_beam2"):
                anims.append(motif.out_beam1.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(width=7.5, color="#67E8F9"))
                anims.append(motif.out_beam2.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(width=7.5, color="#FBBF24"))
            elif motif_type == "branching_outputs" and hasattr(motif, "card1") and hasattr(motif, "card2"):
                anims.append(motif.card1.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.05))
                anims.append(motif.card2.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.05))
            elif motif_type == "tree_search" and hasattr(motif, "c1"):
                anims.append(motif.c1.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(color="#FBBF24", width=4.5))
            elif motif_type == "diffusion_denoise" and hasattr(motif, "shape3"):
                anims.append(motif.shape3.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.08))
            elif motif_type == "attention_routing" and hasattr(motif, "lasers"):
                anims.append(motif.lasers.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(width=7.0, color="#6EE7B7"))
            elif motif_type == "memory_buffer" and hasattr(motif, "slots"):
                anims.append(motif.slots.animate(rate_func=there_and_back, run_time=remaining_time).set_stroke(color="#34D399", width=4.5))
            elif motif_type == "comparative_bars" and hasattr(motif, "fill_bar_a"):
                anims.append(motif.fill_bar_a.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.05))
            elif motif_type in ["paper_figure", "bespoke_svg", "dynamic_svg"] and hasattr(motif, "fig_mobj") and motif.fig_mobj:
                anims.append(motif.fig_mobj.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.04))
            elif hasattr(motif, "badge"):
                anims.append(motif.badge.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.04))
            else:
                anims.append(motif.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.04))
        except Exception as e:
            print(f"⚠️ Ambient micro-motion note for {motif_type}: {e}")

        # 3. Dynamic ambient pulse on lower concept/formula tray
        if self.current_formula_mobj:
            anims.append(
                self.current_formula_mobj.animate(rate_func=there_and_back, run_time=remaining_time).scale(1.035)
            )

        self.play(*anims, run_time=remaining_time)

    def play_brand_outro(self):
        """Standard high-conversion 3Blue1Brown chalkboard outro with seamless cross-fade from final beat."""
        total_beats = len(self.spec.get("beats", []))
        duration = self.get_beat_duration(total_beats, 4.5)

        if hasattr(self, "caption_container") and self.caption_container:
            try:
                self.caption_container.clear_updaters()
            except Exception:
                pass

        logo_icon, brand_text, sub = create_chalkboard_brand_outro(
            logo_title=(CHANNEL_NAME or "machinoAI").upper(),
            tagline=CHANNEL_TAGLINE or "Learn from research papers",
            url=CHANNEL_HANDLE or "@machinoai-in",
            y_center=0.0
        )
        outro_group = VGroup(logo_icon, brand_text, sub)

        intro_logo_time = 0.9
        intro_sub_time = 0.5
        exit_time = 0.35

        # Seamless cross-fade from final motif into brand outro logo (zero black screen!)
        handoff_anims = [
            Create(logo_icon),
            FadeIn(brand_text, shift=UP * 0.2)
        ]
        if getattr(self, "current_motif", None) is not None:
            handoff_anims.append(FadeOut(self.current_motif, shift=DOWN * 0.15))
        if self.current_formula_mobj is not None:
            handoff_anims.append(FadeOut(self.current_formula_mobj, shift=DOWN * 0.15))
        for aux_mob in self.active_auxiliary_mobjects:
            if aux_mob is not None and aux_mob in self.mobjects:
                handoff_anims.append(FadeOut(aux_mob, shift=DOWN * 0.15))

        try:
            if hasattr(self, "kinetic_camera") and self.kinetic_camera:
                if hasattr(self, "renderer") and hasattr(self.renderer, "camera") and hasattr(self.renderer.camera, "frame"):
                    handoff_anims.append(
                        self.kinetic_camera.get_reset_animation(self.camera.frame, run_time=intro_logo_time)
                    )
        except Exception:
            pass

        self.play(*handoff_anims, run_time=intro_logo_time)

        # Purge prior beat visuals from scene graph
        if getattr(self, "current_motif", None) is not None:
            self.remove(self.current_motif)
            self.current_motif = None
        if self.current_formula_mobj is not None:
            self.remove(self.current_formula_mobj)
            self.current_formula_mobj = None
        for aux_mob in self.active_auxiliary_mobjects:
            if aux_mob is not None:
                self.remove(aux_mob)
        self.active_auxiliary_mobjects.clear()
        if hasattr(self, "caption_container") and self.caption_container:
            self.remove(self.caption_container)
            self.caption_container = None

        self.play(FadeIn(sub, shift=UP * 0.1), run_time=intro_sub_time)

        # Micro-drift during outro narration & music (zero drift accumulation via there_and_back)
        used_so_far = intro_logo_time + intro_sub_time + exit_time
        outro_hold = max(0.5, duration - used_so_far)
        drift_anims = [
            brand_text.animate(rate_func=there_and_back).set_color("#34D399"),
            logo_icon.animate(rate_func=there_and_back).scale(1.03),
        ]
        try:
            if hasattr(self, "renderer") and hasattr(self.renderer, "camera") and hasattr(self.renderer.camera, "frame"):
                drift_anims.append(
                    self.camera.frame.animate(rate_func=there_and_back).scale(0.985).shift(UP * 0.04)
                )
        except Exception:
            pass
        self.play(*drift_anims, run_time=outro_hold)
        self.play(FadeOut(outro_group), run_time=exit_time)
