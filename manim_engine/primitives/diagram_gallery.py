"""
The Model Verse — Diagram Gallery (100+ designs)

The original engine had 18 diagram designs and each always drew the same shapes; only the
labels changed. With 4 uploads a day x 5 diagrams per video, every design came back every
day, so viewers kept seeing "the same image".

This module adds a gallery of ~40 visual families, each drawn in 2-3 genuinely different
arrangements (row vs ring vs column, tree vs lanes, ...), for 100+ registered designs. Every
design:
  * takes up to six short labels (derived from the beat by the visual director),
  * returns its parts in reveal order, so the word-synced timeline builds it step by step,
  * uses lines/arrows where data flows, so the live-motion layer sends packets along them,
  * never prints numbers: charts are qualitative unless real values are passed in.

Designs are registered into BLUEPRINT_COMPOSITION_REGISTRY under keys like
"g_token_conveyor_ring"; GALLERY holds their keywords/roles for the director.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, PI, TAU, BOLD, NORMAL,
    Annulus, Arc, ArcBetweenPoints, Arrow, Circle, CurvedArrow, DashedLine, Dot, Ellipse, Group,
    Line, Polygon, Rectangle, RoundedRectangle, Square, Triangle, VGroup, VMobject,
)

from pipeline.config import FONT_HELVETICA
from manim_engine.primitives.typography import CleanText
from manim_engine.primitives.visual_compositions import BaseBlueprintComposition

# ----------------------------------------------------------------------------- palette

WHITE = "#F8FAFC"
SLATE = "#94A3B8"
DARK = "#334155"
PANEL = "#0D1117"
MINT = "#34D399"
CORAL = "#EF4444"
AMBER = "#F59E0B"
VIOLET = "#A78BFA"
CYAN = "#38BDF8"
ROSE = "#FB7185"


@dataclass
class Pal:
    accent: str = CYAN

    @property
    def second(self) -> str:
        return MINT if self.accent.upper() not in (MINT,) else CYAN

    @property
    def third(self) -> str:
        return AMBER if self.accent.upper() not in (AMBER,) else VIOLET

    def cycle(self, i: int) -> str:
        return [self.accent, self.second, self.third, VIOLET, ROSE, CYAN][i % 6]


class Labels:
    """Up to six labels with per-design fallbacks."""

    def __init__(self, labels: Optional[Sequence[str]], defaults: Sequence[str]):
        # Slot by slot: label i from the beat replaces default i; missing slots keep the default.
        given = [str(x).strip() if x is not None else "" for x in (labels or [])]
        n = max(len(given), len(defaults))
        self.items = [(given[i] if i < len(given) and given[i] else (defaults[i] if i < len(defaults) else ""))
                      for i in range(n)]
        self.items = [x for x in self.items if x] or list(defaults)

    def __getitem__(self, i: int) -> str:
        return self.items[i % len(self.items)] if self.items else ""


# ----------------------------------------------------------------------------- primitives

def T(s: str, size: int = 13, color: str = WHITE, bold: bool = True, maxw: Optional[float] = None,
      upper: bool = True) -> CleanText:
    s = str(s or "").strip()
    if len(s) > 22:
        s = s[:21].rsplit(" ", 1)[0] if " " in s[:21] else s[:21]
    txt = CleanText(s.upper() if upper else s, font=FONT_HELVETICA, font_size=size, color=color,
                    weight=BOLD if bold else NORMAL)
    if maxw and txt.width > maxw:
        txt.scale_to_fit_width(maxw)
    return txt


def node(label: str, w: float = 2.2, h: float = 0.8, color: str = CYAN, fill: float = 0.92,
         size: int = 12, corner: float = 0.14) -> VGroup:
    box = RoundedRectangle(corner_radius=corner, width=w, height=h, stroke_color=color, stroke_width=2.4,
                           fill_color=PANEL, fill_opacity=fill)
    t = T(label, size=size, color=color if color != DARK else WHITE, maxw=w - 0.25).move_to(box)
    return VGroup(box, t)


def chip(label: str, color: str = CYAN, size: int = 10, pad: float = 0.22) -> VGroup:
    t = T(label, size=size, color=color)
    box = RoundedRectangle(corner_radius=0.1, width=t.width + pad * 2, height=t.height + 0.22,
                           stroke_color=color, stroke_width=1.6, fill_color=color, fill_opacity=0.14)
    t.move_to(box)
    return VGroup(box, t)


def arrow(a, b, color: str = WHITE, width: float = 3.2, buff: float = 0.12) -> Arrow:
    return Arrow(start=np.array(a, dtype=float), end=np.array(b, dtype=float), color=color, buff=buff,
                 stroke_width=width, max_tip_length_to_length_ratio=0.18)


def link(a, b, color: str = SLATE, width: float = 2.0, opacity: float = 0.8) -> Line:
    return Line(np.array(a, dtype=float), np.array(b, dtype=float), stroke_color=color,
                stroke_width=width, stroke_opacity=opacity)


def caption(s: str, color: str = SLATE, size: int = 10) -> CleanText:
    return T(s, size=size, color=color, bold=False)


def token(label: str, color: str = CYAN, w: float = 0.78, h: float = 0.5, size: int = 9) -> VGroup:
    box = RoundedRectangle(corner_radius=0.09, width=w, height=h, stroke_color=color, stroke_width=1.8,
                           fill_color=color, fill_opacity=0.16)
    t = T(label, size=size, color=WHITE, maxw=w - 0.1).move_to(box)
    return VGroup(box, t)


def cells(rows: int, cols: int, size: float = 0.42, gap: float = 0.06,
          color_fn: Optional[Callable[[int, int], tuple]] = None) -> VGroup:
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            col, op = color_fn(r, c) if color_fn else (SLATE, 0.15)
            sq = Square(side_length=size, stroke_color=DARK, stroke_width=1.0, fill_color=col, fill_opacity=op)
            sq.move_to([c * (size + gap), -r * (size + gap), 0])
            g.add(sq)
    return g.move_to(ORIGIN)


# ----------------------------------------------------------------------------- icons

def icon_doc(color: str = CYAN, s: float = 1.0) -> VGroup:
    page = Polygon([-0.4, 0.55, 0], [0.22, 0.55, 0], [0.4, 0.37, 0], [0.4, -0.55, 0], [-0.4, -0.55, 0],
                   stroke_color=color, stroke_width=2.2, fill_color=PANEL, fill_opacity=0.95)
    fold = Polygon([0.22, 0.55, 0], [0.22, 0.37, 0], [0.4, 0.37, 0], stroke_color=color, stroke_width=1.6)
    lines = VGroup(*[Line([-0.25, y, 0], [0.25 if i % 2 == 0 else 0.1, y, 0], stroke_color=color,
                          stroke_width=1.6, stroke_opacity=0.7) for i, y in enumerate([0.2, 0.02, -0.16, -0.34])])
    return VGroup(page, fold, lines).scale(s)


def icon_db(color: str = CYAN, s: float = 1.0) -> VGroup:
    body = Rectangle(width=0.9, height=0.8, stroke_width=0, fill_color=PANEL, fill_opacity=0.95)
    sides = VGroup(Line([-0.45, 0.4, 0], [-0.45, -0.4, 0]), Line([0.45, 0.4, 0], [0.45, -0.4, 0])).set_stroke(color, 2.2)
    top = Ellipse(width=0.9, height=0.28, stroke_color=color, stroke_width=2.2, fill_color=PANEL, fill_opacity=1).shift(UP * 0.4)
    mid = Arc(radius=0.45, start_angle=PI, angle=PI, stroke_color=color, stroke_width=1.6).stretch(0.31, 1).shift(UP * 0.02)
    bot = Arc(radius=0.45, start_angle=PI, angle=PI, stroke_color=color, stroke_width=2.2).stretch(0.31, 1).shift(DOWN * 0.4)
    return VGroup(body, sides, mid, bot, top).scale(s)


def icon_chip(color: str = CYAN, s: float = 1.0) -> VGroup:
    core = RoundedRectangle(corner_radius=0.08, width=0.8, height=0.8, stroke_color=color, stroke_width=2.2,
                            fill_color=PANEL, fill_opacity=0.95)
    inner = Square(side_length=0.36, stroke_color=color, stroke_width=1.4, fill_color=color, fill_opacity=0.25)
    pins = VGroup()
    for k in (-0.24, 0.0, 0.24):
        for (dx, dy) in ((k, 0.4), (k, -0.4)):
            pins.add(Line([dx, dy, 0], [dx, dy + (0.14 if dy > 0 else -0.14), 0]))
        for (dx, dy) in ((0.4, k), (-0.4, k)):
            pins.add(Line([dx, dy, 0], [dx + (0.14 if dx > 0 else -0.14), dy, 0]))
    pins.set_stroke(color, 1.8)
    return VGroup(pins, core, inner).scale(s)


def icon_gear(color: str = CYAN, s: float = 1.0, teeth: int = 8) -> VGroup:
    pts = []
    for i in range(teeth * 2):
        r = 0.5 if i % 2 == 0 else 0.38
        a0 = TAU * i / (teeth * 2)
        a1 = TAU * (i + 1) / (teeth * 2)
        pts += [[r * math.cos(a0), r * math.sin(a0), 0], [r * math.cos(a1), r * math.sin(a1), 0]]
    body = Polygon(*pts, stroke_color=color, stroke_width=2.0, fill_color=PANEL, fill_opacity=0.95)
    hole = Circle(radius=0.14, stroke_color=color, stroke_width=2.0)
    return VGroup(body, hole).scale(s)


def icon_user(color: str = CYAN, s: float = 1.0) -> VGroup:
    head = Circle(radius=0.2, stroke_color=color, stroke_width=2.2, fill_color=PANEL, fill_opacity=1).shift(UP * 0.22)
    body = Arc(radius=0.36, start_angle=0, angle=PI, stroke_color=color, stroke_width=2.2).shift(DOWN * 0.38)
    base = Line([-0.36, -0.38, 0], [0.36, -0.38, 0], stroke_color=color, stroke_width=2.2)
    return VGroup(body, base, head).scale(s)


def icon_robot(color: str = CYAN, s: float = 1.0) -> VGroup:
    head = RoundedRectangle(corner_radius=0.12, width=0.86, height=0.62, stroke_color=color, stroke_width=2.2,
                            fill_color=PANEL, fill_opacity=0.95)
    eyes = VGroup(Dot([-0.18, 0.04, 0], radius=0.07, color=color), Dot([0.18, 0.04, 0], radius=0.07, color=color))
    mouth = Line([-0.16, -0.16, 0], [0.16, -0.16, 0], stroke_color=color, stroke_width=2)
    ant = VGroup(Line([0, 0.31, 0], [0, 0.5, 0], stroke_color=color, stroke_width=2), Dot([0, 0.53, 0], radius=0.06, color=color))
    return VGroup(head, eyes, mouth, ant).scale(s)


def icon_camera(color: str = CYAN, s: float = 1.0) -> VGroup:
    body = RoundedRectangle(corner_radius=0.1, width=0.95, height=0.62, stroke_color=color, stroke_width=2.2,
                            fill_color=PANEL, fill_opacity=0.95)
    lens = Circle(radius=0.19, stroke_color=color, stroke_width=2.2)
    bump = Rectangle(width=0.3, height=0.1, stroke_color=color, stroke_width=1.8).shift(UP * 0.36 + LEFT * 0.2)
    return VGroup(bump, body, lens).scale(s)


def icon_image(color: str = CYAN, s: float = 1.0) -> VGroup:
    frame = RoundedRectangle(corner_radius=0.06, width=1.0, height=0.76, stroke_color=color, stroke_width=2.2,
                             fill_color=PANEL, fill_opacity=0.95)
    mount = Polygon([-0.4, -0.28, 0], [-0.1, 0.08, 0], [0.08, -0.12, 0], [0.22, 0.02, 0], [0.4, -0.28, 0],
                    stroke_color=color, stroke_width=1.6, fill_color=color, fill_opacity=0.25)
    sun = Circle(radius=0.08, stroke_color=AMBER, stroke_width=1.6, fill_color=AMBER, fill_opacity=0.6).shift(UP * 0.18 + RIGHT * 0.24)
    return VGroup(frame, mount, sun).scale(s)


def icon_magnifier(color: str = CYAN, s: float = 1.0) -> VGroup:
    ring = Circle(radius=0.3, stroke_color=color, stroke_width=3.0, fill_color=color, fill_opacity=0.08).shift(UP * 0.1 + LEFT * 0.1)
    handle = Line([0.12, -0.12, 0], [0.42, -0.42, 0], stroke_color=color, stroke_width=5)
    return VGroup(ring, handle).scale(s)


def icon_lock(color: str = CYAN, s: float = 1.0) -> VGroup:
    body = RoundedRectangle(corner_radius=0.08, width=0.8, height=0.58, stroke_color=color, stroke_width=2.2,
                            fill_color=PANEL, fill_opacity=0.95).shift(DOWN * 0.15)
    shackle = Arc(radius=0.24, start_angle=0, angle=PI, stroke_color=color, stroke_width=2.4).shift(UP * 0.14)
    legs = VGroup(Line([-0.24, 0.14, 0], [-0.24, 0.02, 0]), Line([0.24, 0.14, 0], [0.24, 0.02, 0])).set_stroke(color, 2.4)
    hole = Dot([0, -0.15, 0], radius=0.06, color=color)
    return VGroup(shackle, legs, body, hole).scale(s)


def icon_clock(color: str = CYAN, s: float = 1.0) -> VGroup:
    face = Circle(radius=0.45, stroke_color=color, stroke_width=2.2, fill_color=PANEL, fill_opacity=0.95)
    h1 = Line(ORIGIN, [0, 0.28, 0], stroke_color=color, stroke_width=2.6)
    h2 = Line(ORIGIN, [0.2, -0.1, 0], stroke_color=color, stroke_width=2.6)
    ticks = VGroup(*[Line([0.36 * math.cos(a), 0.36 * math.sin(a), 0], [0.43 * math.cos(a), 0.43 * math.sin(a), 0])
                     for a in np.linspace(0, TAU, 12, endpoint=False)]).set_stroke(color, 1.4)
    return VGroup(face, ticks, h1, h2).scale(s)


def icon_globe(color: str = CYAN, s: float = 1.0) -> VGroup:
    c = Circle(radius=0.45, stroke_color=color, stroke_width=2.2, fill_color=PANEL, fill_opacity=0.95)
    m1 = Ellipse(width=0.42, height=0.9, stroke_color=color, stroke_width=1.4)
    eq = Line([-0.45, 0, 0], [0.45, 0, 0], stroke_color=color, stroke_width=1.4)
    lat = VGroup(Line([-0.38, 0.22, 0], [0.38, 0.22, 0]), Line([-0.38, -0.22, 0], [0.38, -0.22, 0])).set_stroke(color, 1.2)
    return VGroup(c, m1, eq, lat).scale(s)


def icon_bolt(color: str = AMBER, s: float = 1.0) -> Polygon:
    return Polygon([0.08, 0.5, 0], [-0.25, -0.05, 0], [-0.02, -0.05, 0], [-0.12, -0.5, 0], [0.25, 0.08, 0],
                   [0.02, 0.08, 0], stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=0.5).scale(s)


def icon_shield(color: str = MINT, s: float = 1.0) -> VGroup:
    sh = VMobject(stroke_color=color, stroke_width=2.4, fill_color=PANEL, fill_opacity=0.95)
    sh.set_points_smoothly([[0, 0.55, 0], [0.42, 0.4, 0], [0.38, -0.1, 0], [0, -0.55, 0], [-0.38, -0.1, 0],
                            [-0.42, 0.4, 0], [0, 0.55, 0]])
    inner = VMobject(stroke_color=color, stroke_width=1.2).set_points_smoothly(
        [[0, 0.36, 0], [0.24, 0.27, 0], [0.22, -0.05, 0], [0, -0.34, 0]])
    return VGroup(sh, inner).scale(s)


def icon_brain(color: str = VIOLET, s: float = 1.0) -> VGroup:
    lobes = VGroup()
    for cx, cy, r in ((-0.2, 0.15, 0.24), (0.2, 0.15, 0.24), (-0.25, -0.15, 0.22), (0.25, -0.15, 0.22), (0, 0.3, 0.2)):
        lobes.add(Circle(radius=r, stroke_color=color, stroke_width=2.0, fill_color=PANEL, fill_opacity=0.95).move_to([cx, cy, 0]))
    mid = Line([0, 0.5, 0], [0, -0.35, 0], stroke_color=color, stroke_width=1.6)
    return VGroup(lobes, mid).scale(s)


ICONS = {
    "doc": icon_doc, "db": icon_db, "chip": icon_chip, "gear": icon_gear, "user": icon_user,
    "robot": icon_robot, "camera": icon_camera, "image": icon_image, "magnifier": icon_magnifier,
    "lock": icon_lock, "clock": icon_clock, "globe": icon_globe, "shield": icon_shield, "brain": icon_brain,
}


def icon_card(kind: str, label: str, color: str = CYAN, s: float = 1.0, w: float = 1.9) -> VGroup:
    ic = ICONS.get(kind, icon_gear)(color, s)
    t = T(label, size=11, color=color, maxw=w).next_to(ic, DOWN, buff=0.18)
    return VGroup(ic, t)


# ----------------------------------------------------------------------------- registry

@dataclass
class Design:
    key: str
    family: str
    variant: int
    fn: Callable
    keywords: List[str]
    roles: List[str]
    defaults: List[str]
    describes: str = ""


GALLERY: Dict[str, Design] = {}
ALL_ROLES = ["hook", "stakes", "key_idea", "how_it_works", "proof"]


def design(family: str, variants: Sequence[str], keywords: Sequence[str], defaults: Sequence[str],
           roles: Sequence[str] = ALL_ROLES, describes: str = ""):
    """Register a family function `fn(L, P, v) -> list[parts]` under one key per variant."""
    def wrap(fn):
        for v, vname in enumerate(variants):
            key = f"g_{family}_{vname}"
            GALLERY[key] = Design(key=key, family=family, variant=v, fn=fn, keywords=list(keywords),
                                  roles=list(roles), defaults=list(defaults), describes=describes)
        return fn
    return wrap


class GalleryComposition(BaseBlueprintComposition):
    """A gallery design rendered as a standard blueprint composition."""

    DESIGN_KEY: str = ""

    def __init__(self, labels: Optional[Sequence[str]] = None, title: str = "", sub: str = "",
                 accent_color: str = CYAN, **kwargs):
        d = GALLERY[self.DESIGN_KEY]
        super().__init__(title=title or d.defaults[0], sub=sub or d.describes, accent_color=accent_color,
                         **{k: v for k, v in kwargs.items() if k in ("color", "name", "z_index")})
        extra = [kwargs.get(f"label_{i}") for i in range(1, 7)]
        L = Labels(list(labels or []) + [x for x in extra if x], d.defaults)
        parts = [p for p in d.fn(L, Pal(accent_color or CYAN), d.variant) if p is not None]
        whole = VGroup(*parts)
        if whole.width > 7.0:
            whole.scale_to_fit_width(7.0)
        if whole.height > 6.4:
            whole.scale_to_fit_height(6.4)
        whole.move_to([0, 1.0, 0])
        self._parts = parts
        for p in parts:
            self.content_group.add(p)
        focus = parts[min(len(parts) - 1, max(1, len(parts) // 2))]
        self.focus_target = focus
        self.kinetic_elements.add(*[p for p in parts if not isinstance(p, (Line, Arrow))])
        self.add(self.title, self.sub, self.content_group)

    def get_build_steps(self):
        return [[p] for p in self._parts]


def _make_class(key: str):
    return type(f"Gallery_{key}", (GalleryComposition,), {"DESIGN_KEY": key})


def gallery_registry() -> Dict[str, type]:
    return {key: _make_class(key) for key in GALLERY}


# Families live in gallery_families_*.py; importing them registers their designs.
import importlib as _importlib  # noqa: E402

for _mod in ("gallery_families_1", "gallery_families_2", "gallery_families_3"):
    try:
        _importlib.import_module(f"manim_engine.primitives.{_mod}")
    except ModuleNotFoundError as _e:
        if _mod not in str(_e):
            raise

# Register here too, so importing this module first (tests, tools) still fills the registry.
from manim_engine.primitives.visual_compositions import BLUEPRINT_COMPOSITION_REGISTRY as _REG  # noqa: E402

_REG.update(gallery_registry())
