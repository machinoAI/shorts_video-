"""Diagram gallery, families 16-28 (see diagram_gallery.py)."""

import math

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, ORIGIN, PI, TAU, Annulus, Arc, ArcBetweenPoints, Circle, CurvedArrow,
                   DashedLine, Dot, Ellipse, Line, Polygon, Rectangle, RoundedRectangle, Square, Triangle, VGroup,
                   VMobject)

from manim_engine.primitives.diagram_gallery import (
    AMBER, CORAL, CYAN, DARK, MINT, PANEL, ROSE, SLATE, VIOLET, WHITE,
    T, arrow, cells, chip, design, icon_camera, icon_card, icon_chip, icon_db, icon_doc, icon_image,
    icon_magnifier, icon_robot, icon_user, link, node, token,
)


def _smooth(points, color, width=3.0, opacity=1.0):
    c = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    c.set_points_smoothly([np.array(p, dtype=float) for p in points])
    return c


# 16 ---------------------------------------------------------------------------- image patches
@design("image_patches", ["patchify", "kernel", "zoom"],
        ["image", "images", "vision", "pixel", "pixels", "patch", "patches", "vit", "convolution", "cnn",
         "visual", "photo", "picture", "segmentation", "detect", "detection", "multimodal"],
        ["VISION", "image", "patches", "features", "detail"], describes="Pictures become pieces the model can read")
def image_patches(L, P, v):
    rng = np.random.default_rng(3)
    shades = rng.random((4, 4))
    if v == 0:
        img = cells(4, 4, size=0.68, gap=0.0, color_fn=lambda r, c: (P.cycle((r + c) % 3), 0.25 + 0.6 * shades[r, c])).move_to([-1.9, 1.2, 0])
        frame = Rectangle(width=img.width + 0.1, height=img.height + 0.1, stroke_color=WHITE, stroke_width=2).move_to(img)
        seq = VGroup(*[Square(side_length=0.42, stroke_color=DARK, stroke_width=1, fill_color=img[i].get_fill_color(), fill_opacity=0.85)
                       for i in range(0, 16, 2)]).arrange(RIGHT, buff=0.12).move_to([0, -1.6, 0])
        enc = node(L[3], w=2.2, h=0.8, color=MINT).move_to([1.9, 1.2, 0])
        return [VGroup(frame, img, T(L[1], 10, SLATE).next_to(frame, UP, buff=0.15)),
                VGroup(arrow(frame.get_bottom(), seq.get_top() + LEFT * 0.8, P.accent, 2.6), seq, T(L[2], 10, P.accent).next_to(seq, DOWN, buff=0.15)),
                VGroup(arrow(seq.get_right() + UP * 0.1, enc.get_bottom(), MINT, 2.6), enc)]
    if v == 1:
        grid = cells(6, 6, size=0.6, gap=0.04, color_fn=lambda r, c: (SLATE, 0.08 + 0.18 * ((r * 7 + c * 3) % 5) / 5)).move_to([0, 1.3, 0])
        win = Square(side_length=0.6 * 3 + 0.08, stroke_color=AMBER, stroke_width=4, fill_color=AMBER, fill_opacity=0.12).move_to(grid[7])
        win.align_to(grid[0], UP).align_to(grid[0], LEFT).shift(RIGHT * 0.64 + DOWN * 0.64)
        out = cells(4, 4, size=0.4, gap=0.04, color_fn=lambda r, c: (MINT, 0.15 + 0.5 * ((r + c) % 3 == 0))).next_to(grid, DOWN, buff=0.9)
        out[5].set_fill(AMBER, 0.9)
        return [VGroup(grid, T(L[1], 10, SLATE).next_to(grid, UP, buff=0.15)), VGroup(win, chip("FILTER", AMBER).next_to(grid, RIGHT, buff=-1.2).shift(UP * 2.0)),
                VGroup(arrow(win.get_bottom(), out[5].get_top(), AMBER, 2.4, 0.05), out, T(L[3], 10, MINT).next_to(out, DOWN, buff=0.15))]
    pic = VGroup(icon_image(P.accent, 3.0)).move_to([-0.9, 1.3, 0])
    lens = VGroup(icon_magnifier(AMBER, 2.2)).move_to([0.2, 1.0, 0])
    inset = RoundedRectangle(corner_radius=0.15, width=2.6, height=2.6, stroke_color=AMBER, stroke_width=2.6, fill_color=PANEL, fill_opacity=0.95).move_to([1.8, -1.6, 0])
    zoom = cells(4, 4, size=0.5, gap=0.05, color_fn=lambda r, c: (P.accent, 0.2 + 0.6 * shades[r, c])).move_to(inset)
    rays = VGroup(DashedLine(lens.get_center() + UP * 0.2, inset.get_corner(UP + LEFT), stroke_color=AMBER, stroke_width=1.6),
                  DashedLine(lens.get_center() + RIGHT * 0.2, inset.get_corner(UP + RIGHT), stroke_color=AMBER, stroke_width=1.6))
    return [VGroup(pic, T(L[1], 10, P.accent).next_to(pic, UP, buff=0.15)), lens, VGroup(rays, inset, zoom, T(L[4], 10, AMBER).next_to(inset, DOWN, buff=0.15))]


# 17 ---------------------------------------------------------------------------- noise to signal
@design("denoise", ["strip", "spiral", "reverse"],
        ["diffusion", "noise", "denoise", "denoising", "generate", "generation", "image generation", "sample",
         "sampling", "refine", "step", "steps", "video generation", "flow matching", "latent"],
        ["DENOISING", "pure noise", "rough shape", "clean result", "add noise"], describes="Noise is removed step by step")
def denoise(L, P, v):
    rng = np.random.default_rng(9)

    def frame(level, size=1.5):
        sq = RoundedRectangle(corner_radius=0.1, width=size, height=size, stroke_color=SLATE, stroke_width=1.8, fill_color=PANEL, fill_opacity=1)
        n = int(60 * level) + 4
        dots = VGroup(*[Dot([rng.uniform(-0.45, 0.45) * size, rng.uniform(-0.45, 0.45) * size, 0], radius=0.025 * size,
                            color=SLATE, fill_opacity=0.8) for _ in range(n)])
        shape = Circle(radius=0.32 * size, stroke_color=P.accent, stroke_width=3, stroke_opacity=1 - level,
                       fill_color=P.accent, fill_opacity=0.35 * (1 - level))
        return VGroup(sq, dots, shape)
    levels = [1.0, 0.66, 0.33, 0.0]
    if v == 0:
        frames = VGroup(*[frame(l, 1.5) for l in levels]).arrange(RIGHT, buff=0.35)
        arrows = VGroup(*[arrow(a.get_right(), b.get_left(), P.accent, 2.2, 0.04) for a, b in zip(frames, frames[1:])])
        tags = VGroup(T(L[1], 9, SLATE).next_to(frames[0], DOWN, buff=0.2), T(L[3], 9, MINT).next_to(frames[-1], DOWN, buff=0.2))
        return [VGroup(frames[0], tags[0]), VGroup(arrows[0], frames[1]), VGroup(arrows[1], frames[2]), VGroup(arrows[2], frames[3], tags[1])]
    if v == 1:
        pos = [(-1.7, 1.9), (1.7, 1.9), (1.7, -1.3), (-1.7, -1.3)]
        frames = [frame(l, 2.0).move_to([x, y, 0]) for l, (x, y) in zip(levels, pos)]
        arrows = [arrow(frames[0].get_right(), frames[1].get_left(), P.accent, 2.6), arrow(frames[1].get_bottom(), frames[2].get_top(), P.accent, 2.6),
                  arrow(frames[2].get_left(), frames[3].get_right(), P.accent, 2.6)]
        return [VGroup(frames[0], T(L[1], 10, SLATE).next_to(frames[0], UP, buff=0.15)), VGroup(arrows[0], frames[1]),
                VGroup(arrows[1], frames[2], T(L[2], 10, P.accent).next_to(frames[2], DOWN, buff=0.15)),
                VGroup(arrows[2], frames[3], T(L[3], 10, MINT).next_to(frames[3], DOWN, buff=0.15))]
    clean, noisy = frame(0.0, 2.2).move_to([-1.8, 0.6, 0]), frame(1.0, 2.2).move_to([1.8, 0.6, 0])
    fwd = CurvedArrow(clean.get_top() + UP * 0.1, noisy.get_top() + UP * 0.1, angle=-PI / 3, color=CORAL, stroke_width=3)
    back = CurvedArrow(noisy.get_bottom() + DOWN * 0.1, clean.get_bottom() + DOWN * 0.1, angle=-PI / 3, color=MINT, stroke_width=3.5)
    return [VGroup(clean, T(L[3], 10, MINT).next_to(clean, DOWN, buff=0.15)),
            VGroup(fwd, chip(L[4], CORAL).next_to(fwd, UP, buff=0.1), noisy),
            VGroup(back, chip("LEARNED REVERSE", MINT).next_to(back, DOWN, buff=0.1))]


# 18 ---------------------------------------------------------------------------- retrieval
@design("retrieval", ["library", "fan", "lookup"],
        ["retrieval", "retrieve", "rag", "documents", "document", "search", "index", "corpus", "database",
         "knowledge", "lookup", "fetch", "grounding", "citation", "sources", "context"],
        ["RETRIEVAL", "question", "documents", "best matches", "answer"], describes="Look it up before answering")
def retrieval(L, P, v):
    if v == 0:
        q = node(L[1], w=2.4, h=0.75, color=P.accent).move_to([0, 2.7, 0])
        shelf = VGroup(*[icon_doc(SLATE if i not in (1, 4) else MINT, 0.85) for i in range(6)]).arrange(RIGHT, buff=0.18).move_to([0, 0.6, 0])
        lab = T(L[2], 10, SLATE).next_to(shelf, DOWN, buff=0.2)
        picked = VGroup(shelf[1].copy(), shelf[4].copy())
        llm = node(L[4], w=2.6, h=0.85, color=MINT).move_to([0, -2.1, 0])
        return [q, VGroup(arrow(q.get_bottom(), shelf.get_top(), P.accent, 2.6), shelf, lab),
                VGroup(*[arrow(s.get_bottom(), llm.get_top(), MINT, 2.4, 0.15) for s in (shelf[1], shelf[4])]), llm]
    if v == 1:
        q = icon_card("user", L[1], P.accent, 1.2).move_to([-2.4, 0.6, 0])
        docs = VGroup()
        for i in range(5):
            a = PI / 2.6 - i * PI / 5.2
            d = icon_doc(MINT if i in (1, 2) else SLATE, 0.8).move_to([0.9 + 1.8 * math.cos(a), 0.6 + 2.4 * math.sin(a), 0])
            docs.add(d)
        rays = VGroup(*[link(q[0].get_right(), d.get_left(), MINT if i in (1, 2) else SLATE, 2.4 if i in (1, 2) else 1.2, 0.9 if i in (1, 2) else 0.4)
                        for i, d in enumerate(docs)])
        tag = chip(L[3], MINT).next_to(docs, DOWN, buff=0.35)
        return [q, rays, docs, tag]
    db = VGroup(icon_db(P.accent, 1.8)).move_to([-2.0, 0.4, 0])
    query = chip(L[1], AMBER).move_to([-2.0, 2.6, 0])
    rows = VGroup(*[RoundedRectangle(corner_radius=0.06, width=2.6, height=0.42, stroke_color=MINT if i < 2 else DARK, stroke_width=1.6,
                                     fill_color=MINT if i < 2 else PANEL, fill_opacity=0.2 if i < 2 else 0.8) for i in range(5)]).arrange(DOWN, buff=0.14).move_to([1.5, 0.4, 0])
    return [VGroup(db, T(L[2], 10, P.accent).next_to(db, DOWN, buff=0.2)), VGroup(query, arrow(query.get_bottom(), db.get_top(), AMBER, 2.6)),
            VGroup(arrow(db.get_right(), rows.get_left(), P.accent, 2.6), rows), chip(L[3], MINT).next_to(rows, DOWN, buff=0.3)]


# 19 ---------------------------------------------------------------------------- compression
@design("compression", ["squeeze", "staircase", "lowrank"],
        ["compress", "compression", "quantization", "quantize", "smaller", "shrink", "distill", "distillation",
         "low-rank", "lora", "prune", "pruning", "efficient", "bits", "precision", "memory footprint", "cheaper"],
        ["COMPRESSION", "big model", "small model", "kept", "lost"], describes="Same job, much less to store")
def compression(L, P, v):
    if v == 0:
        big = cells(6, 6, size=0.42, gap=0.05, color_fn=lambda r, c: (P.accent, 0.3 + 0.5 * ((r * c) % 3 == 0))).move_to([-2.0, 0.6, 0])
        small = cells(3, 3, size=0.42, gap=0.05, color_fn=lambda r, c: (MINT, 0.6)).move_to([2.2, 0.6, 0])
        jaws = VGroup(Polygon([-0.3, 1.6, 0], [0.5, 0.75, 0], [0.5, 0.45, 0], [-0.3, -0.4, 0], stroke_width=0, fill_color=SLATE, fill_opacity=0.0),
                      arrow([-0.4, 1.4, 0], [0.6, 0.85, 0], AMBER, 3, 0), arrow([-0.4, -0.2, 0], [0.6, 0.35, 0], AMBER, 3, 0))
        return [VGroup(big, T(L[1], 10, P.accent).next_to(big, DOWN, buff=0.2)), jaws, VGroup(small, T(L[2], 10, MINT).next_to(small, DOWN, buff=0.2))]
    if v == 1:
        ax = VGroup(Line([-3.0, -1.8, 0], [3.0, -1.8, 0], stroke_color=DARK, stroke_width=2))
        smooth = _smooth([[x, 1.6 * math.sin(x * 0.9) + 0.2, 0] for x in np.linspace(-3, 3, 30)], SLATE, 2.5, 0.8)
        steps = VMobject(stroke_color=P.accent, stroke_width=4)
        pts = []
        xs = np.linspace(-3, 3, 9)
        for a, b in zip(xs, xs[1:]):
            y = round((1.6 * math.sin(((a + b) / 2) * 0.9) + 0.2) / 0.8) * 0.8
            pts += [[a, y, 0], [b, y, 0]]
        steps.set_points_as_corners(pts)
        tags = VGroup(chip("ORIGINAL", SLATE).move_to([-2.0, 2.6, 0]), chip("FEWER LEVELS", P.accent).move_to([1.8, 2.6, 0]))
        return [VGroup(ax, smooth, tags[0]), steps, tags[1]]
    W = Rectangle(width=2.8, height=2.8, stroke_color=SLATE, stroke_width=2, fill_color=SLATE, fill_opacity=0.12).move_to([-1.9, 0.6, 0])
    eq = T("≈", 26, WHITE, upper=False).move_to([-0.15, 0.6, 0])
    A = Rectangle(width=0.5, height=2.8, stroke_color=P.accent, stroke_width=2, fill_color=P.accent, fill_opacity=0.35).move_to([0.75, 0.6, 0])
    B = Rectangle(width=2.0, height=0.5, stroke_color=MINT, stroke_width=2, fill_color=MINT, fill_opacity=0.35).move_to([2.25, 1.75, 0])
    return [VGroup(W, T(L[1], 10, SLATE).next_to(W, DOWN, buff=0.2)), eq, VGroup(A, B, T(L[2], 10, MINT).next_to(A, DOWN, buff=0.2).shift(RIGHT * 0.8))]


# 20 ---------------------------------------------------------------------------- draft and verify
@design("draft_verify", ["relay", "checks", "review"],
        ["speculative", "draft", "verify", "verifier", "check", "checks", "accept", "reject", "proposal",
         "propose", "critic", "judge", "small model", "large model", "validate", "proof", "test"],
        ["DRAFT & VERIFY", "drafter", "verifier", "accepted", "rejected"], describes="A fast guess, a careful check")
def draft_verify(L, P, v):
    if v == 0:
        fast = icon_card("robot", L[1], AMBER, 1.1).move_to([-2.3, 1.6, 0])
        big = icon_card("brain", L[2], VIOLET, 1.3).move_to([2.3, 1.6, 0])
        toks = VGroup(*[token("", MINT if i < 3 else CORAL, w=0.7, h=0.5) for i in range(5)]).arrange(RIGHT, buff=0.12).move_to([0, -1.2, 0])
        marks = VGroup(*[T("✓" if i < 3 else "✗", 14, MINT if i < 3 else CORAL, upper=False).next_to(t, DOWN, buff=0.12) for i, t in enumerate(toks)])
        return [fast, VGroup(arrow(fast.get_bottom(), toks.get_left() + UP * 0.2, AMBER, 2.6), toks), VGroup(big, arrow(toks.get_right() + UP * 0.2, big.get_bottom(), VIOLET, 2.6)), marks]
    if v == 1:
        rows = VGroup()
        for i in range(4):
            ok = i != 2
            box = Square(side_length=0.5, stroke_color=MINT if ok else CORAL, stroke_width=2.4, fill_color=PANEL, fill_opacity=1)
            mark = T("✓" if ok else "✗", 14, MINT if ok else CORAL, upper=False).move_to(box)
            bar = RoundedRectangle(corner_radius=0.08, width=4.2, height=0.5, stroke_color=DARK, stroke_width=1.5, fill_color=SLATE, fill_opacity=0.1)
            row = VGroup(box, mark, bar).arrange(RIGHT, buff=0.25)
            mark.move_to(box)
            rows.add(VGroup(row, T(L[(i % 4) + 1], 10, WHITE).move_to(bar)))
        rows.arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        return [rows[0], rows[1], rows[2], rows[3]]
    doc = VGroup(icon_doc(P.accent, 2.0)).move_to([-1.8, 0.8, 0])
    lens = VGroup(icon_magnifier(AMBER, 1.6)).move_to([-0.9, 0.2, 0])
    good = chip(L[3], MINT).move_to([1.9, 1.6, 0])
    bad = chip(L[4], CORAL).move_to([1.9, -0.4, 0])
    return [VGroup(doc, T(L[1], 10, P.accent).next_to(doc, UP, buff=0.2)), lens,
            VGroup(arrow(lens.get_right(), good.get_left(), MINT, 2.6), good), VGroup(arrow(lens.get_right(), bad.get_left(), CORAL, 2.6), bad)]


# 21 ---------------------------------------------------------------------------- qualitative gauge
@design("gauge", ["dial", "thermometer", "battery"],
        ["efficiency", "faster", "speed", "speedup", "cost", "cheaper", "energy", "power", "level", "score",
         "accuracy", "performance", "boost", "improve", "reduce", "save", "budget"],
        ["PERFORMANCE", "before", "after", "low", "high"], describes="Where it lands, low to high")
def gauge(L, P, v):
    if v == 0:
        segs = VGroup(*[Arc(radius=2.4, start_angle=PI - i * PI / 5, angle=-PI / 5 + 0.04, stroke_width=16,
                            stroke_color=[CORAL, AMBER, AMBER, MINT, MINT][i]) for i in range(5)]).shift(DOWN * 0.4)
        hub = Dot(segs.get_center() + DOWN * 1.2, radius=0.14, color=WHITE)
        c = hub.get_center()
        old = Line(c, c + 2.0 * np.array([math.cos(PI * 0.8), math.sin(PI * 0.8), 0]), stroke_color=SLATE, stroke_width=4, stroke_opacity=0.6)
        new = Line(c, c + 2.1 * np.array([math.cos(PI * 0.2), math.sin(PI * 0.2), 0]), stroke_color=WHITE, stroke_width=5)
        tags = VGroup(T(L[3], 10, CORAL).next_to(segs, LEFT, buff=-0.6).shift(DOWN * 1.5), T(L[4], 10, MINT).next_to(segs, RIGHT, buff=-0.6).shift(DOWN * 1.5))
        return [VGroup(segs, tags), VGroup(hub, old, chip(L[1], SLATE).next_to(hub, DOWN, buff=0.35).shift(LEFT * 1.0)),
                VGroup(new, chip(L[2], WHITE).next_to(hub, DOWN, buff=0.35).shift(RIGHT * 1.0))]
    if v == 1:
        tubes = VGroup()
        for i, (lvl, col, lab) in enumerate([(0.3, SLATE, L[1]), (0.85, P.accent, L[2])]):
            tube = RoundedRectangle(corner_radius=0.35, width=0.7, height=4.4, stroke_color=col, stroke_width=2.4, fill_color=PANEL, fill_opacity=1)
            bulb = Circle(radius=0.55, stroke_color=col, stroke_width=2.4, fill_color=col, fill_opacity=0.8).next_to(tube, DOWN, buff=-0.35)
            fill = RoundedRectangle(corner_radius=0.2, width=0.4, height=4.0 * lvl, stroke_width=0, fill_color=col, fill_opacity=0.8)
            fill.align_to(tube, DOWN).shift(UP * 0.2)
            tubes.add(VGroup(tube, fill, bulb, T(lab, 10, col).next_to(bulb, DOWN, buff=0.2)).move_to([-1.4 + 2.8 * i, 0.4, 0]))
        return [tubes[0], tubes[1], VGroup(*[DashedLine([-2.4, y, 0], [2.4, y, 0], stroke_color=DARK, stroke_width=1.2) for y in (-0.8, 0.6, 2.0)])]
    cells_ = VGroup()
    for i, (n, col, lab) in enumerate([(1, CORAL, L[1]), (4, MINT, L[2])]):
        shell = RoundedRectangle(corner_radius=0.12, width=4.4, height=1.4, stroke_color=col, stroke_width=2.6, fill_color=PANEL, fill_opacity=1)
        cap = Rectangle(width=0.18, height=0.6, stroke_width=0, fill_color=col, fill_opacity=1).next_to(shell, RIGHT, buff=0.02)
        bars = VGroup(*[RoundedRectangle(corner_radius=0.06, width=0.85, height=1.0, stroke_width=0, fill_color=col, fill_opacity=0.85 if k < n else 0.08)
                        for k in range(4)]).arrange(RIGHT, buff=0.15).move_to(shell)
        cells_.add(VGroup(shell, cap, bars, T(lab, 10, col).next_to(shell, UP, buff=0.15)).move_to([0, 1.8 - 2.6 * i, 0]))
    return [cells_[0], cells_[1], arrow(cells_[0].get_bottom() + LEFT * 2.6, cells_[1].get_top() + LEFT * 2.6, AMBER, 3, 0.05)]


# 22 ---------------------------------------------------------------------------- venn
@design("venn", ["pair", "triple", "nested"],
        ["overlap", "combine", "combines", "intersection", "shared", "common", "hybrid", "blend",
         "merge", "union", "unify", "unified", "subset", "inside", "special case"],
        ["OVERLAP", "method A", "method B", "method C", "the sweet spot"], describes="Where the ideas meet")
def venn(L, P, v):
    if v == 2:
        rings = VGroup()
        for i, r in enumerate([2.8, 1.9, 1.0]):
            col = P.cycle(i)
            rings.add(VGroup(Circle(radius=r, stroke_color=col, stroke_width=2.6, fill_color=col, fill_opacity=0.07).move_to([0, -2.4 + r, 0]),))
        labs = VGroup(*[T(L[i + 1], 10, P.cycle(i)).move_to(rings[i].get_top() + DOWN * 0.35) for i in range(3)])
        labs[2].move_to(rings[2])
        return [VGroup(rings[0], labs[0]), VGroup(rings[1], labs[1]), VGroup(rings[2], labs[2])]
    n = 2 if v == 0 else 3
    centers = [(-1.0, 0.6), (1.0, 0.6)] if n == 2 else [(-0.95, 1.2), (0.95, 1.2), (0, -0.45)]
    r = 1.8 if n == 2 else 1.55
    circles = [Circle(radius=r, stroke_color=P.cycle(i), stroke_width=2.6, fill_color=P.cycle(i), fill_opacity=0.12).move_to([x, y, 0])
               for i, (x, y) in enumerate(centers)]
    labs = []
    for i, (x, y) in enumerate(centers):
        off = np.array([x, y, 0]) * (1.0 if n == 3 else 1.0)
        pos = np.array([x * 1.9, y + (0.9 if n == 3 and i < 2 else (-1.0 if n == 3 else 0)), 0]) if n == 3 else np.array([x * 1.9, y, 0])
        labs.append(T(L[i + 1], 10, P.cycle(i)).move_to(pos))
    mid = np.mean([c.get_center() for c in circles], axis=0)
    star = VGroup(Dot(mid, radius=0.16, color=WHITE), chip(L[4], WHITE).move_to(mid + DOWN * (2.7 if n == 2 else 3.2)))
    star.add(link(star[0].get_center(), star[1].get_top(), WHITE, 1.4, 0.7))
    parts = [VGroup(c, l) for c, l in zip(circles, labs)]
    return parts + [star]


# 23 ---------------------------------------------------------------------------- balance scale
@design("balance", ["tilted", "seesaw", "weights"],
        ["tradeoff", "trade-off", "balance", "cost", "benefit", "versus", "outweigh", "heavier", "lighter",
         "worth", "price", "pay", "sacrifice", "compromise"],
        ["TRADE-OFF", "quality", "cost", "wins", "gives up"], describes="What you gain against what you pay")
def balance(L, P, v):
    if v == 1:
        beam = Line([-3.0, -2.0, 0], [3.0, -0.8, 0], stroke_color=WHITE, stroke_width=6)
        pivot = Triangle(stroke_color=SLATE, stroke_width=2.4, fill_color=SLATE, fill_opacity=0.3).scale(0.5)
        pivot.next_to(beam.get_center(), DOWN, buff=0.0)
        a = icon_card("brain", L[1], P.accent, 1.0).next_to(beam.point_from_proportion(0.15), UP, buff=0.1)
        b = icon_card("gear", L[2], AMBER, 0.8).next_to(beam.point_from_proportion(0.85), UP, buff=0.1)
        return [VGroup(pivot, beam), a, b, chip(L[3], P.accent).next_to(a, UP, buff=0.25)]
    post = Line([0, -2.0, 0], [0, 2.0, 0], stroke_color=SLATE, stroke_width=5)
    base = Line([-1.0, -2.0, 0], [1.0, -2.0, 0], stroke_color=SLATE, stroke_width=6)
    tilt = 0.32 if v == 0 else 0.0
    beam = Line([-2.6, 2.0 - tilt * 2.6, 0], [2.6, 2.0 + tilt * 2.6, 0], stroke_color=WHITE, stroke_width=5)

    def pan(pt, col, label, k):
        strings = VGroup(Line(pt, pt + np.array([-0.8, -1.4, 0])), Line(pt, pt + np.array([0.8, -1.4, 0]))).set_stroke(SLATE, 1.6)
        dish = Arc(radius=0.9, start_angle=PI, angle=PI, stroke_color=col, stroke_width=3).stretch(0.4, 1).move_to(pt + np.array([0, -1.55, 0]))
        weights = VGroup(*[RoundedRectangle(corner_radius=0.05, width=0.45, height=0.32, stroke_width=0, fill_color=col, fill_opacity=0.85) for _ in range(k)]).arrange(RIGHT, buff=0.06)
        weights.next_to(dish, UP, buff=-0.15)
        return VGroup(strings, dish, weights, T(label, 10, col).next_to(dish, DOWN, buff=0.25))
    left = pan(beam.get_start(), P.accent, L[1], 3 if v == 0 else 2)
    right = pan(beam.get_end(), AMBER, L[2], 1 if v == 0 else 2)
    if v == 2:
        eq = chip("EVEN", MINT).move_to([0, 2.7, 0])
        return [VGroup(post, base, beam), left, right, eq]
    return [VGroup(post, base, beam), left, right]


# 24 ---------------------------------------------------------------------------- route map
@design("route_map", ["path", "maze", "metro"],
        ["route", "path", "navigate", "navigation", "map", "plan", "planning", "shortest", "journey", "maze",
         "goal", "waypoint", "trajectory", "explore", "travel", "directions"],
        ["ROUTE", "start", "goal", "detour", "shortcut"], describes="Finding the way from here to there")
def route_map(L, P, v):
    if v == 1:
        maze = VGroup()
        walls = [((-3, 3), (3, 3)), ((-3, -3), (3, -3)), ((-3, 3), (-3, -1.8)), ((3, 1.8), (3, -3)), ((-1.8, 3), (-1.8, 0.6)),
                 ((-0.6, 1.8), (-0.6, -1.8)), ((-1.8, -0.6), (-0.6, -0.6)), ((0.6, 3), (0.6, 0.6)), ((0.6, -0.6), (1.8, -0.6)),
                 ((1.8, 1.8), (1.8, -1.8)), ((-1.8, -1.8), (-1.8, -3)), ((0.6, -1.8), (0.6, -3))]
        for a, b in walls:
            maze.add(Line([*a, 0], [*b, 0], stroke_color=SLATE, stroke_width=4))
        path = VMobject(stroke_color=MINT, stroke_width=5).set_points_as_corners(
            [[-2.4, 2.4, 0], [-2.4, 0, 0], [-1.2, 0, 0], [-1.2, -1.2, 0], [0, -1.2, 0], [0, 2.4, 0], [1.2, 2.4, 0], [1.2, 0, 0], [2.4, 0, 0], [2.4, -2.4, 0]])
        s, g = Dot([-2.4, 2.4, 0], radius=0.18, color=P.accent), Dot([2.4, -2.4, 0], radius=0.18, color=MINT)
        return [maze, VGroup(s, T(L[1], 10, P.accent).next_to(s, RIGHT, buff=0.15), g, T(L[2], 10, MINT).next_to(g, LEFT, buff=0.15)), path]
    if v == 2:
        lines = VGroup(
            VMobject(stroke_color=P.accent, stroke_width=7).set_points_as_corners([[-3, 2.2, 0], [-1, 2.2, 0], [0.4, 0.8, 0], [0.4, -2.4, 0]]),
            VMobject(stroke_color=AMBER, stroke_width=7).set_points_as_corners([[-3, -0.6, 0], [3, -0.6, 0]]),
            VMobject(stroke_color=VIOLET, stroke_width=7).set_points_as_corners([[3, 2.6, 0], [1.8, 1.4, 0], [1.8, -2.4, 0]]))
        stops = VGroup(*[Circle(radius=0.17, stroke_color=WHITE, stroke_width=3, fill_color=PANEL, fill_opacity=1).move_to(p)
                         for p in ([-3, 2.2, 0], [-1, 2.2, 0], [0.4, -0.6, 0], [1.8, -0.6, 0], [-3, -0.6, 0], [3, -0.6, 0], [1.8, 1.4, 0], [0.4, -2.4, 0])])
        tags = VGroup(T(L[1], 9, P.accent).next_to(stops[0], UP, buff=0.15), T(L[2], 9, VIOLET).next_to(stops[6], RIGHT, buff=0.15),
                      chip(L[4], AMBER).next_to(stops[2], DOWN, buff=0.3).shift(RIGHT * 0.7))
        return [lines[0], lines[1], lines[2], VGroup(stops, tags)]
    blocks = VGroup(*[RoundedRectangle(corner_radius=0.08, width=1.1, height=0.9, stroke_width=0, fill_color=DARK, fill_opacity=0.6)
                      .move_to([-2.4 + 1.6 * (i % 4), 2.2 - 1.5 * (i // 4), 0]) for i in range(12)])
    s, g = Dot([-3.1, 2.95, 0], radius=0.18, color=P.accent), Dot([3.0, -1.5, 0], radius=0.18, color=MINT)
    long = VMobject(stroke_color=CORAL, stroke_width=3, stroke_opacity=0.7).set_points_as_corners(
        [[-3.1, 2.95, 0], [-3.1, -1.5 + 0.0, 0], [-3.1, -2.4, 0], [3.0, -2.4, 0], [3.0, -1.5, 0]])
    short = VMobject(stroke_color=MINT, stroke_width=5).set_points_as_corners(
        [[-3.1, 2.95, 0], [-1.6, 2.95, 0], [-1.6, 1.45, 0], [0.8, 1.45, 0], [0.8, -0.75, 0], [3.0, -0.75, 0], [3.0, -1.5, 0]])
    return [VGroup(blocks, s, g, T(L[1], 9, P.accent).next_to(s, UP, buff=0.1), T(L[2], 9, MINT).next_to(g, RIGHT, buff=0.1)),
            VGroup(long, chip(L[3], CORAL).move_to([0, -2.85, 0])), VGroup(short, chip(L[4], MINT).move_to([0.0, 0.35, 0]))]


# 25 ---------------------------------------------------------------------------- robot scene
@design("robot_scene", ["arm", "rover", "sense_act"],
        ["robot", "robotics", "arm", "grasp", "manipulation", "embodied", "policy", "motor", "action", "actions",
         "sensor", "sensors", "control", "physical", "real world", "humanoid", "locomotion", "vla"],
        ["ROBOT", "camera", "policy", "motors", "target"], describes="See, decide, move")
def robot_scene(L, P, v):
    if v == 0:
        table = Line([-3.2, -2.2, 0], [3.2, -2.2, 0], stroke_color=SLATE, stroke_width=4)
        base = Rectangle(width=1.0, height=0.4, stroke_color=P.accent, stroke_width=2.4, fill_color=PANEL, fill_opacity=1).move_to([-2.2, -2.0, 0])
        j0, j1, j2 = np.array([-2.2, -1.8, 0]), np.array([-1.4, 0.6, 0]), np.array([0.8, 0.9, 0])
        arm = VGroup(Line(j0, j1, stroke_color=P.accent, stroke_width=9), Line(j1, j2, stroke_color=P.accent, stroke_width=8),
                     *[Circle(radius=0.17, stroke_color=WHITE, stroke_width=2.5, fill_color=PANEL, fill_opacity=1).move_to(j) for j in (j0, j1, j2)])
        grip = VGroup(Line(j2, j2 + np.array([0.35, -0.55, 0])), Line(j2, j2 + np.array([-0.15, -0.6, 0]))).set_stroke(WHITE, 4)
        obj = RoundedRectangle(corner_radius=0.08, width=0.8, height=0.8, stroke_color=AMBER, stroke_width=2.6, fill_color=AMBER, fill_opacity=0.25).move_to([1.6, -1.8, 0])
        traj = DashedLine(j2 + np.array([0.1, -0.7, 0]), obj.get_top() + UP * 0.1, stroke_color=MINT, stroke_width=2.4)
        return [VGroup(table, base, T(L[0], 11, P.accent).next_to(base, DOWN, buff=0.25)), VGroup(arm, grip), VGroup(obj, T(L[4], 10, AMBER).next_to(obj, RIGHT, buff=0.2)), traj]
    if v == 1:
        floor = cells(5, 6, size=0.95, gap=0.06, color_fn=lambda r, c: (DARK, 0.25 if (r + c) % 2 else 0.12))
        obst = VGroup(*[floor[i].copy().set_fill(CORAL, 0.45) for i in (8, 9, 15, 20, 21)])
        rover = icon_robot(P.accent, 0.8).move_to(floor[24])
        goal = Dot(floor[5].get_center(), radius=0.22, color=MINT)
        path = VMobject(stroke_color=MINT, stroke_width=4).set_points_as_corners(
            [floor[24].get_center(), floor[25].get_center(), floor[13].get_center(), floor[7].get_center(), floor[1].get_center(), floor[5].get_center()])
        return [VGroup(floor, obst), VGroup(rover, T(L[0], 10, P.accent).next_to(floor, DOWN, buff=0.2)), VGroup(goal, T(L[4], 10, MINT).next_to(floor, UP, buff=0.2)), path]
    cam = icon_card("camera", L[1], P.accent, 1.1).move_to([0, 2.4, 0])
    brain = icon_card("brain", L[2], VIOLET, 1.2).move_to([0, 0.1, 0])
    mot = icon_card("gear", L[3], MINT, 1.0).move_to([0, -2.2, 0])
    back = CurvedArrow(mot.get_right() + RIGHT * 0.3, cam.get_right() + RIGHT * 0.3, angle=PI / 2.2, color=AMBER, stroke_width=3)
    return [cam, VGroup(arrow(cam.get_bottom(), brain.get_top(), P.accent, 3), brain), VGroup(arrow(brain.get_bottom(), mot.get_top(), VIOLET, 3), mot),
            VGroup(back, chip("WORLD CHANGES", AMBER).next_to(back, RIGHT, buff=0.1).scale(0.9))]


# 26 ---------------------------------------------------------------------------- camera / 3D
@design("camera_3d", ["rays", "multiview", "depth"],
        ["3d", "camera", "cameras", "view", "views", "depth", "scene", "nerf", "gaussian", "splatting",
         "reconstruction", "geometry", "point cloud", "render", "rendering", "spatial", "multi-view"],
        ["3D SCENE", "camera", "object", "depth", "views"], describes="Seeing a scene from many angles")
def camera_3d(L, P, v):
    def cube(c, s, col):
        f = Square(side_length=s, stroke_color=col, stroke_width=2.4, fill_color=col, fill_opacity=0.15).move_to(c)
        off = np.array([s * 0.35, s * 0.35, 0])
        b = f.copy().shift(off).set_fill(opacity=0.05)
        edges = VGroup(*[Line(f.get_vertices()[i], b.get_vertices()[i], stroke_color=col, stroke_width=2) for i in range(4)])
        return VGroup(b, edges, f)
    if v == 0:
        cam = icon_camera(P.accent, 1.3).move_to([-2.4, 0.4, 0])
        obj = cube([1.6, 0.4, 0], 1.6, AMBER)
        rays = VGroup(*[DashedLine(cam.get_right(), obj[2].get_center() + np.array([-0.8, y, 0]), stroke_color=P.accent, stroke_width=1.6)
                        for y in (-0.7, -0.25, 0.25, 0.7)])
        hits = VGroup(*[Dot(obj[2].get_center() + np.array([-0.8, y, 0]), radius=0.07, color=WHITE) for y in (-0.7, -0.25, 0.25, 0.7)])
        return [VGroup(cam, T(L[1], 10, P.accent).next_to(cam, DOWN, buff=0.2)), VGroup(obj, T(L[2], 10, AMBER).next_to(obj, DOWN, buff=0.2)), rays, hits]
    if v == 1:
        obj = cube([0, 0.4, 0], 1.5, AMBER)
        cams = VGroup()
        for i in range(5):
            a = PI / 2 + TAU * i / 5
            cams.add(icon_camera(P.cycle(i), 0.8).move_to([2.7 * math.cos(a), 0.4 + 2.6 * math.sin(a), 0]))
        lines = VGroup(*[DashedLine(c.get_center(), obj[2].get_center(), stroke_color=SLATE, stroke_width=1.4) for c in cams])
        return [obj, VGroup(cams[:3], lines[:3]), VGroup(cams[3:], lines[3:]), chip(L[4], WHITE).next_to(obj, DOWN, buff=0.5)]
    planes = VGroup()
    for i in range(4):
        col = P.cycle(i)
        pl = Polygon([-2.2, -0.9, 0], [1.4, -0.9, 0], [2.2, 0.5, 0], [-1.4, 0.5, 0], stroke_color=col, stroke_width=2.2, fill_color=col, fill_opacity=0.1)
        planes.add(pl.move_to([0, 2.3 - i * 1.45, 0]))
    eye = icon_camera(WHITE, 0.8).move_to([-2.9, 3.1, 0])
    tag = VGroup(T("NEAR", 9, P.accent).next_to(planes[0], RIGHT, buff=0.1), T("FAR", 9, P.cycle(3)).next_to(planes[3], RIGHT, buff=0.1))
    return [VGroup(eye, planes[0], tag[0]), planes[1], planes[2], VGroup(planes[3], tag[1], T(L[3], 10, WHITE).next_to(planes, DOWN, buff=0.2))]


# 27 ---------------------------------------------------------------------------- probability bars (qualitative)
@design("prob_bars", ["choices", "temperature", "sample"],
        ["probability", "probabilities", "distribution", "likely", "sample", "sampling", "temperature",
         "softmax", "logits", "confidence", "uncertain", "uncertainty", "guess", "predict", "prediction", "chance"],
        ["NEXT WORD", "cat", "dog", "car", "sky"], describes="How likely each option is")
def prob_bars(L, P, v):
    words = [L[i] for i in range(1, 5)] + ["…"]
    heights = [2.8, 1.6, 0.9, 0.5, 0.3]

    def bars(hs, col_top, w=0.8, gap=0.35):
        g = VGroup(*[RoundedRectangle(corner_radius=0.06, width=w, height=max(h, 0.08), stroke_width=0,
                                      fill_color=col_top if i == 0 else SLATE, fill_opacity=0.85) for i, h in enumerate(hs)])
        g.arrange(RIGHT, buff=gap, aligned_edge=DOWN)
        return g
    if v == 1:
        sharp = bars([3.0, 0.5, 0.25, 0.15, 0.1], P.accent, 0.5, 0.18).move_to([-1.75, 0.6, 0], aligned_edge=DOWN).shift(DOWN * 1.6)
        flat = bars([1.4, 1.2, 1.0, 0.9, 0.8], MINT, 0.5, 0.18).move_to([1.75, 0.6, 0], aligned_edge=DOWN).shift(DOWN * 1.6)
        tags = VGroup(chip("COLD · SURE", P.accent).next_to(sharp, DOWN, buff=0.3), chip("HOT · VARIED", MINT).next_to(flat, DOWN, buff=0.3))
        return [VGroup(sharp, tags[0]), VGroup(flat, tags[1]), T(L[0], 12, WHITE).next_to(VGroup(sharp, flat), UP, buff=0.6)]
    b = bars(heights, P.accent).move_to([0, -0.6, 0], aligned_edge=DOWN).shift(DOWN * 0.8)
    labels = VGroup(*[T(w, 9, WHITE, maxw=1.05).next_to(bar, DOWN, buff=0.15) for w, bar in zip(words, b)])
    if v == 2:
        pick = b[1].copy().set_fill(AMBER, 0.95)
        dice = RoundedRectangle(corner_radius=0.12, width=0.8, height=0.8, stroke_color=AMBER, stroke_width=2.6, fill_color=PANEL, fill_opacity=1).move_to([2.6, 2.2, 0])
        pips = VGroup(*[Dot(dice.get_center() + np.array(o) * 0.2, radius=0.06, color=AMBER) for o in ((-1, 1, 0), (0, 0, 0), (1, -1, 0))])
        return [VGroup(b, labels), VGroup(dice, pips), VGroup(arrow(dice.get_bottom(), b[1].get_top(), AMBER, 2.6), pick)]
    head = node(L[0], w=3.0, h=0.8, color=P.accent).next_to(b, UP, buff=0.9)
    return [VGroup(head, arrow(head.get_bottom(), b.get_top() + UP * 0.1, P.accent, 2.4)), VGroup(b[:2], labels[:2]), VGroup(b[2:], labels[2:])]


# 28 ---------------------------------------------------------------------------- chat / context window
@design("context_window", ["chat", "sliding", "long_doc"],
        ["chat", "conversation", "assistant", "chatbot", "context", "context window", "long context", "message",
         "messages", "prompt", "dialogue", "history", "window", "tokens", "remember", "forget"],
        ["CONTEXT", "user asks", "model answers", "still in view", "forgotten"], describes="What the model can see right now")
def context_window(L, P, v):
    if v == 0:
        phone = RoundedRectangle(corner_radius=0.35, width=4.6, height=6.0, stroke_color=SLATE, stroke_width=2.4, fill_color=PANEL, fill_opacity=0.95).move_to([0, 0.5, 0])
        bubbles = VGroup()
        for i in range(4):
            mine = i % 2 == 0
            col = P.accent if mine else MINT
            b = RoundedRectangle(corner_radius=0.22, width=2.8, height=0.75, stroke_color=col, stroke_width=2, fill_color=col, fill_opacity=0.16)
            b.add(T(L[1] if mine else L[2], 10, WHITE).move_to(b))
            b.move_to([0.55 if mine else -0.55, 2.4 - i * 1.25, 0])
            bubbles.add(b)
        return [phone, bubbles[0], bubbles[1], VGroup(bubbles[2], bubbles[3])]
    if v == 1:
        toks = VGroup(*[Square(side_length=0.48, stroke_color=DARK, stroke_width=1, fill_color=SLATE if i < 4 else P.accent,
                               fill_opacity=0.12 if i < 4 else 0.45) for i in range(12)]).arrange(RIGHT, buff=0.06).move_to([0, 0.6, 0])
        win = RoundedRectangle(corner_radius=0.08, width=0.54 * 8 + 0.1, height=0.8, stroke_color=AMBER, stroke_width=3.5).move_to(VGroup(*toks[4:]))
        slide = arrow(win.get_top() + UP * 0.35 + LEFT * 0.8, win.get_top() + UP * 0.35 + RIGHT * 0.8, AMBER, 3, 0)
        tags = VGroup(chip(L[4], SLATE).next_to(toks[:4], DOWN, buff=0.35), chip(L[3], P.accent).next_to(win, DOWN, buff=0.35))
        return [toks, VGroup(win, slide), tags]
    page = RoundedRectangle(corner_radius=0.12, width=3.4, height=6.2, stroke_color=SLATE, stroke_width=2, fill_color=PANEL, fill_opacity=0.95).move_to([-0.9, 0.5, 0])
    lines = VGroup(*[Line([-2.3, 3.2 - i * 0.36, 0], [0.5 - 0.6 * (i % 3 == 2), 3.2 - i * 0.36, 0], stroke_color=SLATE, stroke_width=2, stroke_opacity=0.5) for i in range(16)])
    view = RoundedRectangle(corner_radius=0.08, width=3.6, height=1.6, stroke_color=AMBER, stroke_width=3.5, fill_color=AMBER, fill_opacity=0.08).move_to([-0.9, 0.0, 0])
    eye = icon_card("brain", L[0], VIOLET, 0.9).move_to([2.3, 0.0, 0])
    return [VGroup(page, lines), view, VGroup(arrow(view.get_right(), eye.get_left(), AMBER, 2.6), eye)]
