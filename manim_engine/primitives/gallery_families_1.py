"""Diagram gallery, families 1-15 (see diagram_gallery.py)."""

import math

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, ORIGIN, PI, TAU, Arc, ArcBetweenPoints, Circle, CurvedArrow,
                   DashedLine, Dot, Ellipse, Line, Polygon, Rectangle, RoundedRectangle, Square, VGroup,
                   VMobject)

from manim_engine.primitives.diagram_gallery import (
    AMBER, CORAL, CYAN, DARK, MINT, PANEL, ROSE, SLATE, VIOLET, WHITE,
    T, arrow, caption, cells, chip, design, icon_card, icon_chip, icon_db, icon_doc, link, node, token,
)


# 1 ----------------------------------------------------------------------------- token conveyor
@design("token_conveyor", ["row", "column", "ring"],
        ["token", "tokens", "sequence", "stream", "text", "word", "words", "input", "prompt", "next token",
         "autoregressive", "generate", "decode", "vocabulary"],
        ["TOKEN STREAM", "the", "model", "reads", "each", "token"], describes="Tokens flow in order")
def token_conveyor(L, P, v):
    words = [L[i] for i in range(1, 6)]
    if v == 0:
        belt = VGroup(Line([-3.3, -0.45, 0], [3.3, -0.45, 0]), Line([-3.3, 0.45, 0], [3.3, 0.45, 0])).set_stroke(DARK, 2)
        toks = VGroup(*[token(w, P.cycle(i), w=1.15, h=0.6) for i, w in enumerate(words)]).arrange(RIGHT, buff=0.18)
        head = node(L[0], w=3.6, h=0.9, color=P.accent).next_to(belt, UP, buff=1.0)
        out = node("NEXT", w=1.6, h=0.7, color=MINT).next_to(toks[-1], DOWN, buff=1.1)
        feed = arrow(head.get_bottom(), toks[0].get_top() + UP * 0.05, P.accent, 2.6)
        return [VGroup(belt, head), VGroup(feed, toks[:2]), toks[2:], arrow(toks[-1].get_bottom(), out.get_top(), MINT), out]
    if v == 1:
        toks = VGroup(*[token(w, P.cycle(i), w=2.2, h=0.62, size=11) for i, w in enumerate(words)]).arrange(DOWN, buff=0.22)
        chute = VGroup(Line(toks.get_corner(UP + LEFT) + LEFT * 0.25 + UP * 0.3, toks.get_corner(DOWN + LEFT) + LEFT * 0.25),
                       Line(toks.get_corner(UP + RIGHT) + RIGHT * 0.25 + UP * 0.3, toks.get_corner(DOWN + RIGHT) + RIGHT * 0.25)).set_stroke(DARK, 2.5)
        slot = node(L[0], w=3.4, h=0.85, color=P.accent).next_to(toks, DOWN, buff=0.7)
        return [chute, toks[:3], toks[3:], arrow(toks.get_bottom(), slot.get_top(), P.accent), slot]
    ring = VGroup()
    for i in range(8):
        a = PI / 2 - TAU * i / 8
        ring.add(token(words[i % 5], P.cycle(i), w=1.05, h=0.52).move_to([2.2 * math.cos(a), 2.2 * math.sin(a), 0]))
    hub = node(L[0], w=2.4, h=0.9, color=P.accent)
    spokes = VGroup(*[link(hub.get_center(), t.get_center(), SLATE, 1.2, 0.35) for t in ring])
    return [hub, ring[:4], ring[4:], spokes]


# 2 ----------------------------------------------------------------------------- heatmap / mask
@design("heatmap", ["grid", "causal", "sparse"],
        ["matrix", "attention", "weights", "score", "scores", "mask", "sparse", "causal", "similarity",
         "correlation", "heatmap", "pairwise", "quadratic"],
        ["SCORE MATRIX", "query", "key", "strong", "weak"], describes="Every pair gets a score")
def heatmap(L, P, v):
    n = 7
    rng = np.random.default_rng(7 + v)
    vals = rng.random((n, n))

    def fn(r, c):
        if v == 1 and c > r:
            return (DARK, 0.25)
        if v == 2 and not (abs(r - c) <= 1 or c == 0 or (r + c) % 5 == 0):
            return (DARK, 0.18)
        return (P.accent, 0.2 + 0.75 * vals[r, c])
    grid = cells(n, n, size=0.56, gap=0.07, color_fn=fn)
    rows = VGroup(*[T(f"{L[1]}", 9, SLATE).scale(0.9) for _ in range(1)]).next_to(grid, LEFT, buff=0.25).rotate(PI / 2)
    cols = T(L[2], 10, SLATE).next_to(grid, UP, buff=0.25)
    legend = VGroup(chip(L[3], P.accent), chip(L[4], SLATE)).arrange(RIGHT, buff=0.4).next_to(grid, DOWN, buff=0.4)
    label = {0: "FULL", 1: "CAUSAL MASK", 2: "SPARSE PATTERN"}[v]
    tag = chip(label, MINT if v else P.accent).next_to(legend, DOWN, buff=0.3)
    return [VGroup(rows, cols), grid[: n * 3], grid[n * 3:], VGroup(legend, tag)]


# 3 ----------------------------------------------------------------------------- attention arcs
@design("attention_arcs", ["arcs", "bipartite", "radial"],
        ["attention", "attend", "context", "relate", "relationship", "focus", "query", "key", "value",
         "self-attention", "cross-attention", "look back"],
        ["ATTENTION", "the", "robot", "picked", "the", "cup"], describes="Each word looks at the others")
def attention_arcs(L, P, v):
    words = [L[i] for i in range(1, 6)]
    if v == 0:
        toks = VGroup(*[token(w, P.cycle(i), w=1.2, h=0.6) for i, w in enumerate(words)]).arrange(RIGHT, buff=0.15).shift(DOWN * 1.2)
        arcs = VGroup()
        src = toks[4]
        for i, t in enumerate(toks[:4]):
            arcs.add(ArcBetweenPoints(src.get_top(), t.get_top(), angle=PI * 0.75,
                                      stroke_color=P.accent, stroke_width=1.5 + 1.5 * (i == 2), stroke_opacity=0.55 + 0.4 * (i == 2)))
        head = T(L[0], 14, P.accent).next_to(toks, UP, buff=2.6)
        return [VGroup(head, toks), arcs[:2], arcs[2:]]
    if v == 1:
        left = VGroup(*[token(w, P.accent, w=1.6, h=0.55) for w in words]).arrange(DOWN, buff=0.3).shift(LEFT * 2.2)
        right = VGroup(*[token(w, MINT, w=1.6, h=0.55) for w in words]).arrange(DOWN, buff=0.3).shift(RIGHT * 2.2)
        hl = T("QUERIES", 10, P.accent).next_to(left, UP, buff=0.3)
        hr = T("KEYS", 10, MINT).next_to(right, UP, buff=0.3)
        lines = VGroup()
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                w = 3.2 if (i + 2 * j) % 5 == 0 else 0.8
                lines.add(link(a.get_right(), b.get_left(), P.accent if w > 1 else SLATE, w, 0.9 if w > 1 else 0.3))
        return [VGroup(left, hl), VGroup(right, hr), lines]
    center = node(L[1], w=2.0, h=0.8, color=P.accent).set_z_index(3)
    outer = VGroup()
    for i in range(6):
        a = TAU * i / 6 + PI / 6
        outer.add(token(L[(i % 5) + 1] if i else L[0], P.cycle(i + 1), w=1.3, h=0.55).move_to([2.6 * math.cos(a), 2.4 * math.sin(a), 0]))
    rays = VGroup(*[link(center.get_center(), o.get_center(), P.cycle(i + 1), 1.5 + 2.5 * (i % 3 == 0), 0.85)
                    for i, o in enumerate(outer)])
    return [center, outer, rays]


# 4 ----------------------------------------------------------------------------- neural layers
@design("neural_layers", ["mlp", "bottleneck", "residual"],
        ["neural network", "layer", "layers", "hidden", "mlp", "encoder", "decoder", "bottleneck",
         "autoencoder", "residual", "skip", "deep", "neuron", "forward pass", "latent"],
        ["NETWORK", "input", "hidden", "output", "skip"], describes="Signals pass layer by layer")
def neural_layers(L, P, v):
    sizes = {0: [4, 5, 5, 3], 1: [6, 4, 2, 4, 6], 2: [4, 4, 4, 4]}[v]
    xs = np.linspace(-2.9, 2.9, len(sizes))
    layers = []
    for li, (x, n) in enumerate(zip(xs, sizes)):
        col = P.accent if li in (0,) else (MINT if li == len(sizes) - 1 else (AMBER if v == 1 and n == 2 else VIOLET))
        layers.append(VGroup(*[Circle(radius=0.22, stroke_color=col, stroke_width=2.2, fill_color=PANEL, fill_opacity=1)
                               .move_to([x, (k - (n - 1) / 2) * 0.72, 0]) for k in range(n)]).set_z_index(2))
    edges = []
    for a, b in zip(layers, layers[1:]):
        edges.append(VGroup(*[link(p.get_center(), q.get_center(), SLATE, 1.0, 0.35) for p in a for q in b]))
    labels = VGroup(T(L[1], 10, P.accent).next_to(layers[0], DOWN, buff=0.35),
                    T(L[3], 10, MINT).next_to(layers[-1], DOWN, buff=0.35))
    if v == 1:
        labels.add(T(L[2], 10, AMBER).next_to(layers[2], DOWN, buff=0.35))
    parts = [VGroup(layers[0], labels[0])]
    for e, lay in zip(edges, layers[1:]):
        parts.append(VGroup(e, lay))
    parts[-1].add(*labels[1:])
    if v == 2:
        skip = CurvedArrow(layers[0].get_top() + UP * 0.1, layers[2].get_top() + UP * 0.1, angle=-PI / 3, color=AMBER, stroke_width=3)
        parts.append(VGroup(skip, T(L[4], 10, AMBER).next_to(skip, UP, buff=0.1)))
    head = T(L[0], 14, P.accent).next_to(VGroup(*layers), UP, buff=1.2 if v == 2 else 0.7)
    parts[0].add(head)
    return parts[:5]


# 5 ----------------------------------------------------------------------------- search tree
@design("search_tree", ["pruned", "beam", "deep"],
        ["search", "tree", "branch", "branches", "prune", "pruning", "beam", "plan", "planning", "mcts",
         "explore", "options", "decision", "reasoning", "chain", "backtrack", "game"],
        ["START", "option", "option", "dead end", "best path"], describes="Explore, prune, commit")
def search_tree(L, P, v):
    def nd(pos, col, r=0.24):
        return Circle(radius=r, stroke_color=col, stroke_width=2.4, fill_color=PANEL, fill_opacity=1).move_to(pos).set_z_index(2)
    if v == 1:  # beam: lanes of candidates per step, best kept
        cols = []
        for s in range(4):
            col = VGroup(*[token(L[1] if k % 2 else L[2], P.accent if k == 0 else SLATE, w=1.2, h=0.5) for k in range(3)])
            col.arrange(DOWN, buff=0.35).move_to([-2.7 + s * 1.8, 0, 0])
            cols.append(col)
        best = VGroup(*[arrow(a[0].get_right(), b[0].get_left(), MINT, 3) for a, b in zip(cols, cols[1:])])
        tag = VGroup(chip("KEEP TOP-K", MINT), chip(L[3], CORAL)).arrange(RIGHT, buff=0.4).next_to(VGroup(*cols), DOWN, buff=0.5)
        head = node(L[0], w=2.6, h=0.7, color=P.accent).next_to(VGroup(*cols), UP, buff=0.6)
        return [VGroup(head, cols[0]), cols[1], VGroup(cols[2], cols[3]), VGroup(best, tag)]
    depth = 3 if v == 0 else 4
    root = nd([0, 2.6, 0], P.accent, 0.3)
    levels, edges = [VGroup(root)], []
    for d in range(1, depth + 1):
        n = 2 ** d if d < 4 else 8
        y = 2.6 - d * (5.2 / depth)
        lvl = VGroup(*[nd([(k - (n - 1) / 2) * (6.4 / n), y, 0], SLATE, 0.2 if d > 2 else 0.24) for k in range(n)])
        e = VGroup()
        for k, child in enumerate(lvl):
            parent = levels[-1][min(len(levels[-1]) - 1, k * len(levels[-1]) // n)]
            e.add(link(parent.get_center(), child.get_center(), SLATE, 1.6, 0.6))
        levels.append(lvl)
        edges.append(e)
    path_nodes = [root] + [lvl[min(len(lvl) - 1, (len(lvl) * 5) // 8)] for lvl in levels[1:]]
    path = VGroup(*[link(a.get_center(), b.get_center(), MINT, 4.5, 1.0) for a, b in zip(path_nodes, path_nodes[1:])])
    for pn in path_nodes[1:]:
        pn.set_stroke(MINT)
    pruned = VGroup(*[edges[-1][k].copy().set_stroke(CORAL, 2.0, 0.9) for k in range(0, len(edges[-1]), 3)])
    labels = VGroup(T(L[0], 11, P.accent).next_to(root, UP, buff=0.15),
                    chip(L[4], MINT).next_to(levels[-1], DOWN, buff=0.4).shift(RIGHT * 1.4),
                    chip(L[3], CORAL).next_to(levels[-1], DOWN, buff=0.4).shift(LEFT * 1.4))
    return [VGroup(root, labels[0]), VGroup(edges[0], levels[1]), VGroup(*edges[1:], *levels[2:]),
            VGroup(pruned, labels[2]), VGroup(path, labels[1])]


# 6 ----------------------------------------------------------------------------- graph network
@design("graph_net", ["web", "communities", "path"],
        ["graph", "node", "nodes", "edge", "edges", "knowledge graph", "community", "communities",
         "relation", "relations", "entity", "entities", "network", "link", "connected", "graphrag"],
        ["KNOWLEDGE GRAPH", "entity", "relation", "cluster", "answer"], describes="Things and how they connect")
def graph_net(L, P, v):
    rng = np.random.default_rng(11 + v)
    if v == 1:
        centers = [(-1.8, 1.4), (1.8, 1.2), (0, -1.6)]
        groups, intra = [], []
        for ci, (cx, cy) in enumerate(centers):
            col = P.cycle(ci)
            pts = [(cx + 0.9 * math.cos(a), cy + 0.8 * math.sin(a)) for a in np.linspace(0, TAU, 6, endpoint=False)]
            g = VGroup(*[Dot([x, y, 0], radius=0.13, color=col) for x, y in pts] + [Dot([cx, cy, 0], radius=0.18, color=col)])
            halo = Circle(radius=1.35, stroke_color=col, stroke_width=1.5, stroke_opacity=0.5, fill_color=col, fill_opacity=0.06).move_to([cx, cy, 0])
            intra.append(VGroup(*[link(g[-1].get_center(), d.get_center(), col, 1.4, 0.7) for d in g[:-1]]))
            groups.append(VGroup(halo, g, T(f"{L[ci + 1]}", 10, col).next_to(halo, UP if cy > 0 else DOWN, buff=0.1)))
        bridges = VGroup(link(groups[0][1][-1].get_center(), groups[1][1][-1].get_center(), WHITE, 2, 0.6),
                         link(groups[1][1][-1].get_center(), groups[2][1][-1].get_center(), WHITE, 2, 0.6))
        return [VGroup(groups[0], intra[0]), VGroup(groups[1], intra[1]), VGroup(groups[2], intra[2]), bridges]
    pts = [(-2.8, 2.4), (-0.9, 2.7), (1.2, 2.3), (2.9, 1.2), (-2.2, 0.6), (-0.2, 0.9), (1.6, 0.1),
           (-2.9, -1.3), (-0.9, -1.0), (0.9, -2.0), (2.8, -2.2)]
    dots = VGroup(*[Circle(radius=0.2, stroke_color=SLATE, stroke_width=2, fill_color=PANEL, fill_opacity=1).move_to([x, y, 0]) for x, y in pts]).set_z_index(2)
    edges = VGroup()
    for i, (x, y) in enumerate(pts):
        d = sorted(range(len(pts)), key=lambda j: (pts[j][0] - x) ** 2 + (pts[j][1] - y) ** 2)[1:3]
        for j in d:
            if j < i and i in sorted(range(len(pts)), key=lambda k: (pts[k][0] - pts[j][0]) ** 2 + (pts[k][1] - pts[j][1]) ** 2)[1:3]:
                continue
            edges.add(link(dots[i].get_center(), dots[j].get_center(), SLATE, 1.6, 0.55))
    dots[0].set_stroke(P.accent, 3)
    dots[-1].set_stroke(MINT, 3)
    lab = VGroup(T(L[1], 10, P.accent).next_to(dots[0], UP, buff=0.12), T(L[4], 10, MINT).next_to(dots[-1], DOWN, buff=0.12))
    if v == 2:
        order = [0, 5, 6, 9, 10]
        hops = VGroup(*[arrow(dots[a].get_center(), dots[b].get_center(), MINT, 3.5, 0.22) for a, b in zip(order, order[1:])])
        return [VGroup(dots, lab), edges, hops]
    hub = 5
    dots[hub].set_stroke(AMBER, 3.5).scale(1.4)
    hub_lab = chip(L[2], AMBER).next_to(dots[hub], RIGHT, buff=0.15)
    return [VGroup(dots[: len(dots) // 2], lab[0]), VGroup(dots[len(dots) // 2:], lab[1]), edges, hub_lab]


# 7 ----------------------------------------------------------------------------- embedding space
@design("embedding_space", ["clusters", "analogy", "nearest"],
        ["embedding", "embeddings", "vector", "vectors", "cluster", "clusters", "similar", "similarity",
         "nearest", "neighbor", "semantic", "space", "meaning", "distance", "word2vec", "contrastive", "clip"],
        ["EMBEDDING SPACE", "cats", "cars", "query", "closest"], describes="Similar meanings sit close")
def embedding_space(L, P, v):
    axes = VGroup(arrow([-3.2, -2.6, 0], [3.3, -2.6, 0], DARK, 2.5, 0), arrow([-3.2, -2.6, 0], [-3.2, 3.2, 0], DARK, 2.5, 0))
    rng = np.random.default_rng(21 + v)
    if v == 1:
        pts = {"a": (-2.0, -1.2), "b": (-0.6, 1.4), "c": (1.0, -1.0), "d": (2.4, 1.6)}
        dots = VGroup(*[Dot([x, y, 0], radius=0.14, color=col) for (x, y), col in zip(pts.values(), [P.accent, P.accent, MINT, MINT])])
        names = VGroup(*[T(L[i + 1] if i < 3 else "?", 10, WHITE).next_to(d, DOWN if i % 2 == 0 else UP, buff=0.15) for i, d in enumerate(dots)])
        v1 = arrow(dots[0].get_center(), dots[1].get_center(), P.accent, 3.5, 0.15)
        v2 = arrow(dots[2].get_center(), dots[3].get_center(), MINT, 3.5, 0.15)
        same = DashedLine(v1.get_center(), v2.get_center(), stroke_color=AMBER, stroke_width=2)
        return [axes, VGroup(dots[:2], names[:2], v1), VGroup(dots[2:], names[2:], v2), VGroup(same, chip("SAME DIRECTION", AMBER).next_to(same, UP, buff=0.4))]
    groups = []
    names = [L[1], L[2], L[3]] if v == 0 else [L[1], L[2], L[4]]
    for ci, (cx, cy) in enumerate([(-1.7, 1.5), (1.6, 1.8), (-0.6, -1.3)]):
        col = P.cycle(ci)
        d = VGroup(*[Dot([cx + rng.normal(0, 0.42), cy + rng.normal(0, 0.36), 0], radius=0.09, color=col) for _ in range(9)])
        groups.append(VGroup(d, T(names[ci], 10, col).next_to(d, UP if ci < 2 else LEFT, buff=0.15)))
    if v == 2:
        q = Dot([1.0, -1.0, 0], radius=0.16, color=WHITE)
        ring = Circle(radius=1.75, stroke_color=AMBER, stroke_width=2, fill_color=AMBER, fill_opacity=0.05).move_to(q)
        near = VGroup(*[link(q.get_center(), d.get_center(), AMBER, 1.8, 0.8)
                        for d in sorted(groups[2][0], key=lambda m: -m.get_center()[0])[:3]])
        return [VGroup(axes, *groups), VGroup(q, T(L[3], 10, WHITE).next_to(q, RIGHT, buff=0.12)), ring, near]
    return [axes, groups[0], groups[1], groups[2]]


# 8 ----------------------------------------------------------------------------- qualitative trend curves
@design("trend_curve", ["scaling", "tradeoff", "descent"],
        ["scaling", "scale", "curve", "trend", "loss", "training", "grows", "growth", "saturate", "plateau",
         "tradeoff", "trade-off", "more data", "compute", "improves", "law", "converge"],
        ["TREND", "scale", "quality", "this method", "baseline"], describes="The shape of the trend")
def trend_curve(L, P, v):
    ax = VGroup(arrow([-3.0, -2.5, 0], [3.2, -2.5, 0], DARK, 2.5, 0), arrow([-3.0, -2.5, 0], [-3.0, 3.0, 0], DARK, 2.5, 0))
    xl = T(L[1], 10, SLATE).next_to(ax[0], DOWN, buff=0.2)
    yl = T(L[2], 10, SLATE).rotate(PI / 2).next_to(ax[1], LEFT, buff=0.2)

    def curve(f, col, w=4):
        c = VMobject(stroke_color=col, stroke_width=w)
        c.set_points_smoothly([[x, f(x), 0] for x in np.linspace(-2.8, 3.0, 24)])
        return c
    if v == 0:
        a = curve(lambda x: -2.3 + 4.6 * (1 - math.exp(-(x + 2.8) / 1.6)), P.accent)
        b = curve(lambda x: -2.3 + 3.2 * (1 - math.exp(-(x + 2.8) / 2.6)), SLATE, 3)
        tags = VGroup(chip(L[3], P.accent).move_to([1.8, 2.7, 0]), chip(L[4], SLATE).move_to([2.0, 0.3, 0]))
        return [VGroup(ax, xl, yl), b, a, tags]
    if v == 1:
        a = curve(lambda x: 2.4 - 0.75 * (x + 2.8), P.accent)
        b = curve(lambda x: -2.2 + 0.8 * (x + 2.8), MINT)
        cross = Dot([-0.05, 0.05, 0], radius=0.14, color=AMBER)
        tags = VGroup(chip(L[3], P.accent).move_to([-1.9, 2.8, 0]), chip(L[4], MINT).move_to([2.2, 2.6, 0]),
                      chip("SWEET SPOT", AMBER).next_to(cross, DOWN, buff=0.3))
        return [VGroup(ax, xl, yl), a, b, VGroup(cross, tags)]
    a = curve(lambda x: -2.1 + 4.6 * math.exp(-(x + 2.8) / 1.1) + 0.12 * math.sin(4 * x), P.accent)
    floor = DashedLine([-2.9, -2.0, 0], [3.1, -2.0, 0], stroke_color=MINT, stroke_width=2)
    ball = Dot(a.point_from_proportion(0.75), radius=0.14, color=AMBER)
    return [VGroup(ax, xl, yl), a, VGroup(floor, chip(L[3], MINT).next_to(floor, UP, buff=0.15).shift(RIGHT * 1.8)), ball]


# 9 ----------------------------------------------------------------------------- before / after
@design("before_after", ["sideways", "stacked", "wipe"],
        ["before", "after", "compare", "versus", "old", "new", "previous", "traditional",
         "replaces", "difference"],
        ["BEFORE vs AFTER", "old way", "new way", "slow", "fast"], describes="The same task, two ways")
def before_after(L, P, v):
    def panel(title, col, busy):
        box = RoundedRectangle(corner_radius=0.18, width=3.1 if v == 0 else 6.4, height=4.6 if v == 0 else 2.4,
                               stroke_color=col, stroke_width=2.6, fill_color=PANEL, fill_opacity=0.92)
        t = T(title, 13, col).next_to(box.get_top(), DOWN, buff=0.25)
        n = 9 if busy else 3
        dots = VGroup(*[Dot(radius=0.1, color=col) for _ in range(n)]).arrange_in_grid(rows=3 if busy else 1, buff=0.35 if busy else 0.7)
        dots.move_to(box.get_center() + DOWN * 0.25)
        lines = VGroup(*[link(dots[i].get_center(), dots[j].get_center(), col, 1.2, 0.5)
                         for i in range(n) for j in range(i + 1, n) if busy and (i + j) % 3 == 0])
        if not busy:
            lines = VGroup(*[arrow(dots[i].get_center(), dots[i + 1].get_center(), col, 3, 0.18) for i in range(n - 1)])
        return VGroup(box, t, lines, dots)
    a, b = panel(L[1], CORAL, True), panel(L[2], MINT, False)
    if v == 0:
        a.shift(LEFT * 1.75)
        b.shift(RIGHT * 1.75)
    else:
        a.shift(UP * 1.4)
        b.shift(DOWN * 1.4)
    tags = VGroup(chip(L[3], CORAL).next_to(a, DOWN if v == 0 else LEFT, buff=0.2),
                  chip(L[4], MINT).next_to(b, DOWN if v == 0 else LEFT, buff=0.2))
    if v == 1:
        tags = VGroup(chip(L[3], CORAL).next_to(a[0], DOWN, buff=-0.45).shift(RIGHT * 2.2),
                      chip(L[4], MINT).next_to(b[0], DOWN, buff=-0.45).shift(RIGHT * 2.2))
    if v == 2:
        wipe = Line(a.get_corner(UP + RIGHT) + RIGHT * 0.3 + UP * 0.2, b.get_corner(DOWN + RIGHT) + RIGHT * 0.3 + DOWN * 0.2,
                    stroke_color=AMBER, stroke_width=4)
        return [a, VGroup(wipe, arrow(a.get_bottom(), b.get_top(), AMBER, 4)), b, tags]
    return [a, b, tags]


# 10 ---------------------------------------------------------------------------- feedback cycle
@design("feedback_cycle", ["triad", "quad", "agent_env"],
        ["loop", "feedback", "iterate", "iteration", "cycle", "reflect", "reflection", "reward", "agent",
         "environment", "self-improve", "retry", "critique", "refine", "rl", "reinforcement"],
        ["FEEDBACK LOOP", "act", "observe", "reflect", "improve"], describes="Try, check, improve, repeat")
def feedback_cycle(L, P, v):
    if v == 2:
        agent = icon_card("robot", L[1], P.accent, 1.3).move_to([0, 2.1, 0])
        env = icon_card("globe", L[2], MINT, 1.3).move_to([0, -1.9, 0])
        act = CurvedArrow(agent.get_right() + RIGHT * 0.2, env.get_right() + RIGHT * 0.2, angle=-PI / 2, color=P.accent, stroke_width=3.5)
        obs = CurvedArrow(env.get_left() + LEFT * 0.2, agent.get_left() + LEFT * 0.2, angle=-PI / 2, color=MINT, stroke_width=3.5)
        tags = VGroup(chip("ACTION", P.accent).next_to(act, RIGHT, buff=0.1), chip(L[3], MINT).next_to(obs, LEFT, buff=0.1))
        return [agent, VGroup(act, tags[0]), env, VGroup(obs, tags[1])]
    n = 3 if v == 0 else 4
    r = 2.2
    nodes = VGroup()
    for i in range(n):
        a = PI / 2 - TAU * i / n
        nodes.add(node(L[i + 1], w=2.1, h=0.8, color=P.cycle(i)).move_to([r * math.cos(a), r * math.sin(a), 0]))
    arcs = VGroup()
    for i in range(n):
        a0 = PI / 2 - TAU * i / n - 0.42
        a1 = PI / 2 - TAU * (i + 1) / n + 0.42
        arcs.add(CurvedArrow([r * math.cos(a0), r * math.sin(a0), 0], [r * math.cos(a1), r * math.sin(a1), 0],
                             angle=-TAU / n * 0.55, color=P.cycle(i), stroke_width=3.2))
    center = T(L[0], 12, WHITE)
    return [VGroup(nodes[0], center), VGroup(arcs[0], nodes[1]), VGroup(arcs[1], *nodes[2:]), VGroup(*arcs[2:])]


# 11 ---------------------------------------------------------------------------- funnel / filter
@design("funnel", ["cone", "sieve", "topk"],
        ["filter", "filters", "select", "selection", "top-k", "topk", "narrow", "rank", "ranking", "rerank",
         "retrieve", "prune", "shortlist", "candidates", "few"],
        ["FILTER", "many candidates", "scored", "kept", "dropped"], describes="Many in, the best few out")
def funnel(L, P, v):
    rng = np.random.default_rng(5)
    if v == 2:
        bars = VGroup()
        for i in range(8):
            h = 0.4 + 0.55 * (8 - i) / 8 + rng.uniform(-0.05, 0.05)
            col = MINT if i < 3 else SLATE
            bars.add(RoundedRectangle(corner_radius=0.05, width=0.55, height=h * 3, stroke_width=0, fill_color=col, fill_opacity=0.85))
        bars.arrange(RIGHT, buff=0.18, aligned_edge=DOWN).move_to([0, -0.4, 0])
        cut = DashedLine(bars[2].get_corner(UP + RIGHT) + RIGHT * 0.09 + UP * 0.4, bars[2].get_corner(DOWN + RIGHT) + RIGHT * 0.09 + DOWN * 0.2,
                         stroke_color=AMBER, stroke_width=3)
        tags = VGroup(chip(L[3], MINT).next_to(bars[:3], DOWN, buff=0.3), chip(L[4], SLATE).next_to(bars[3:], DOWN, buff=0.3))
        head = T(L[1], 11, SLATE).next_to(bars, UP, buff=0.9)
        return [VGroup(head, bars[3:]), bars[:3], VGroup(cut, tags)]
    if v == 1:
        layers = VGroup()
        for k, w in enumerate([6.0, 4.6, 3.2]):
            holes = VGroup(*[Circle(radius=0.13 - k * 0.025, stroke_color=P.cycle(k), stroke_width=1.6) for _ in range(int(w / 0.5))]).arrange(RIGHT, buff=0.17)
            bar = RoundedRectangle(corner_radius=0.1, width=w, height=0.55, stroke_color=P.cycle(k), stroke_width=2.2, fill_color=PANEL, fill_opacity=0.9)
            holes.move_to(bar)
            layers.add(VGroup(bar, holes).move_to([0, 1.8 - k * 1.7, 0]))
        drops = VGroup(*[Dot([x, 3.0, 0], radius=0.09, color=WHITE) for x in np.linspace(-2.6, 2.6, 9)])
        out = node(L[3], w=2.2, h=0.7, color=MINT).move_to([0, -3.0, 0])
        return [VGroup(drops, T(L[1], 10, SLATE).next_to(drops, UP, buff=0.15)), layers[0], layers[1], VGroup(layers[2], arrow(layers[2].get_bottom(), out.get_top(), MINT)), out]
    cone = Polygon([-3.0, 2.4, 0], [3.0, 2.4, 0], [0.7, -0.9, 0], [0.7, -2.0, 0], [-0.7, -2.0, 0], [-0.7, -0.9, 0],
                   stroke_color=P.accent, stroke_width=2.6, fill_color=P.accent, fill_opacity=0.07)
    many = VGroup(*[Dot([x, 2.9 + 0.25 * (i % 2), 0], radius=0.1, color=SLATE) for i, x in enumerate(np.linspace(-2.6, 2.6, 12))])
    few = VGroup(*[Dot([x, -2.5, 0], radius=0.13, color=MINT) for x in (-0.35, 0, 0.35)])
    side = VGroup(*[Dot([3.0 + 0.3 * (i % 2), 0.9 - 0.35 * i, 0], radius=0.08, color=CORAL) for i in range(5)])
    return [VGroup(many, T(L[1], 10, SLATE).next_to(many, UP, buff=0.12)), cone,
            VGroup(side, T(L[4], 9, CORAL).next_to(side, DOWN, buff=0.12)), VGroup(few, T(L[3], 11, MINT).next_to(few, DOWN, buff=0.2))]


# 12 ---------------------------------------------------------------------------- layer tower
@design("layer_tower", ["slabs", "pyramid", "ladder"],
        ["stack", "stacked", "hierarchy", "hierarchical", "level", "levels", "pyramid", "layer", "layers",
         "abstraction", "foundation", "built on", "tier"],
        ["HIERARCHY", "raw signal", "patterns", "concepts", "decision"], describes="Each level builds on the one below")
def layer_tower(L, P, v):
    parts = []
    if v == 0:
        for i in range(4):
            col = P.cycle(i)
            slab = Polygon([-2.4, 0, 0], [1.6, 0, 0], [2.4, 0.6, 0], [-1.6, 0.6, 0], stroke_color=col, stroke_width=2.4,
                           fill_color=col, fill_opacity=0.16).move_to([0, -2.2 + i * 1.45, 0])
            parts.append(VGroup(slab, T(L[i + 1], 11, col).move_to(slab)))
        return parts
    if v == 1:
        for i in range(4):
            col = P.cycle(i)
            w_bot, w_top = 6.4 - i * 1.5, 6.4 - (i + 1) * 1.5
            y0 = -2.4 + i * 1.3
            tz = Polygon([-w_bot / 2, y0, 0], [w_bot / 2, y0, 0], [max(w_top, 0.2) / 2, y0 + 1.15, 0], [-max(w_top, 0.2) / 2, y0 + 1.15, 0],
                         stroke_color=col, stroke_width=2.2, fill_color=col, fill_opacity=0.14)
            parts.append(VGroup(tz, T(L[i + 1], 10 if i < 3 else 9, col, maxw=max(1.2, w_top + 0.6)).move_to(tz).shift(DOWN * 0.05)))
        return parts
    rails = VGroup(Line([-1.6, -2.8, 0], [-1.6, 3.0, 0]), Line([1.6, -2.8, 0], [1.6, 3.0, 0])).set_stroke(DARK, 3)
    parts.append(rails)
    for i in range(4):
        y = -2.2 + i * 1.6
        rung = Line([-1.6, y, 0], [1.6, y, 0], stroke_color=P.cycle(i), stroke_width=4)
        parts.append(VGroup(rung, chip(L[i + 1], P.cycle(i)).next_to(rung, RIGHT if i % 2 else LEFT, buff=0.25)))
    return parts


# 13 ---------------------------------------------------------------------------- memory pages / cache
@design("memory_pages", ["paged", "ring", "shelves"],
        ["memory", "cache", "kv cache", "page", "pages", "paged", "buffer", "store", "stored", "reuse",
         "evict", "eviction", "slot", "slots", "allocate", "fragmentation", "hit", "miss"],
        ["MEMORY", "entry A", "entry B", "free", "recalled"], describes="Where the data lives and moves")
def memory_pages(L, P, v):
    if v == 1:
        slots = VGroup()
        for i in range(10):
            a = PI / 2 - TAU * i / 10
            col = P.accent if i < 4 else (MINT if i < 7 else DARK)
            slots.add(RoundedRectangle(corner_radius=0.08, width=0.9, height=0.62, stroke_color=col, stroke_width=2,
                                       fill_color=col, fill_opacity=0.25 if col != DARK else 0.05)
                      .move_to([2.3 * math.cos(a), 2.3 * math.sin(a), 0]).rotate(a - PI / 2))
        head = arrow([0, 0, 0], slots[6].get_center() * 0.78, AMBER, 3.5, 0)
        tags = VGroup(chip(L[1], P.accent), chip(L[2], MINT), chip(L[3], SLATE)).arrange(RIGHT, buff=0.2).next_to(slots, DOWN, buff=0.35)
        return [slots[:4], slots[4:7], VGroup(slots[7:], tags), head]
    if v == 2:
        shelves = VGroup()
        for r in range(3):
            row = VGroup(*[RoundedRectangle(corner_radius=0.06, width=0.8, height=0.95, stroke_color=P.cycle(r), stroke_width=1.8,
                                            fill_color=P.cycle(r), fill_opacity=0.2 if (r + c) % 4 else 0.6) for c in range(6)]).arrange(RIGHT, buff=0.12)
            plank = Line(row.get_corner(DOWN + LEFT) + LEFT * 0.2 + DOWN * 0.06, row.get_corner(DOWN + RIGHT) + RIGHT * 0.2 + DOWN * 0.06,
                         stroke_color=SLATE, stroke_width=3)
            shelves.add(VGroup(row, plank).move_to([0, 1.9 - r * 1.6, 0]))
        hand = node(L[4], w=2.2, h=0.6, color=AMBER).next_to(shelves, DOWN, buff=0.45)
        return [shelves[0], shelves[1], shelves[2], VGroup(hand, arrow(hand.get_top(), shelves[2][0][3].get_bottom(), AMBER, 3))]
    table = VGroup(*[node(f"{L[1] if i < 2 else L[2]}", w=2.0, h=0.55, color=P.accent if i < 2 else MINT, size=9) for i in range(4)]).arrange(DOWN, buff=0.18).shift(LEFT * 2.3)
    blocks = cells(4, 4, size=0.62, gap=0.1, color_fn=lambda r, c: ((P.accent, 0.5) if (r * 4 + c) in (1, 6, 9) else
                                                                    (MINT, 0.5) if (r * 4 + c) in (3, 12, 14) else (DARK, 0.12)))
    blocks.shift(RIGHT * 1.6)
    ptrs = VGroup(*[arrow(table[i].get_right(), blocks[k].get_left(), P.accent if i < 2 else MINT, 2.2, 0.08)
                    for i, k in enumerate([1, 6, 12, 14])])
    tag = chip(L[3], SLATE).next_to(blocks, DOWN, buff=0.3)
    return [table, blocks, ptrs, tag]


# 14 ---------------------------------------------------------------------------- gpu hierarchy
@design("gpu_hierarchy", ["cores", "tower", "transfer"],
        ["gpu", "kernel", "sram", "hbm", "compute", "bandwidth", "hardware", "tile", "tiling", "cuda",
         "accelerator", "chip", "throughput", "flops", "memory bound", "fused", "io"],
        ["GPU", "fast on-chip memory", "slow big memory", "compute units", "data moves"], describes="Compute is fast, moving data is slow")
def gpu_hierarchy(L, P, v):
    if v == 0:
        die = RoundedRectangle(corner_radius=0.2, width=6.2, height=5.0, stroke_color=P.accent, stroke_width=3, fill_color=PANEL, fill_opacity=0.9)
        sms = VGroup(*[VGroup(Square(side_length=0.8, stroke_color=MINT, stroke_width=1.8, fill_color=MINT, fill_opacity=0.12),
                               cells(2, 2, size=0.22, gap=0.06, color_fn=lambda r, c: (MINT, 0.6)))
                       for _ in range(12)]).arrange_in_grid(rows=3, buff=0.28).move_to(die).shift(UP * 0.3)
        for s in sms:
            s[1].move_to(s[0])
        bar = node(L[2], w=5.4, h=0.55, color=AMBER, size=10).next_to(sms, DOWN, buff=0.35)
        lab = T(L[3], 11, MINT).next_to(sms, UP, buff=0.2)
        return [die, VGroup(sms[:6], lab), sms[6:], bar]
    if v == 1:
        tiers = []
        for i, (lbl, w, col) in enumerate([(L[3], 2.0, MINT), (L[1], 3.4, P.accent), (L[2], 5.4, AMBER)]):
            tiers.append(node(lbl, w=w, h=1.0, color=col).move_to([0, 2.2 - i * 2.0, 0]))
        sp = VGroup(chip("FAST · SMALL", MINT).next_to(tiers[0], RIGHT, buff=0.3), chip("SLOW · LARGE", AMBER).next_to(tiers[2], DOWN, buff=0.25))
        links = VGroup(arrow(tiers[2].get_top(), tiers[1].get_bottom(), WHITE, 3), arrow(tiers[1].get_top(), tiers[0].get_bottom(), WHITE, 3))
        return [tiers[2], VGroup(links[0], tiers[1]), VGroup(links[1], tiers[0]), sp]
    big = VGroup(icon_db(AMBER, 1.6), T(L[2], 11, AMBER)).arrange(DOWN, buff=0.2).move_to([-2.2, 0, 0])
    small = VGroup(icon_chip(MINT, 1.6), T(L[1], 11, MINT)).arrange(DOWN, buff=0.2).move_to([2.2, 0, 0])
    lanes = VGroup(*[arrow([-1.2, 0.5 - 0.35 * k, 0], [1.2, 0.5 - 0.35 * k, 0], P.accent, 2.5, 0) for k in range(4)])
    tag = chip(L[4], P.accent).next_to(lanes, UP, buff=0.9)
    return [big, small, VGroup(lanes, tag)]


# 15 ---------------------------------------------------------------------------- parallel lanes / scheduling
@design("parallel_lanes", ["gantt", "bubbles", "serial_vs_parallel"],
        ["parallel", "parallelism", "schedule", "scheduling", "pipeline", "latency", "time", "overlap",
         "async", "concurrent", "batch", "batching", "throughput", "idle", "bubble", "workers"],
        ["SCHEDULE", "worker A", "worker B", "worker C", "idle time"], describes="Who works when")
def parallel_lanes(L, P, v):
    lanes = VGroup(*[Line([-2.6, 1.8 - i * 1.3, 0], [3.2, 1.8 - i * 1.3, 0], stroke_color=DARK, stroke_width=2) for i in range(4 if v != 2 else 2)])
    names = VGroup(*[T(L[i + 1] if i < 3 else "WORKER D", 9, SLATE).next_to(lanes[i], LEFT, buff=0.15) for i in range(len(lanes))])
    blocks = VGroup()
    if v == 0:
        for i in range(4):
            for k in range(3):
                start = -2.4 + i * 0.5 + k * 1.75
                blocks.add(RoundedRectangle(corner_radius=0.06, width=1.5, height=0.6, stroke_width=0, fill_color=P.cycle(k), fill_opacity=0.75)
                           .move_to([start + 0.75, lanes[i].get_y(), 0]))
        return [VGroup(lanes, names), blocks[:6], blocks[6:]]
    if v == 1:
        for i in range(4):
            for k in range(4):
                x = -2.4 + (i + k) * 1.0
                blocks.add(Square(side_length=0.6, stroke_width=0, fill_color=P.cycle(k), fill_opacity=0.8).move_to([x + 0.3, lanes[i].get_y(), 0]))
        idle = VGroup(*[RoundedRectangle(corner_radius=0.06, width=i - 0.12, height=0.6, stroke_color=CORAL, stroke_width=1.5,
                                         fill_color=CORAL, fill_opacity=0.12).move_to([-2.4 + (i - 0.12) / 2, lanes[i].get_y(), 0]) for i in range(1, 4)])
        return [VGroup(lanes, names), blocks, VGroup(idle, chip(L[4], CORAL).next_to(lanes, DOWN, buff=0.35))]
    top = VGroup(*[RoundedRectangle(corner_radius=0.06, width=1.3, height=0.6, stroke_width=0, fill_color=CORAL, fill_opacity=0.7)
                   .move_to([-1.95 + k * 1.4, lanes[0].get_y(), 0]) for k in range(4)])
    bot = VGroup(*[RoundedRectangle(corner_radius=0.06, width=1.3, height=0.25, stroke_width=0, fill_color=MINT, fill_opacity=0.85)
                   .move_to([-1.95, lanes[1].get_y() + 0.32 - 0.3 * k, 0]) for k in range(3)])
    names = VGroup(T("ONE BY ONE", 9, CORAL).next_to(lanes[0], LEFT, buff=0.15), T("AT ONCE", 9, MINT).next_to(lanes[1], LEFT, buff=0.15))
    clock = arrow([-2.6, -1.6, 0], [3.2, -1.6, 0], SLATE, 2, 0)
    return [VGroup(lanes, names), top, bot, VGroup(clock, T("TIME", 9, SLATE).next_to(clock, DOWN, buff=0.1))]
