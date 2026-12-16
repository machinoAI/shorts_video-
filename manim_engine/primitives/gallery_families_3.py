"""Diagram gallery, families 29-42 (see diagram_gallery.py)."""

import math

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, ORIGIN, PI, TAU, Annulus, AnnularSector, Arc, ArcBetweenPoints, Circle,
                   CurvedArrow, DashedLine, Dot, Ellipse, Line, Polygon, Rectangle, RoundedRectangle, Square,
                   Triangle, VGroup, VMobject)

from manim_engine.primitives.diagram_gallery import (
    AMBER, CORAL, CYAN, DARK, MINT, PANEL, ROSE, SLATE, VIOLET, WHITE,
    ICONS, T, arrow, cells, chip, design, icon_bolt, icon_card, icon_clock, icon_db, icon_doc, icon_gear, icon_lock,
    icon_robot, icon_shield, icon_user, link, node, token,
)


# 29 ---------------------------------------------------------------------------- preference / ranking
@design("preference", ["ab_judge", "podium", "reward"],
        ["preference", "preferences", "rlhf", "dpo", "human feedback", "rank", "ranking", "reward model",
         "judge", "rater", "compare", "pairwise", "better answer", "alignment", "aligned", "vote"],
        ["PREFERENCE", "answer A", "answer B", "preferred", "reward"], describes="Learning which answer people prefer")
def preference(L, P, v):
    if v == 0:
        a = node(L[1], w=2.6, h=1.6, color=MINT).move_to([-1.6, 1.6, 0])
        b = node(L[2], w=2.6, h=1.6, color=SLATE).move_to([1.6, 1.6, 0])
        judge = icon_card("user", "JUDGE", AMBER, 1.0).move_to([0, -1.2, 0])
        win = chip(L[3], MINT).next_to(a, UP, buff=0.2)
        return [VGroup(a, b), judge, VGroup(arrow(judge.get_top() + LEFT * 0.2, a.get_bottom(), MINT, 3), win)]
    if v == 1:
        heights = [1.5, 2.3, 1.0]
        cols = [AMBER, MINT, SLATE]
        blocks = VGroup(*[RoundedRectangle(corner_radius=0.08, width=1.8, height=h, stroke_color=c, stroke_width=2.4, fill_color=c, fill_opacity=0.18)
                          for h, c in zip(heights, cols)]).arrange(RIGHT, buff=0.12, aligned_edge=DOWN).move_to([0, -0.8, 0])
        icons = VGroup(*[icon_doc(c, 0.7).next_to(bl, UP, buff=0.15) for bl, c in zip(blocks, cols)])
        tags = VGroup(T(L[2], 9, AMBER).move_to(blocks[0]), T(L[3], 9, MINT).move_to(blocks[1]), T(L[1], 9, SLATE).move_to(blocks[2]))
        return [VGroup(blocks[2], icons[2], tags[2]), VGroup(blocks[0], icons[0], tags[0]), VGroup(blocks[1], icons[1], tags[1])]
    pol = icon_card("robot", "MODEL", P.accent, 1.1).move_to([-2.2, 1.6, 0])
    rm = icon_card("brain", L[4], AMBER, 1.1).move_to([2.2, 1.6, 0])
    ans = node(L[1], w=2.2, h=0.7, color=WHITE).move_to([0, -0.8, 0])
    sig = CurvedArrow(rm.get_bottom() + DOWN * 0.2, pol.get_bottom() + DOWN * 0.2, angle=-PI / 2.5, color=MINT, stroke_width=3)
    return [pol, VGroup(arrow(pol.get_right(), rm.get_left(), P.accent, 2.6), rm, ans), VGroup(sig, chip("BETTER NEXT TIME", MINT).next_to(ans, DOWN, buff=0.6))]


# 30 ---------------------------------------------------------------------------- steps
@design("steps", ["zigzag", "stairs", "track"],
        ["step", "steps", "stage", "stages", "process", "procedure", "recipe",
         "phase", "workflow", "sequence", "progress", "milestone", "how it works", "method"],
        ["THE METHOD", "start", "build", "check", "finish"], describes="One step at a time")
def steps(L, P, v):
    if v == 0:
        pts = [(-2.2, 2.5), (1.6, 1.3), (-1.6, -0.1), (2.0, -1.5)]
        nodes = [node(L[i + 1], w=2.6, h=0.8, color=P.cycle(i)).move_to([x, y, 0]) for i, (x, y) in enumerate(pts)]
        dots = [Dot(n.get_left() + LEFT * 0.3, radius=0.12, color=P.cycle(i)) for i, n in enumerate(nodes)]
        links_ = [arrow(a.get_bottom(), b.get_top(), SLATE, 2.6) for a, b in zip(nodes, nodes[1:])]
        return [VGroup(nodes[0], dots[0]), VGroup(links_[0], nodes[1], dots[1]), VGroup(links_[1], nodes[2], dots[2]), VGroup(links_[2], nodes[3], dots[3])]
    if v == 1:
        parts = []
        for i in range(4):
            col = P.cycle(i)
            stair = Rectangle(width=1.6, height=0.9 * (i + 1), stroke_color=col, stroke_width=2.4, fill_color=col, fill_opacity=0.14)
            stair.move_to([-2.4 + i * 1.6, -2.3 + 0.45 * (i + 1), 0])
            parts.append(VGroup(stair, T(L[i + 1], 9, col, maxw=1.45).next_to(stair, UP, buff=0.15)))
        flag = VGroup(Line(parts[3][0].get_top() + RIGHT * 0.5, parts[3][0].get_top() + RIGHT * 0.5 + UP * 1.4, stroke_color=WHITE, stroke_width=3),
                      Polygon([0, 0, 0], [0.55, -0.2, 0], [0, -0.4, 0], stroke_width=0, fill_color=MINT, fill_opacity=0.9))
        flag[1].move_to(flag[0].get_top() + RIGHT * 0.28 + DOWN * 0.2)
        parts[3].add(flag)
        return parts
    track = Line([-3.0, 0.4, 0], [3.0, 0.4, 0], stroke_color=DARK, stroke_width=6)
    done = Line([-3.0, 0.4, 0], [0.9, 0.4, 0], stroke_color=P.accent, stroke_width=6)
    stops = VGroup()
    for i in range(4):
        x = -2.6 + i * 1.75
        ok = i < 3
        c = Circle(radius=0.3, stroke_color=P.accent if ok else SLATE, stroke_width=3, fill_color=P.accent if ok else PANEL, fill_opacity=0.9 if ok else 1).move_to([x, 0.4, 0])
        lab = T(L[i + 1], 10, WHITE if ok else SLATE).next_to(c, UP if i % 2 == 0 else DOWN, buff=0.35)
        stops.add(VGroup(c, lab))
    return [VGroup(track, stops[0]), VGroup(done, stops[1]), stops[2], stops[3]]


# 31 ---------------------------------------------------------------------------- gate / router
@design("gate_router", ["experts", "switch", "gatekeeper"],
        ["router", "routing", "gate", "gating", "mixture of experts", "moe", "expert", "experts", "dispatch",
         "select", "switch", "sparse", "conditional", "choose", "assign"],
        ["ROUTER", "input", "expert", "chosen", "skipped"], describes="Send each input to the right specialist")
def gate_router(L, P, v):
    if v == 0:
        inp = token(L[1], P.accent, w=1.6, h=0.6, size=10).move_to([0, 2.8, 0])
        router = node(L[0], w=2.4, h=0.8, color=AMBER).move_to([0, 1.4, 0])
        experts = VGroup(*[node(f"{L[2]}", w=1.25, h=1.0, color=MINT if i in (1, 3) else DARK, size=9) for i in range(5)]).arrange(RIGHT, buff=0.15).move_to([0, -1.0, 0])
        live = VGroup(*[arrow(router.get_bottom(), experts[i].get_top(), MINT, 3, 0.08) for i in (1, 3)])
        dead = VGroup(*[DashedLine(router.get_bottom(), experts[i].get_top(), stroke_color=DARK, stroke_width=1.6) for i in (0, 2, 4)])
        return [VGroup(inp, arrow(inp.get_bottom(), router.get_top(), P.accent, 2.6), router), VGroup(dead, experts), live]
    if v == 1:
        src = node(L[1], w=2.0, h=0.8, color=P.accent).move_to([-2.2, 0.6, 0])
        pivot = Dot([-0.4, 0.6, 0], radius=0.14, color=WHITE)
        lever = Line([-0.4, 0.6, 0], [0.9, 1.6, 0], stroke_color=AMBER, stroke_width=6)
        outs = VGroup(node(L[3], w=1.8, h=0.7, color=MINT).move_to([2.2, 1.9, 0]), node(L[4], w=1.8, h=0.7, color=DARK).move_to([2.2, -0.7, 0]))
        rails = VGroup(link([0.9, 1.6, 0], outs[0].get_left(), MINT, 3, 1), link([-0.4, 0.6, 0], outs[1].get_left(), DARK, 2, 0.6))
        return [src, VGroup(link(src.get_right(), pivot.get_center(), P.accent, 3, 1), pivot), VGroup(lever, rails[1], outs[1]), VGroup(rails[0], outs[0])]
    wall = VGroup(Rectangle(width=0.5, height=5.6, stroke_width=0, fill_color=DARK, fill_opacity=0.8).move_to([0, 0.4, 0]))
    gap = Rectangle(width=0.55, height=1.2, stroke_width=0, fill_color="#05070B", fill_opacity=1).move_to([0, 0.4, 0])
    keeper = VGroup(icon_lock(AMBER, 1.0)).next_to(gap, UP, buff=0.35)
    good = VGroup(*[Dot([-2.6 + 0.5 * i, 0.4, 0], radius=0.12, color=MINT) for i in range(3)])
    bad = VGroup(*[Dot([-2.4 + 0.5 * i, -1.5 + 0.1 * i, 0], radius=0.12, color=CORAL) for i in range(3)])
    through = arrow([0.4, 0.4, 0], [2.6, 0.4, 0], MINT, 3, 0)
    bounce = CurvedArrow([-0.4, -1.4, 0], [-1.2, -2.4, 0], angle=-PI / 2, color=CORAL, stroke_width=2.6)
    return [VGroup(wall, gap, keeper), VGroup(good, bad), through, bounce]


# 32 ---------------------------------------------------------------------------- split & merge
@design("split_merge", ["fork_join", "vote", "map_reduce"],
        ["ensemble", "vote", "voting", "majority", "parallel", "split", "merge", "aggregate", "combine",
         "map", "reduce", "self-consistency", "samples", "branches", "fork", "join", "average"],
        ["SPLIT & MERGE", "task", "worker", "combined", "majority"], describes="Many attempts, one answer")
def split_merge(L, P, v):
    if v == 1:
        voters = VGroup(*[icon_robot(MINT if i != 3 else CORAL, 0.75) for i in range(5)]).arrange(RIGHT, buff=0.35).move_to([0, 2.0, 0])
        ballots = VGroup(*[chip("A" if i != 3 else "B", MINT if i != 3 else CORAL) for i in range(5)])
        for b, vt in zip(ballots, voters):
            b.next_to(vt, DOWN, buff=0.2)
        box = node(L[4], w=2.8, h=0.9, color=MINT).move_to([0, -1.6, 0])
        flows = VGroup(*[link(b.get_bottom(), box.get_top(), MINT if i != 3 else CORAL, 1.8, 0.7) for i, b in enumerate(ballots)])
        return [voters, ballots, VGroup(flows, box)]
    src = node(L[1], w=2.4, h=0.8, color=P.accent).move_to([0, 2.8, 0])
    n = 4 if v == 0 else 3
    workers = VGroup(*[node(L[2], w=1.5, h=0.75, color=P.cycle(i + 1), size=9) for i in range(n)]).arrange(RIGHT, buff=0.22).move_to([0, 0.7, 0])
    sink = node(L[3], w=2.6, h=0.8, color=MINT).move_to([0, -1.6, 0])
    outs = VGroup(*[link(src.get_bottom(), w.get_top(), SLATE, 2, 0.8) for w in workers])
    ins = VGroup(*[link(w.get_bottom(), sink.get_top(), MINT, 2, 0.8) for w in workers])
    if v == 2:
        shards = VGroup(*[cells(2, 2, size=0.18, gap=0.04, color_fn=lambda r, c, i=i: (P.cycle(i + 1), 0.7)).next_to(w, DOWN, buff=0.15) for i, w in enumerate(workers)])
        ins = VGroup(*[link(s.get_bottom(), sink.get_top(), MINT, 2, 0.8) for s in shards])
        return [src, VGroup(outs, workers), shards, VGroup(ins, sink)]
    return [src, VGroup(outs, workers), VGroup(ins, sink)]


# 33 ---------------------------------------------------------------------------- queue / batching
@design("queue_batch", ["queue", "batching", "machine"],
        ["queue", "batch", "batching", "requests", "serving", "server", "inference", "throughput", "wait",
         "waiting", "users", "traffic", "load", "scheduler", "continuous batching", "deploy"],
        ["SERVING", "requests", "batch", "model", "responses"], describes="Requests wait, then run together")
def queue_batch(L, P, v):
    if v == 0:
        people = VGroup(*[icon_user(P.cycle(i), 0.65) for i in range(6)]).arrange(RIGHT, buff=0.22).move_to([-0.6, 1.4, 0])
        rail = Line(people.get_corner(DOWN + LEFT) + DOWN * 0.15, people.get_corner(DOWN + RIGHT) + DOWN * 0.15, stroke_color=DARK, stroke_width=3)
        desk = node(L[3], w=1.6, h=1.0, color=MINT).next_to(people, RIGHT, buff=0.5)
        out = VGroup(*[icon_doc(MINT, 0.5) for _ in range(3)]).arrange(DOWN, buff=0.12).next_to(desk, DOWN, buff=0.6)
        return [VGroup(rail, people[3:]), people[:3], desk, VGroup(arrow(desk.get_bottom(), out.get_top(), MINT, 2.4), out)]
    if v == 1:
        loose = VGroup(*[token("", P.cycle(i), w=0.5, h=0.5) for i in range(8)])
        for i, t in enumerate(loose):
            t.move_to([-2.6 + (i % 4) * 0.7 + 0.2 * (i // 4), 1.9 - (i // 4) * 0.8, 0])
        tray = RoundedRectangle(corner_radius=0.12, width=3.2, height=1.2, stroke_color=AMBER, stroke_width=2.6, fill_color=AMBER, fill_opacity=0.06).move_to([0, -0.6, 0])
        packed = VGroup(*[token("", P.cycle(i), w=0.5, h=0.5) for i in range(8)]).arrange_in_grid(rows=2, buff=0.12).move_to(tray)
        gpu = node(L[3], w=2.2, h=0.8, color=MINT).move_to([0, -2.5, 0])
        return [loose, VGroup(arrow([0, 1.0, 0], tray.get_top(), AMBER, 2.6), tray, T(L[2], 10, AMBER).next_to(tray, RIGHT, buff=0.2)),
                packed, VGroup(arrow(tray.get_bottom(), gpu.get_top(), MINT, 2.6), gpu)]
    belt = VGroup(Line([-3.2, -0.2, 0], [3.2, -0.2, 0], stroke_color=SLATE, stroke_width=3),
                  *[Circle(radius=0.16, stroke_color=SLATE, stroke_width=2).move_to([x, -0.4, 0]) for x in np.linspace(-3.0, 3.0, 7)])
    machine = VGroup(RoundedRectangle(corner_radius=0.15, width=2.0, height=2.2, stroke_color=P.accent, stroke_width=3, fill_color=PANEL, fill_opacity=1),
                     icon_gear(P.accent, 0.9)).move_to([0, 1.0, 0])
    machine[1].move_to(machine[0])
    raw = VGroup(*[Square(side_length=0.45, stroke_color=SLATE, stroke_width=2, fill_color=SLATE, fill_opacity=0.25).move_to([x, 0.05, 0]) for x in (-2.8, -2.1)])
    done = VGroup(*[Circle(radius=0.24, stroke_color=MINT, stroke_width=2.4, fill_color=MINT, fill_opacity=0.4).move_to([x, 0.05, 0]) for x in (2.1, 2.8)])
    return [VGroup(belt, raw, T(L[1], 10, SLATE).next_to(raw, UP, buff=0.2)), machine, VGroup(done, T(L[4], 10, MINT).next_to(done, UP, buff=0.2))]


# 34 ---------------------------------------------------------------------------- waves / signals
@design("wave_signal", ["waveform", "spectrum", "audio_tokens"],
        ["audio", "speech", "voice", "sound", "music", "signal", "wave", "waveform", "frequency", "spectrum",
         "spectrogram", "tts", "asr", "listen", "speak", "transcribe", "time series"],
        ["AUDIO", "sound wave", "frequencies", "tokens", "speech"], describes="Sound turned into something a model reads")
def wave_signal(L, P, v):
    def wave(x0, x1, y, amp, col, freq=3.0, decay=False, w=3.0):
        c = VMobject(stroke_color=col, stroke_width=w)
        xs = np.linspace(x0, x1, 120)
        c.set_points_smoothly([[x, y + amp * math.sin(freq * x * 2) * (math.exp(-((x - (x0 + x1) / 2) ** 2) / 2) if decay else 1), 0] for x in xs])
        return c
    if v == 0:
        a = wave(-3.2, 3.2, 1.8, 0.7, P.accent, 2.2, True)
        b = wave(-3.2, 3.2, 0.0, 0.5, MINT, 4.0, True)
        c = wave(-3.2, 3.2, -1.8, 0.35, AMBER, 6.5, True)
        return [VGroup(a, T(L[1], 10, P.accent).next_to(a, UP, buff=0.1)), b, c]
    if v == 1:
        grid = cells(8, 12, size=0.42, gap=0.04, color_fn=lambda r, c: (P.accent if r > 3 else MINT,
                                                                         0.08 + 0.8 * max(0, math.sin((c + 1) * 0.6 + r * 0.9)) * (1 - r / 10)))
        ylab = T(L[2], 9, SLATE).rotate(PI / 2).next_to(grid, LEFT, buff=0.15)
        xlab = T("TIME", 9, SLATE).next_to(grid, DOWN, buff=0.15)
        return [VGroup(ylab, xlab), grid[:48], grid[48:]]
    w = wave(-3.2, 3.2, 1.9, 0.6, P.accent, 3.0)
    ticks = VGroup(*[DashedLine([x, 1.0, 0], [x, 2.8, 0], stroke_color=DARK, stroke_width=1.2) for x in np.linspace(-2.6, 2.6, 6)])
    toks = VGroup(*[token("", P.cycle(i), w=0.8, h=0.6) for i in range(6)]).arrange(RIGHT, buff=0.12).move_to([0, -0.6, 0])
    out = node(L[4], w=2.4, h=0.8, color=MINT).move_to([0, -2.4, 0])
    return [VGroup(w, T(L[1], 10, P.accent).next_to(w, UP, buff=0.15)), ticks, VGroup(toks, T(L[3], 10, WHITE).next_to(toks, RIGHT, buff=0.15)),
            VGroup(arrow(toks.get_bottom(), out.get_top(), MINT, 2.4), out)]


# 35 ---------------------------------------------------------------------------- multi-agent
@design("multi_agent", ["team", "manager", "debate"],
        ["agents", "multi-agent", "multiagent", "team", "collaborate", "collaboration", "roles", "planner",
         "worker", "manager", "orchestrator", "debate", "society", "swarm", "delegate", "coordinate"],
        ["AGENT TEAM", "agent A", "agent B", "agent C", "agent D"], describes="Several agents splitting the work")
def multi_agent(L, P, v):
    if v == 1:
        boss = icon_card("robot", L[1], AMBER, 1.3).move_to([0, 2.3, 0])
        team = VGroup(*[icon_card("robot", L[i + 2], P.cycle(i), 0.9) for i in range(3)]).arrange(RIGHT, buff=0.7).move_to([0, -0.9, 0])
        down = VGroup(*[arrow(boss.get_bottom(), m.get_top(), AMBER, 2.4) for m in team])
        return [boss, VGroup(down, team[0]), team[1], team[2]]
    if v == 2:
        a = icon_card("robot", L[1], P.accent, 1.3).move_to([-2.0, 1.6, 0])
        b = icon_card("robot", L[2], ROSE, 1.3).move_to([2.0, 1.6, 0])
        ab = CurvedArrow(a.get_right() + UP * 0.3, b.get_left() + UP * 0.3, angle=-PI / 4, color=P.accent, stroke_width=3)
        ba = CurvedArrow(b.get_left() + DOWN * 0.1, a.get_right() + DOWN * 0.1, angle=-PI / 4, color=ROSE, stroke_width=3)
        verdict = node("CONSENSUS", w=2.6, h=0.8, color=MINT).move_to([0, -1.4, 0])
        return [VGroup(a, b), ab, ba, VGroup(link(a.get_bottom(), verdict.get_top(), MINT, 2, 0.7), link(b.get_bottom(), verdict.get_top(), MINT, 2, 0.7), verdict)]
    agents = VGroup()
    for i in range(4):
        ang = PI / 2 + TAU * i / 4
        agents.add(icon_card("robot", L[i + 1], P.cycle(i), 1.0).move_to([2.2 * math.cos(ang), 0.5 + 2.2 * math.sin(ang), 0]))
    table = Circle(radius=0.75, stroke_color=SLATE, stroke_width=2, fill_color=SLATE, fill_opacity=0.08).move_to([0, 0.5, 0])
    talk = VGroup(*[link(agents[i][0].get_center(), agents[(i + 1) % 4][0].get_center(), P.cycle(i), 1.8, 0.6) for i in range(4)])
    return [VGroup(table, agents[0]), agents[1:3], agents[3], talk]


# 36 ---------------------------------------------------------------------------- tool use
@design("tool_use", ["toolbelt", "call_chain", "sandbox"],
        ["tool", "tools", "tool use", "function calling", "api", "apis", "calculator", "browser", "code interpreter",
         "execute", "action", "agent", "plugin", "search engine", "terminal", "sandbox", "mcp"],
        ["TOOL USE", "model", "search", "code", "result"], describes="The model calls tools when words aren't enough")
def tool_use(L, P, v):
    if v == 0:
        core = icon_card("brain", L[1], VIOLET, 1.4).move_to([0, 0.6, 0]).set_z_index(3)
        kinds = [("magnifier", L[2]), ("chip", L[3]), ("db", "DATA"), ("globe", "WEB"), ("clock", "TIME"), ("doc", "FILES")]
        tools = VGroup()
        for i, (k, lab) in enumerate(kinds):
            a = PI / 2 - TAU * i / 6
            tools.add(icon_card(k, lab, P.cycle(i), 0.75).move_to([2.6 * math.cos(a), 0.6 + 2.5 * math.sin(a), 0]))
        spokes = VGroup(*[link(core[0].get_center(), t[0].get_center(), SLATE, 1.6, 0.5) for t in tools])
        hot = link(core[0].get_center(), tools[1][0].get_center(), AMBER, 4, 1)
        return [core, VGroup(spokes, tools[:3]), tools[3:], hot]
    if v == 1:
        steps_ = [node("ASK", w=1.6, h=0.7, color=P.accent), node(L[2], w=1.9, h=0.7, color=AMBER), node(L[3], w=1.9, h=0.7, color=VIOLET), node(L[4], w=1.9, h=0.7, color=MINT)]
        for i, s in enumerate(steps_):
            s.move_to([-1.2 if i % 2 == 0 else 1.2, 2.4 - i * 1.5, 0])
        arrows_ = [arrow(a.get_bottom(), b.get_top(), SLATE, 2.6) for a, b in zip(steps_, steps_[1:])]
        return [steps_[0], VGroup(arrows_[0], steps_[1]), VGroup(arrows_[1], steps_[2]), VGroup(arrows_[2], steps_[3])]
    box = RoundedRectangle(corner_radius=0.2, width=4.0, height=3.0, stroke_color=AMBER, stroke_width=2.6, fill_color=PANEL, fill_opacity=0.95).move_to([0.9, 0.0, 0])
    term = VGroup(*[Line([-0.7, 1.0 - k * 0.42, 0], [1.4 - 0.9 * (k % 2), 1.0 - k * 0.42, 0], stroke_color=MINT, stroke_width=3, stroke_opacity=0.8) for k in range(5)]).shift(RIGHT * 0.6)
    title = chip("SANDBOX", AMBER).next_to(box, UP, buff=0.15)
    model = icon_card("robot", L[1], P.accent, 1.0).move_to([-2.4, 2.4, 0])
    res = chip(L[4], MINT).move_to([-2.4, -2.3, 0])
    return [model, VGroup(box, title, arrow(model.get_bottom(), box.get_left() + UP * 0.6, P.accent, 2.6)), term,
            VGroup(arrow(box.get_left() + DOWN * 0.8, res.get_top(), MINT, 2.6), res)]


# 37 ---------------------------------------------------------------------------- safety guard
@design("safety_guard", ["shield", "redteam", "layers"],
        ["safety", "safe", "attack", "attacks", "jailbreak", "red team", "red-teaming", "defense", "guard",
         "guardrail", "harmful", "security", "robust", "robustness", "adversarial", "privacy", "protect", "risk"],
        ["SAFETY", "attack", "model", "blocked", "allowed"], describes="Keeping bad inputs out")
def safety_guard(L, P, v):
    if v == 0:
        sh = VGroup(icon_shield(MINT, 2.8)).move_to([0.3, 0.6, 0])
        core = VGroup(icon_robot(P.accent, 1.0)).move_to([2.7, 0.6, 0])
        attacks = VGroup(*[arrow([-3.2, 0.6 + y, 0], [-0.6, 0.6 + y * 0.3, 0], CORAL, 3, 0) for y in (1.6, 0.0, -1.6)])
        sparks = VGroup(*[icon_bolt(AMBER, 0.45).move_to([-0.55, 0.6 + y * 0.3, 0]) for y in (1.6, 0.0, -1.6)])
        return [core, sh, VGroup(attacks, T(L[1], 10, CORAL).next_to(attacks, UP, buff=0.15)), VGroup(sparks, chip(L[3], MINT).next_to(sh, DOWN, buff=0.3))]
    if v == 1:
        target = VGroup(*[Circle(radius=r, stroke_color=c, stroke_width=3) for r, c in ((2.2, CORAL), (1.5, AMBER), (0.8, MINT))]).move_to([0.6, 0.6, 0])
        bull = Dot(target.get_center(), radius=0.14, color=WHITE)
        probes = VGroup(*[arrow([-3.2, 2.8 - k * 1.4, 0], target.get_center() + np.array([math.cos(a) * 1.8, math.sin(a) * 1.8, 0]), CORAL, 2.4, 0)
                          for k, a in enumerate((2.4, 3.1, 3.8))])
        tag = chip("FIND WEAK SPOTS", CORAL).next_to(target, DOWN, buff=0.35)
        return [VGroup(target, bull), probes[:2], VGroup(probes[2], tag)]
    layers = VGroup()
    for i, (lab, col) in enumerate([("INPUT CHECK", AMBER), (L[2], P.accent), ("OUTPUT CHECK", MINT)]):
        layers.add(node(lab, w=1.55, h=4.2, color=col, size=9).move_to([-2.4 + i * 2.4, 0.4, 0]))
    flow = VGroup(*[arrow(a.get_right(), b.get_left(), SLATE, 2.6) for a, b in zip(layers, layers[1:])])
    drop = VGroup(arrow(layers[0].get_bottom(), layers[0].get_bottom() + DOWN * 0.8, CORAL, 2.6), )
    return [layers[0], VGroup(flow[0], layers[1]), VGroup(flow[1], layers[2]), VGroup(drop, chip(L[3], CORAL).next_to(drop, DOWN, buff=0.1))]


# 38 ---------------------------------------------------------------------------- data cards
@design("dataset", ["deck", "labels", "synthetic"],
        ["data", "dataset", "datasets", "training data", "examples", "labels", "labeled", "annotation",
         "synthetic", "synthetic data", "curate", "curation", "benchmark", "samples", "collect", "web data"],
        ["DATA", "examples", "labels", "generator", "filtered"], describes="What the model learns from")
def dataset(L, P, v):
    if v == 0:
        cards = VGroup()
        for i in range(5):
            c = RoundedRectangle(corner_radius=0.15, width=2.6, height=3.4, stroke_color=P.cycle(i), stroke_width=2.4, fill_color=PANEL, fill_opacity=1)
            lines_ = VGroup(*[Line([-0.9, 1.0 - k * 0.4, 0], [0.9 - 0.5 * (k % 2), 1.0 - k * 0.4, 0], stroke_color=P.cycle(i), stroke_width=2, stroke_opacity=0.6) for k in range(5)])
            cards.add(VGroup(c, lines_).rotate(-0.08 * (i - 2)).move_to([(i - 2) * 0.55, 0.5 - abs(i - 2) * 0.12, 0]))
        return [cards[:2], cards[2:4], VGroup(cards[4], T(L[1], 11, WHITE).next_to(cards, DOWN, buff=0.3))]
    if v == 1:
        rows = VGroup()
        for i, (k, lab) in enumerate([("image", "CAT"), ("doc", "SPAM"), ("image", "DOG"), ("doc", "OK")]):
            ic = ICONS[k](SLATE, 0.6)
            tag = chip(lab, P.cycle(i))
            rows.add(VGroup(ic, arrow(ORIGIN, RIGHT * 1.2, SLATE, 2, 0), tag).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, buff=0.4, aligned_edge=LEFT)
        return [VGroup(rows[0], T(L[2], 11, WHITE).next_to(rows, UP, buff=0.3)), rows[1], rows[2], rows[3]]
    gen = icon_card("robot", L[3], AMBER, 1.2).move_to([0, 2.6, 0])
    pile = VGroup(*[icon_doc(SLATE, 0.6) for _ in range(8)]).arrange_in_grid(rows=2, buff=0.2).move_to([0, 0.5, 0])
    keep = VGroup(*[pile[i].copy().set_color(MINT) for i in (0, 3, 5)])
    sieve = DashedLine([-2.6, -0.6, 0], [2.6, -0.6, 0], stroke_color=AMBER, stroke_width=3)
    out = VGroup(*[icon_doc(MINT, 0.6) for _ in range(3)]).arrange(RIGHT, buff=0.25).move_to([0, -1.8, 0])
    return [gen, VGroup(arrow(gen.get_bottom(), pile.get_top(), AMBER, 2.4), pile), VGroup(sieve, keep), VGroup(out, T(L[4], 10, MINT).next_to(out, DOWN, buff=0.15))]


# 39 ---------------------------------------------------------------------------- time
@design("time_saved", ["stopwatch", "hourglass", "race"],
        ["time", "faster", "fast", "speed", "speedup", "latency", "seconds", "hours", "slow", "quick",
         "real-time", "realtime", "wait", "delay", "instant", "minutes"],
        ["TIME", "before", "after", "slow", "fast"], describes="How long it takes")
def time_saved(L, P, v):
    if v == 0:
        face = Circle(radius=2.0, stroke_color=WHITE, stroke_width=3, fill_color=PANEL, fill_opacity=1).move_to([0, 0.3, 0])
        knob = RoundedRectangle(corner_radius=0.06, width=0.5, height=0.35, stroke_color=WHITE, stroke_width=2.4).next_to(face, UP, buff=0.05)
        old = AnnularSector(inner_radius=1.2, outer_radius=1.85, angle=-TAU * 0.8, start_angle=PI / 2, fill_color=SLATE, fill_opacity=0.25).move_arc_center_to(face.get_center())
        new = AnnularSector(inner_radius=1.2, outer_radius=1.85, angle=-TAU * 0.22, start_angle=PI / 2, fill_color=MINT, fill_opacity=0.85).move_arc_center_to(face.get_center())
        hand = Line(face.get_center(), face.get_center() + 1.6 * np.array([math.cos(PI / 2 - TAU * 0.22), math.sin(PI / 2 - TAU * 0.22), 0]), stroke_color=WHITE, stroke_width=4)
        tags = VGroup(chip(L[1], SLATE).next_to(face, DOWN, buff=0.3).shift(LEFT * 1.2), chip(L[2], MINT).next_to(face, DOWN, buff=0.3).shift(RIGHT * 1.2))
        return [VGroup(face, knob), VGroup(old, tags[0]), VGroup(new, hand, tags[1])]
    if v == 1:
        glass = VGroup(Polygon([-1.3, 2.6, 0], [1.3, 2.6, 0], [0.12, 0.4, 0], [1.3, -1.8, 0], [-1.3, -1.8, 0], [-0.12, 0.4, 0],
                               stroke_color=WHITE, stroke_width=2.6, fill_color=PANEL, fill_opacity=0.9),
                       Line([-1.6, 2.6, 0], [1.6, 2.6, 0], stroke_color=AMBER, stroke_width=5), Line([-1.6, -1.8, 0], [1.6, -1.8, 0], stroke_color=AMBER, stroke_width=5))
        top_sand = Polygon([-0.8, 1.7, 0], [0.8, 1.7, 0], [0.1, 0.55, 0], [-0.1, 0.55, 0], stroke_width=0, fill_color=AMBER, fill_opacity=0.7)
        stream = Line([0, 0.5, 0], [0, -1.2, 0], stroke_color=AMBER, stroke_width=2)
        pile = Polygon([-1.0, -1.75, 0], [1.0, -1.75, 0], [0, -1.05, 0], stroke_width=0, fill_color=AMBER, fill_opacity=0.7)
        return [glass, top_sand, VGroup(stream, pile), chip(L[0], AMBER).next_to(glass, RIGHT, buff=0.2)]
    lanes = VGroup(*[Line([-3.0, y, 0], [3.0, y, 0], stroke_color=DARK, stroke_width=2) for y in (1.4, -0.4)])
    finish = Line([2.6, 2.3, 0], [2.6, -1.3, 0], stroke_color=WHITE, stroke_width=3)
    slow = VGroup(Dot([-0.4, 1.4, 0], radius=0.22, color=SLATE), T(L[3], 10, SLATE).move_to([-2.2, 1.8, 0]))
    fast = VGroup(Dot([2.3, -0.4, 0], radius=0.22, color=MINT), T(L[4], 10, MINT).move_to([-2.2, 0.0, 0]))
    trail = VGroup(*[Line([2.3 - 0.5 * k, -0.4, 0], [2.0 - 0.5 * k, -0.4, 0], stroke_color=MINT, stroke_width=3, stroke_opacity=1 - 0.2 * k) for k in range(1, 5)])
    return [VGroup(lanes, finish), slow, VGroup(trail, fast)]


# 40 ---------------------------------------------------------------------------- chevrons
@design("chevrons", ["arrow_row", "circle", "converge"],
        ["pipeline", "flow", "stages", "end to end", "end-to-end", "framework", "system", "architecture",
         "overview", "process", "transforms", "turns into", "produces", "input output"],
        ["THE PIPELINE", "input", "process", "refine", "output"], describes="From input to output")
def chevrons(L, P, v):
    def chevron(label, col, w=1.7, h=1.0):
        poly = Polygon([-w / 2, h / 2, 0], [w / 2 - 0.3, h / 2, 0], [w / 2, 0, 0], [w / 2 - 0.3, -h / 2, 0], [-w / 2, -h / 2, 0], [-w / 2 + 0.3, 0, 0],
                       stroke_color=col, stroke_width=2.4, fill_color=col, fill_opacity=0.16)
        return VGroup(poly, T(label, 9, WHITE, maxw=w - 0.55).move_to(poly).shift(RIGHT * 0.08))
    if v == 0:
        cs = VGroup(*[chevron(L[i + 1], P.cycle(i), 1.85, 1.1) for i in range(4)]).arrange(RIGHT, buff=-0.12).move_to([0, 0.6, 0])
        return [cs[0], cs[1], cs[2], cs[3]]
    if v == 1:
        segs = VGroup()
        for i in range(4):
            col = P.cycle(i)
            seg = AnnularSector(inner_radius=1.4, outer_radius=2.3, angle=-TAU / 4 + 0.08, start_angle=PI / 2 - TAU * i / 4 - 0.04,
                                fill_color=col, fill_opacity=0.25, stroke_color=col, stroke_width=2)
            mid = PI / 2 - TAU * i / 4 - TAU / 8
            lab = T(L[i + 1], 9, col).move_to([2.95 * math.cos(mid), 0.5 + 2.95 * math.sin(mid), 0])
            segs.add(VGroup(seg.shift(UP * 0.5), lab))
        return [segs[0], segs[1], segs[2], VGroup(segs[3], T(L[0], 11, WHITE).move_to([0, 0.5, 0]))]
    srcs = VGroup(*[chip(L[i + 1], P.cycle(i)) for i in range(3)]).arrange(DOWN, buff=1.0).move_to([-2.3, 0.6, 0])
    hub = node(L[4], w=2.2, h=1.0, color=MINT).move_to([1.8, 0.6, 0])
    curves = VGroup(*[CurvedArrow(s.get_right(), hub.get_left(), angle=(i - 1) * 0.5, color=P.cycle(i), stroke_width=3) for i, s in enumerate(srcs)])
    return [srcs, curves, hub]


# 41 ---------------------------------------------------------------------------- spotlight choice
@design("spotlight", ["stage", "grid_pick", "odd_one"],
        ["best", "winner", "choose", "chosen", "select", "standout", "key", "important",
         "critical", "focus", "unique", "different", "outlier", "anomaly", "detect"],
        ["THE KEY PIECE", "this one", "the rest", "stands out", "ignored"], describes="One thing matters most")
def spotlight(L, P, v):
    if v == 0:
        items = VGroup(*[icon_doc(SLATE if i != 2 else AMBER, 0.9) for i in range(5)]).arrange(RIGHT, buff=0.35).move_to([0, -1.2, 0])
        beam = Polygon([-0.25, 3.0, 0], [0.25, 3.0, 0], items[2].get_center() + np.array([0.75, -0.6, 0]), items[2].get_center() + np.array([-0.75, -0.6, 0]),
                       stroke_width=0, fill_color=AMBER, fill_opacity=0.14)
        lamp = Ellipse(width=0.9, height=0.35, stroke_color=AMBER, stroke_width=2.6, fill_color=AMBER, fill_opacity=0.6).move_to([0, 3.05, 0])
        return [items, VGroup(lamp, beam), chip(L[1], AMBER).next_to(items, DOWN, buff=0.35)]
    if v == 1:
        grid = VGroup(*[Circle(radius=0.32, stroke_color=SLATE, stroke_width=2, fill_color=SLATE, fill_opacity=0.12) for _ in range(20)]).arrange_in_grid(rows=4, buff=0.38).move_to([0, 0.6, 0])
        pick = grid[13].copy().set_stroke(AMBER, 4).set_fill(AMBER, 0.6)
        ring = Circle(radius=0.6, stroke_color=AMBER, stroke_width=3).move_to(pick)
        return [grid[:10], grid[10:], VGroup(pick, ring, chip(L[3], AMBER).next_to(grid, DOWN, buff=0.35))]
    same = VGroup(*[Square(side_length=0.6, stroke_color=P.accent, stroke_width=2.2, fill_color=P.accent, fill_opacity=0.2) for _ in range(15)]).arrange_in_grid(rows=3, buff=0.3).move_to([0, 0.8, 0])
    odd = Circle(radius=0.36, stroke_color=CORAL, stroke_width=3, fill_color=CORAL, fill_opacity=0.4).move_to(same[8])
    same[8].set_opacity(0)
    ring = Circle(radius=0.6, stroke_color=CORAL, stroke_width=2.4).move_to(odd)
    return [same[:8], same[9:], VGroup(odd, ring, chip(L[3], CORAL).next_to(same, DOWN, buff=0.4))]


# 42 ---------------------------------------------------------------------------- growth staircase
@design("growth", ["bars_up", "rocket", "snowball"],
        ["growth", "grow", "grows", "compound", "scales", "scaling", "improve", "improves", "better",
         "rising", "exponential", "momentum", "accelerate", "self-improving", "bootstrap", "flywheel"],
        ["GROWTH", "early", "middle", "later", "compounding"], describes="Each round builds on the last")
def growth(L, P, v):
    if v == 0:
        bars = VGroup(*[RoundedRectangle(corner_radius=0.06, width=0.9, height=0.6 * (1.5 ** i), stroke_width=0, fill_color=P.cycle(i), fill_opacity=0.8)
                        for i in range(5)]).arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to([0, -0.4, 0])
        bars.align_to([0, -2.4, 0], DOWN)
        trend = arrow(bars[0].get_top() + UP * 0.3, bars[-1].get_top() + UP * 0.3 + RIGHT * 0.2, WHITE, 3, 0)
        return [bars[:2], bars[2:4], VGroup(bars[4], trend, T(L[0], 11, WHITE).next_to(bars, UP, buff=0.4).shift(LEFT * 1.2))]
    if v == 1:
        path = VMobject(stroke_color=AMBER, stroke_width=3, stroke_opacity=0.8)
        path.set_points_smoothly([[-2.8, -2.2, 0], [-1.2, -1.8, 0], [0.2, -0.8, 0], [1.4, 0.8, 0], [2.4, 2.8, 0]])
        rocket = VGroup(Polygon([0, 0.55, 0], [0.22, 0.1, 0], [0.22, -0.4, 0], [-0.22, -0.4, 0], [-0.22, 0.1, 0], stroke_color=WHITE, stroke_width=2.4, fill_color=PANEL, fill_opacity=1),
                        Polygon([-0.22, -0.2, 0], [-0.42, -0.5, 0], [-0.22, -0.4, 0], stroke_color=WHITE, stroke_width=2),
                        Polygon([0.22, -0.2, 0], [0.42, -0.5, 0], [0.22, -0.4, 0], stroke_color=WHITE, stroke_width=2),
                        Dot([0, 0.08, 0], radius=0.07, color=P.accent)).rotate(-0.45).move_to([2.4, 2.6, 0])
        marks = VGroup(*[Dot(path.point_from_proportion(t), radius=0.1, color=P.cycle(i)) for i, t in enumerate((0.1, 0.4, 0.7))])
        labs = VGroup(*[T(L[i + 1], 9, P.cycle(i)).next_to(m, RIGHT, buff=0.15) for i, m in enumerate(marks)])
        return [VGroup(path, marks[0], labs[0]), VGroup(marks[1], labs[1]), VGroup(marks[2], labs[2]), rocket]
    balls = VGroup(*[Circle(radius=r, stroke_color=P.cycle(i), stroke_width=2.6, fill_color=P.cycle(i), fill_opacity=0.18)
                     for i, r in enumerate((0.3, 0.55, 0.85, 1.2))])
    xs = [-2.6, -1.6, -0.1, 1.9]
    slope = Line([-3.2, -1.0, 0], [3.2, -2.4, 0], stroke_color=SLATE, stroke_width=3)
    theta = math.atan2(-1.4, 6.4)
    normal = np.array([-math.sin(theta), math.cos(theta), 0])
    for b, x in zip(balls, xs):
        y = -1.0 + (x + 3.2) * (-1.4 / 6.4)
        b.move_to(np.array([x, y, 0]) + normal * (b.radius + 0.03))
    return [VGroup(slope, balls[0], T(L[1], 9, P.accent).next_to(balls[0], UP, buff=0.12)), balls[1], balls[2],
            VGroup(balls[3], T(L[4], 10, P.cycle(3)).next_to(balls[3], UP, buff=0.15))]
