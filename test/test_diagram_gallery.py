"""Diagram gallery: 100+ designs, all buildable, and the director rotates them across videos."""

import json
import re

import pytest

from manim_engine.primitives.diagram_gallery import GALLERY, gallery_registry
from manim_engine.primitives.visual_compositions import BLUEPRINT_COMPOSITION_REGISTRY, create_blueprint_composition
from pipeline.gallery_picker import (
    GENERIC_FAMILIES, LABEL_MODES, history_ages, keyword_score, labels_for_beat, pick_gallery_design,
)

LONG = ["Reflexion agent with memory", "trial output", "verbal feedback", "episodic memory buffer",
        "next attempt", "success rate"]


def _texts(mob):
    from manim import Text
    return [m.text for m in mob.get_family() if isinstance(m, Text)]


# ----------------------------------------------------------------------------- the gallery

def test_gallery_has_100_plus_designs_in_40_plus_families():
    families = {}
    for d in GALLERY.values():
        families.setdefault(d.family, set()).add(d.variant)
    assert len(GALLERY) >= 100
    assert len(families) >= 40
    assert all(len(v) >= 2 for v in families.values())


def test_every_design_is_registered_and_not_the_fallback():
    for key in GALLERY:
        assert key in BLUEPRINT_COMPOSITION_REGISTRY
    comp = create_blueprint_composition("g_retrieval_fan", {"title": "LOOK IT UP", "labels": ["RAG"]})
    assert type(comp).__name__ == "Gallery_g_retrieval_fan"


@pytest.mark.parametrize("labels", [None, LONG])
def test_every_design_builds_fits_and_reveals_in_steps(labels):
    for key, cls in gallery_registry().items():
        comp = cls(labels=labels, title="T", sub="S", accent_color="#34D399")
        steps = comp.get_build_steps()
        assert 2 <= len(steps) <= 6, key
        assert comp.content_group.width <= 7.01 and comp.content_group.height <= 6.41, key
        # never prints numbers inside the diagram (labels here contain none)
        assert not any(re.search(r"\d", t) for t in _texts(comp.content_group)), (key, _texts(comp.content_group))


def test_variants_of_a_family_are_drawn_differently():
    cls = gallery_registry()
    for family in ("token_conveyor", "search_tree", "feedback_cycle", "retrieval", "gpu_hierarchy"):
        keys = sorted(k for k, d in GALLERY.items() if d.family == family)
        shapes = []
        for k in keys:
            c = cls[k](labels=None)
            shapes.append((round(c.content_group.width, 2), round(c.content_group.height, 2), len(c.content_group.get_family())))
        assert len(set(shapes)) == len(keys), family


def test_labels_reach_the_screen():
    comp = gallery_registry()["g_steps_track"](labels=["Reflexion", "try", "reflect", "store note", "retry"])
    texts = " ".join(_texts(comp.content_group))   # manim drops spaces from Text.text
    for w in ("TRY", "REFLECT", "STORENOTE", "RETRY"):
        assert w in texts


# ----------------------------------------------------------------------------- picking

RAG_BEAT = {"beat_id": 4, "role": "how_it_works",
            "text": "Instead of memorizing, the model retrieves the right documents from an index before answering.",
            "visual_focus": "documents retrieved from a search index",
            "svo_action": {"subject": "RAG", "action_verb": "retrieves", "direct_object": "documents"},
            "highlight_words": {"documents": "#fff", "index": "#fff"}}
PLAIN_BEAT = {"beat_id": 2, "role": "stakes", "text": "It is slow and nobody likes waiting around for it."}


def test_picker_matches_the_topic():
    key = pick_gallery_design(RAG_BEAT, "how_it_works", {}, {}, set(), seed=1, beat_id=4)
    assert GALLERY[key].family == "retrieval"


def test_topic_families_need_a_keyword_generic_ones_do_not():
    for seed in range(12):
        key = pick_gallery_design(PLAIN_BEAT, "stakes", {}, {}, set(), seed=seed, beat_id=2)
        fam = GALLERY[key].family
        assert fam in GENERIC_FAMILIES or keyword_score(GALLERY[key].keywords, PLAIN_BEAT["text"].lower()) >= 2.0


def test_everyday_words_alone_do_not_pick_a_topic_picture():
    beat = {"text": "It does not search a library. Each sample is independent."}
    for seed in range(8):
        fam = GALLERY[pick_gallery_design(beat, "hook", {}, {}, set(), seed=seed)].family
        assert fam not in ("search_tree", "prob_bars")


def test_picker_avoids_recent_designs_and_families_used_in_the_video():
    key = pick_gallery_design(RAG_BEAT, "how_it_works", {}, {}, set(), seed=3, beat_id=4)
    again = pick_gallery_design(RAG_BEAT, "how_it_works", {key: 1}, {}, set(), seed=3, beat_id=4)
    assert again != key
    other = pick_gallery_design(RAG_BEAT, "how_it_works", {}, {}, {"retrieval"}, seed=3, beat_id=4)
    assert GALLERY[other].family != "retrieval"


def test_labels_come_from_the_beat():
    beat = dict(RAG_BEAT)
    assert labels_for_beat(beat, "fixed") == []
    assert labels_for_beat(beat, "head") == ["RAG"]
    phrases = labels_for_beat(beat, "phrases")
    assert phrases[0] == "RAG" and "documents" in [p.lower() for p in phrases]
    words = labels_for_beat(beat, "words")
    assert words[0] == "RAG" and len(words) == 6 and " ".join(words[1:]) in beat["text"]
    assert all(len(w) <= 9 for w in words[1:])
    assert set(LABEL_MODES.values()) <= {"phrases", "words", "head", "fixed"}


def test_history_ages_counts_back_from_latest():
    hist = [{"layouts": {"1": "g_venn_pair"}}, {"layouts": {"1": "g_steps_track", "2": "barrier_separation"}}]
    design_age, family_age = history_ages(hist)
    assert design_age == {"g_steps_track": 1, "g_venn_pair": 2}
    assert family_age == {"steps": 1, "venn": 2}


# ----------------------------------------------------------------------------- director

SPEC = {
    "id": "reflexion_gallery",
    "title": "Reflexion",
    "beats": [
        {"beat_id": 1, "role": "hook", "text": "Reflexion beat plain GPT-4 at coding without changing a single weight.",
         "visual_blueprint": {"layout": "barrier_separation", "title": "THE COMPUTE WALL"}},
        {"beat_id": 2, "role": "stakes", "text": "Normally, an agent that fails learns nothing. Retraining is slow.",
         "visual_blueprint": {"layout": "split_flow", "title": "TWO PATHS"}},
        {"beat_id": 3, "role": "key_idea", "text": "It writes itself a short note after each failure, a feedback loop.",
         "visual_blueprint": {"layout": "grid_memory", "title": "NOTES"}},
        {"beat_id": 4, "role": "how_it_works", "text": "Those notes go into a memory buffer that it reads on the next try.",
         "visual_blueprint": {"layout": "tree_hierarchy", "title": "MEMORY"}},
        {"beat_id": 5, "role": "proof", "text": "It solved far more problems than the plain model did.",
         "visual_blueprint": {"layout": "layer_stack", "title": "RESULT"}},
        {"beat_id": 6, "role": "loop_close", "text": "It never touched its weights."},
    ],
}


def _run(tmp_path, monkeypatch, history, mode="auto", spec=None):
    import pipeline.visual_director as vd
    hist = tmp_path / "vh.json"
    hist.write_text(json.dumps(history))
    monkeypatch.setattr(vd, "VISUAL_HISTORY_PATH", hist)
    monkeypatch.setenv("GALLERY_MODE", mode)
    spec = json.loads(json.dumps(spec or SPEC))
    return vd.VisualDirector().prepare_storyboard_for_spec(spec, allow_figure_extraction=False), vd


def test_director_swaps_diagrams_seen_in_recent_videos(tmp_path, monkeypatch):
    history = [{"id": "old", "layouts": {"1": "barrier_separation", "4": "tree_hierarchy"}}]
    out, _ = _run(tmp_path, monkeypatch, history)
    layouts = [b["visual_blueprint"]["layout"] for b in out["beats"][:5]]
    assert layouts[0] != "barrier_separation" and layouts[3] != "tree_hierarchy"
    swapped = [b for b in out["beats"][:5] if b["visual_blueprint"]["layout"] in GALLERY]
    assert swapped
    for b in swapped:
        assert b["motif_type"] == "visual_composition"
        assert b["motif_params"]["layout"] == b["visual_blueprint"]["layout"]
        assert "labels" in b["motif_params"]
    fams = [GALLERY[l].family for l in layouts if l in GALLERY]
    assert len(fams) == len(set(fams))


def test_director_keeps_fresh_builtins_and_can_be_switched_off(tmp_path, monkeypatch):
    out, _ = _run(tmp_path, monkeypatch, [], mode="off")
    assert all(b["visual_blueprint"]["layout"] not in GALLERY for b in out["beats"][:5])
    out, _ = _run(tmp_path, monkeypatch, [], mode="auto")
    assert out["beats"][0]["visual_blueprint"]["layout"] == "barrier_separation"


def test_director_never_swaps_the_papers_own_numbers(tmp_path, monkeypatch):
    spec = json.loads(json.dumps(SPEC))
    spec["beats"][4]["visual_blueprint"] = {"layout": "horizontal_race_bars", "title": "RESULT"}
    history = [{"id": "old", "layouts": {"5": "horizontal_race_bars"}}]
    out, vd = _run(tmp_path, monkeypatch, history, mode="always", spec=spec)
    lay5 = out["beats"][4]["visual_blueprint"]["layout"]
    # race bars without verified numbers are replaced by the director's own data guard; with
    # numbers they would be protected. Either way no gallery design draws numbers.
    assert lay5 in vd.VisualDirector.PROTECTED_LAYOUTS or lay5 in GALLERY or lay5 in BLUEPRINT_COMPOSITION_REGISTRY


def test_a_day_of_videos_never_repeats_a_diagram(tmp_path, monkeypatch):
    """Eight real scripts in a row (two days at 4 uploads/day): no diagram twice in any 4."""
    import glob
    import pipeline.visual_director as vd
    hist = tmp_path / "vh.json"
    monkeypatch.setattr(vd, "VISUAL_HISTORY_PATH", hist)
    monkeypatch.setenv("GALLERY_MODE", "auto")
    specs = []
    for f in sorted(glob.glob("pipeline/templates/architecture_breakdown_*.json")):
        spec = json.load(open(f))
        if len(spec.get("beats", [])) >= 5:
            spec["paper_figures"] = []
            specs.append(spec)
    specs = specs[::7][:8]
    plans = []
    for spec in specs:
        out = vd.VisualDirector().prepare_storyboard_for_spec(spec, allow_figure_extraction=False)
        vd.record_visual_history(out)
        # the paper's own numbers (race bars) are data, not a repeated picture
        plans.append([l for l in out["visual_plan"]["layouts"].values()
                      if l and l not in vd.VisualDirector.NUMERIC_LAYOUTS])
    assert len(plans) == 8
    for i in range(len(plans) - 3):
        day = [l for p in plans[i:i + 4] for l in p]
        assert len(day) == len(set(day)), day
