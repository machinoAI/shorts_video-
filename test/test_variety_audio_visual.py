"""Variety: voice pacing, music, SFX, loudness, layout placement and cross-video history."""

import json

import numpy as np

from pipeline.prosody import build_prosody_plan, split_sentences, trim_silence

SPEC = {
    "id": "reflexion_demo",
    "domain_taxonomy": "algorithmic_search",
    "beats": [
        {"beat_id": 1, "role": "hook", "text": "Reflexion beat plain GPT-4 at coding without changing a single weight."},
        {"beat_id": 2, "role": "stakes", "text": "Normally, an agent that fails learns nothing. Retraining is slow."},
        {"beat_id": 3, "role": "key_idea", "text": "So how does it improve? It writes itself a short note after each failure."},
        {"beat_id": 4, "role": "how_it_works", "text": "Those notes go into a memory buffer that it reads on the next try."},
        {"beat_id": 5, "role": "proof", "text": "On HumanEval it solved 91 percent of problems. GPT-4 alone solved 80."},
        {"beat_id": 6, "role": "loop_close", "text": "It never touched its weights. It just read its own notes."},
    ],
}


# ----------------------------------------------------------------------------- prosody

def test_pace_varies_by_role_and_key_idea_is_slower_than_hook():
    plan = build_prosody_plan(SPEC, base_speed=1.12, provider="kokoro")
    speeds = {b.role: b.speed for b in plan.beats}
    assert speeds["key_idea"] < speeds["hook"]
    assert speeds["proof"] < speeds["hook"]
    assert len({b.speed for b in plan.beats}) >= 4  # not one fixed speed any more


def test_pauses_are_designed_not_uniform():
    plan = build_prosody_plan(SPEC, base_speed=1.12, provider="kokoro")
    pauses = [b.pause_after for b in plan.beats]
    assert len(set(pauses)) >= 4
    assert plan.beats[1].pause_after > plan.beats[2].pause_after  # longer breath before the "aha"
    assert plan.beats[-1].pause_after <= 0.15                       # loops straight back


def test_sentence_level_for_local_voices_and_question_gap():
    plan = build_prosody_plan(SPEC, base_speed=1.12, provider="kokoro")
    assert plan.split_sentences
    key = plan.beats[2]
    assert len(key.segments) == 2
    assert key.segments[0].text.endswith("?") and key.segments[0].gap_after >= 0.3


def test_paid_voices_get_whole_beats():
    plan = build_prosody_plan(SPEC, base_speed=1.05, provider="elevenlabs")
    assert not plan.split_sentences
    assert all(len(b.segments) == 1 for b in plan.beats)


def test_rhythm_differs_between_videos_but_is_deterministic():
    a1 = build_prosody_plan(SPEC, 1.12, "kokoro").to_dict()
    a2 = build_prosody_plan(SPEC, 1.12, "kokoro").to_dict()
    b = build_prosody_plan({**SPEC, "id": "other_video"}, 1.12, "kokoro").to_dict()
    assert a1 == a2
    assert [x["speed"] for x in a1["beats"]] != [x["speed"] for x in b["beats"]]


def test_split_sentences_keeps_decimals():
    assert split_sentences("It scored 3.5 points. Then it stopped.") == ["It scored 3.5 points.", "Then it stopped."]


def test_trim_silence_removes_edges_only():
    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.3
    padded = np.concatenate([np.zeros(sr // 2, np.float32), tone, np.zeros(sr // 2, np.float32)])
    out = trim_silence(padded, sr)
    assert abs(len(out) - sr) < sr * 0.1


# ----------------------------------------------------------------------------- music / sfx / loudness

def test_score_differs_per_video_and_builds_toward_proof():
    from scripts.synth_music_generator import generate_lofi_ambient_soundtrack as g
    sections = [(0, "hook"), (4, "stakes"), (11, "key_idea"), (18, "how_it_works"), (27, "proof"), (38, "loop_close")]
    a = g(45.0, seed=1, sections=sections, domain="neural_attention")
    b = g(45.0, seed=2, sections=sections, domain="hardware_efficiency")
    sr = 24000
    assert abs(np.corrcoef(a[: sr * 20], b[: sr * 20])[0, 1]) < 0.3
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    assert rms(a[27 * sr:38 * sr]) > rms(a[0:4 * sr])  # proof is fuller than the hook


def test_legacy_soundtrack_still_available():
    from scripts.synth_music_generator import generate_lofi_ambient_soundtrack as g
    assert len(g(5.0)) == 5 * 24000


def test_sfx_vary_between_videos():
    from pipeline.aligner import generate_kinetic_sfx_cues
    timing = [{"beat_id": i, "start": (i - 1) * 6.0, "duration": 5.5, "word_timings": [], "text": b["text"]}
              for i, b in enumerate(SPEC["beats"], start=1)]
    a = generate_kinetic_sfx_cues(timing, spec=SPEC)
    b = generate_kinetic_sfx_cues(timing, spec={**SPEC, "id": "another_one"})
    sig = lambda cues: [(c["sound_type"], c["timestamp"]) for c in cues]
    assert sig(a) != sig(b)
    assert not any("subscribe" in c.get("reason", "") for c in a)


def test_loudness_normalisation_hits_target():
    from pipeline.loudness import integrated_loudness, normalize_loudness
    sr = 24000
    x = (0.08 * np.sin(2 * np.pi * 300 * np.arange(sr * 4) / sr)).astype(np.float32)
    y = normalize_loudness(x, sr)
    assert abs(integrated_loudness(y, sr) - (-14.0)) < 0.5
    assert float(np.max(np.abs(y))) <= 0.9


# ----------------------------------------------------------------------------- captions

def test_caption_chunks_carry_word_timings():
    from pipeline.subtitle_generator import generate_phrase_chunks
    beats = [{"beat_id": 1, "text": "Reflexion beat GPT-4 at coding", "word_timings": [
        {"word": w, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, w in enumerate("Reflexion beat GPT-4 at coding".split())]}]
    chunks = generate_phrase_chunks(beats)
    assert chunks and all("words" in c and c["words"] for c in chunks)
    assert chunks[0]["words"][0]["word"] == "Reflexion"


# ----------------------------------------------------------------------------- layouts

def _director_spec(**kw):
    spec = json.loads(json.dumps(SPEC))
    for b in spec["beats"][:5]:
        b["visual_blueprint"] = {}
    spec.update(kw)
    return spec


def test_figure_goes_to_best_matching_beat_not_always_beat_3(tmp_path, monkeypatch):
    import pipeline.visual_director as vd
    monkeypatch.setattr(vd, "VISUAL_HISTORY_PATH", tmp_path / "vh.json")
    fig = tmp_path / "fig.png"
    from PIL import Image
    Image.new("RGB", (40, 30), "white").save(fig)
    spec = _director_spec(paper_figures=[{"figure_id": "f1", "caption": "memory buffer of reflective notes",
                                          "image_path": str(fig)}])
    out = vd.VisualDirector().prepare_storyboard_for_spec(spec, allow_figure_extraction=False)
    assert out["visual_plan"]["figure_beat"] == 4   # "notes go into a memory buffer"
    assert out["beats"][3]["visual_blueprint"]["layout"] == "paper_figure"


def test_orphan_paper_figure_layout_is_replaced(tmp_path, monkeypatch):
    import pipeline.visual_director as vd
    monkeypatch.setattr(vd, "VISUAL_HISTORY_PATH", tmp_path / "vh.json")
    spec = _director_spec()
    spec["beats"][2]["visual_blueprint"] = {"layout": "paper_figure", "title": "X"}
    out = vd.VisualDirector().prepare_storyboard_for_spec(spec, allow_figure_extraction=False)
    assert out["beats"][2]["visual_blueprint"]["layout"] != "paper_figure"


def test_history_steers_away_from_repeated_layouts(tmp_path, monkeypatch):
    import pipeline.visual_director as vd
    hist = tmp_path / "vh.json"
    monkeypatch.setattr(vd, "VISUAL_HISTORY_PATH", hist)
    spec = _director_spec()
    spec["beats"][3]["visual_blueprint"] = {"layout": "grid_memory", "title": "MEMORY"}
    hist.write_text(json.dumps([
        {"id": "a", "layouts": {"4": "grid_memory"}, "role_layouts": {"how_it_works": "grid_memory"}},
        {"id": "b", "layouts": {"4": "grid_memory"}, "role_layouts": {"how_it_works": "grid_memory"}},
    ]))
    out = vd.VisualDirector().prepare_storyboard_for_spec(spec, allow_figure_extraction=False)
    assert out["beats"][3]["visual_blueprint"]["layout"] != "grid_memory"
    vd.record_visual_history(out)
    saved = json.loads(hist.read_text())
    assert saved[-1]["id"] == "reflexion_demo" and saved[-1]["layouts"]


def test_tech_news_never_draws_bars_without_numbers(tmp_path, monkeypatch):
    import pipeline.visual_director as vd
    monkeypatch.setattr(vd, "VISUAL_HISTORY_PATH", tmp_path / "vh.json")
    spec = _director_spec(category="tech_news", title="Kimi K3.1 Pro launch")
    out = vd.VisualDirector().prepare_storyboard_for_spec(spec, allow_figure_extraction=False)
    for b in out["beats"][:5]:
        bp = b.get("visual_blueprint") or {}
        assert not (bp.get("layout") == "horizontal_race_bars" and any(
            c.get("value") in (100.0, 85.0, 72.0) for c in bp.get("contestants", [])))
