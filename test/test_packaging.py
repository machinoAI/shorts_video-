"""Packaging: titles, hashtags, tags, descriptions and Instagram limits."""

import re

from pipeline import shorts_packaging as P


def _spec(**kw):
    base = {
        "id": "nerf_part_2",
        "title": "NeRF: Why Voxel Grids Ran Out of Memory",
        "category": "architecture_breakdown",
        "domain_taxonomy": "multimodal_diffusion",
        "arxiv_id": "2003.08934",
        "paper_title": "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis",
        "authors": ["Ben Mildenhall", "Pratul Srinivasan"],
        "beats": [
            {"beat_id": 1, "text": "NeRF rebuilt a full 3D scene from 100 photos with no mesh at all.", "start": 0, "end": 4},
            {"beat_id": 2, "text": "Voxel grids store every empty cube of air, so memory grows with the cube of resolution.", "start": 4, "end": 11},
            {"beat_id": 3, "text": "NeRF stores the scene inside a small neural network instead.", "start": 11, "end": 18},
            {"beat_id": 6, "text": "That is how 100 photos become a scene you can fly through.", "start": 40, "end": 45},
        ],
        "packaging": {
            "subject": "NeRF",
            "search_keyword": "how NeRF works",
            "title_candidates": [
                "Why NeRF Stores 3D Scenes in a Network",
                "NeRF: 3D Scenes Without a Single Mesh",
                "100 Photos In, a 3D Scene Out: NeRF",
            ],
            "description_first_line": "How NeRF works: a small network turns 100 photos into a 3D scene you can view from any angle.",
            "takeaway": "NeRF stores a scene as a function, not as a mesh.",
            "topic_hashtags": ["#NeRF", "#3DReconstruction"],
            "pinned_comment_question": "Would you trust a NeRF capture for real estate tours, or is a mesh still safer?",
        },
    }
    base.update(kw)
    return base


def test_title_is_grounded_short_and_names_subject():
    choice = P.choose_title(_spec(), history=[])
    t = choice["title"]
    assert len(t) <= P.TITLE_MAX_CHARS
    assert "NeRF" in t
    assert "#shorts" not in t.lower()


def test_title_rejects_numbers_not_in_script_or_paper():
    spec = _spec()
    spec["packaging"]["title_candidates"] = ["NeRF Is 47x Faster Than Meshes"]
    score, reasons = P.score_title("NeRF Is 47x Faster Than Meshes", spec, [])
    assert score < 0 and "number" in reasons[0]
    assert P.choose_title(spec, history=[])["title"] != "NeRF Is 47x Faster Than Meshes"


def test_title_rejects_hype_and_overlength():
    spec = _spec()
    assert P.score_title("This INSANE NeRF Trick Destroys Meshes", spec, [])[0] < 0
    assert P.score_title("NeRF " + "x" * 60, spec, [])[0] < 0


def test_title_avoids_duplicates_of_published_titles():
    spec = _spec()
    history = ["Why NeRF Stores 3D Scenes in a Network", "NeRF Explained #Shorts"]
    t = P.choose_title(spec, history=history)["title"]
    assert t != "Why NeRF Stores 3D Scenes in a Network"


def test_series_parts_do_not_collapse_to_the_same_title():
    """The old '<Paper> Explained' title made every part of a series identical."""
    history = []
    titles = []
    for part, angle in [("1/5", "Why polygons failed on fog and glass"),
                        ("2/5", "How rays sample a 5D field"),
                        ("3/5", "Positional encoding recovers fine detail")]:
        spec = {"id": f"nerf_{part[0]}", "title": "NeRF", "paper_title": "NeRF", "part": part, "angle": angle,
                "beats": [{"text": angle}]}
        t = P.choose_title(spec, history=history)["title"]
        titles.append(t)
        history.append(t)
    assert len(set(titles)) == 3


def test_youtube_hashtags_are_few_and_specific_first():
    tags = P.hashtags_for(_spec(), "youtube")
    assert 3 <= len(tags) <= P.YOUTUBE_HASHTAGS
    assert tags[0] == "#NeRF"
    assert all(re.fullmatch(r"#[A-Za-z0-9]+", t) for t in tags)
    assert "#Shorts" not in tags


def test_instagram_hashtags_never_exceed_five():
    tags = P.hashtags_for(_spec(), "instagram")
    assert len(tags) <= 5
    text = "Caption with #One #Two #Three\n\n#Four #Five #Six #Seven"
    assert len(re.findall(r"#\w+", P.limit_hashtags(text, 5))) == 5


def test_keyword_hashtags_use_word_boundaries():
    # "storage" must not trigger #RAG, "attention" alone must not add #LLM
    spec = {"id": "x", "title": "Grid storage costs", "beats": [{"text": "storage storage attention"}]}
    tags = P.topic_hashtags(spec)
    assert "#RAG" not in tags
    assert "#LLM" not in tags


def test_youtube_tags_fit_the_api_budget():
    tags = P.youtube_tags(_spec(), "Why NeRF Stores 3D Scenes in a Network")
    cost = sum(len(t) + (2 if " " in t else 0) + 1 for t in tags)
    assert cost <= 500
    assert "how NeRF works" in tags


def test_description_leads_with_keyword_and_credits_paper():
    spec = _spec()
    d = P.build_description(spec, "Why NeRF Stores 3D Scenes in a Network", P.hashtags_for(spec),
                            channel={"url": "https://youtube.com/@x"})
    first = d.splitlines()[0]
    assert "NeRF" in first and len(first) <= 150
    assert "arxiv.org/abs/2003.08934" in d
    assert "Ben Mildenhall et al." in d
    assert d.strip().endswith(" ".join(P.hashtags_for(spec)))


def test_pinned_comment_prefers_specific_question():
    assert P.pinned_comment(_spec()).startswith("Would you trust a NeRF")


def test_subject_from_acronym_in_title():
    assert P.subject_name({"title": "Neural Radiance Fields (NeRF) for View Synthesis"}) == "NeRF"
    assert P.subject_name({"metadata": {"model_a": "vLLM / PagedAttention"}, "title": "KV cache"}) == "vLLM"


def test_publisher_metadata_uses_packaging():
    from pipeline.publisher import generate_shorts_metadata
    meta = generate_shorts_metadata(_spec(), "video.mp4")
    assert "NeRF" in meta["title"] and len(meta["title"]) <= 50
    assert meta["hashtags"][0] == "#NeRF"
    assert meta["pinned_comment"].startswith("Would you trust")
    assert "Chapters" not in meta["description"]  # Shorts do not show chapters
