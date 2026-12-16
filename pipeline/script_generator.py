"""
The Model Verse — Autonomous LLM Script & Content Ingestion Engine
Generates broadcast-grade 6-beat educational short specifications using Gemini 2.5 Flash.
Supports topic names, model profiles, and direct arXiv paper URLs / IDs.
"""

import os
import re
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=FutureWarning)
    try:
        import google.generativeai as genai
    except ImportError:
        genai = None

from pipeline.json_utils import robust_json_loads
from pipeline.arxiv_fetcher import fetch_arxiv_paper
from scripts.generate_math_svgs import render_math_to_svg
from pipeline.ollama_client import OllamaClient
from pipeline.config import CHANNEL_NAME, CHANNEL_HANDLE, CHANNEL_TAGLINE

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-flash-latest")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini" if API_KEY else "ollama").lower()

if API_KEY and genai is not None:
    try:
        genai.configure(api_key=API_KEY)
    except Exception as e:
        print(f"⚠️ Warning: genai.configure failed: {e}")

CATEGORIES = [
    "architecture_breakdown", "model_showdown", "mechanism_deepdive",
    "benchmark_news", "developer_perks", "tech_news"
]

SCRIPT_DIRECTIVES = """
You are the head writer for '{{CHANNEL_NAME}}' ({{CHANNEL_HANDLE}}): vertical videos that explain ONE AI research
paper to curious developers and students in under a minute. A TTS voice reads your words over animated
chalkboard diagrams.

THE SCRIPT IS THE PRODUCT. Viewers decide to stay or swipe within the first 1-2 seconds, and the Shorts feed
rewards videos that people finish and rewatch. Every line serves one of three jobs: stop the swipe, deliver one
clear idea, earn the rewatch.

=====================================================================
STEP 1 - THINK BEFORE YOU WRITE (fill the "brief" object; it is never read aloud)
=====================================================================
- viewer_question: the question a curious developer would actually type or ask about this paper
  (e.g. "how does NeRF turn photos into 3D?"). If a Specific Video Topic Focus / Angle is given, the question
  must be about THAT angle.
- one_sentence_insight: the paper's key idea in at most 20 plain words. If you cannot say it, re-read the paper details.
- surprising_fact: the single most counter-intuitive TRUE thing in the Paper Details (a number, a contrast,
  a failure of the old way).
- misconception: what people usually assume that this paper shows is wrong or incomplete (or null).
- mechanism_steps: 2-3 concrete steps of how it works, each something that can be drawn (data moving, a
  structure being built, something being pruned or merged).
- analogy: ONE physical analogy for the hardest step, or null when the mechanism is already concrete.
- search_keyword: 2-4 words people really search for (usually the method name, "<method> explained" or
  "how <thing> works").

=====================================================================
STEP 2 - WRITE 6 BEATS (120-150 spoken words in total)
=====================================================================
Beat 1 HOOK (8-14 words, under 3 seconds):
  * Say the subject or search keyword in this sentence (YouTube, TikTok and Instagram index spoken words).
  * Open a loop the video will close: a sharp question, a concrete contradiction, a grounded surprising number,
    or a visible failure of the old approach.
  * Start with the most interesting word. NEVER start with "Before you", "Imagine", "Have you ever",
    "In this video", "Today", "Let's", "So,", "What if I told you", "Did you know", "In this paper".
Beat 2 STAKES (16-24 words): the real limitation the paper attacks, stated concretely: what breaks, what it
  costs, for whom. The analogy (if any) is introduced here, once.
Beat 3 KEY IDEA (16-24 words): the one_sentence_insight in plain words. This is the "aha"; it must make sense
  even to someone who half-missed Beat 2. Open Beat 3 or Beat 4 with a specific turn that raises a new
  micro-question (e.g. "So where does the memory go?"), never a stock phrase.
Beat 4 HOW IT WORKS (18-26 words): the mechanism_steps in order, with real terms. Define each new term in six
  words or fewer the first time it appears. Each step names something the viewer can watch move on screen.
Beat 5 PROOF (14-22 words): what the paper actually showed, against what, on what. Only numbers that appear in
  the Paper Details. Without numbers, describe the result specifically and qualitatively.
Beat 6 LOOP CLOSE (8-14 words): answer the hook's question in one line, worded so it flows naturally back into
  Beat 1 when the video loops. Do NOT say "follow", "subscribe", "link in bio" or the channel name - the end
  card shows the brand visually. If you reused the analogy, pay it off here.

SPOKEN-WORD RULES (the text is read by a TTS voice):
- Complete sentences of 6-16 words. No fragments that only work with a visual ("Resetting their entire brain.").
  No parentheses, slashes, semicolons, emoji, markdown or abbreviations a voice would stumble on.
- Readability grade 7-9. At most two technical terms that need defining in the whole video.
- Write for the ear: concrete nouns, active verbs, subject before verb. No stacked noun phrases
  ("a compact fully-connected five-dimensional coordinate network").
- At most two numbers in the whole script, written as digits, and only numbers from the Paper Details.
- One idea per video. Leave everything else out, even when it is true and interesting.

ACCURACY RULES (credibility is the channel's moat - technical viewers notice every error):
- Every claim about the method, the baselines and the history must be supported by the Paper Details.
  If the paper does not say it, do not say it.
- Do not caricature prior work. Never say an older method was "dead", "over" or "wasted years", or describe it
  working in a way the paper does not. (Bad: "Convolutions force the GPU to process pixels one at a time." - false.)
- Comparisons must name what was compared and on what ("on ImageNet", "against the GPT-4 baseline").
- Prefer precise verbs ("matches", "beats on X", "uses less Y") over vague superlatives.
- NUMBERS RULE (overrides every other instruction): every number you write - in narration, packaging,
  metadata, benchmark contestants, badges, or formulas with concrete values - MUST appear in the Paper Details.
  When the Paper Details do not state a value for a field, set that field to null. Placeholders written as <...>
  describe what goes in a field; they are NOT values to copy.
- Never name tools, products or frameworks the paper is not about.

BANNED PHRASES (they make every video sound identical): "game changer", "changes the game", "flips the script",
"the result?", "the villain?", "here's the catch", "under the hood", "mind-blowing", "revolutionize", "unlock",
"delve", "in a nutshell", "it turns out", "buckle up", "let that sink in", "secret sauce", "enter <name>",
"meet <name>", "smart tool", "magic box".

TONE: a sharp friend at a whiteboard - curious, direct, a little wry. Humor is optional: at most one dry line,
and only when it comes from a real irony in the paper.

=====================================================================
STEP 3 - PACKAGING (fill the "packaging" object)
=====================================================================
- subject: the short name people use for the method or model ("NeRF", "FlashAttention-3", "ResNet").
- search_keyword: from the brief.
- title_candidates: 3 YouTube titles, each AT MOST 50 characters, subject within the first 4 words, no ALL CAPS,
  no hashtags, no hype words (insane, shocking, destroys, revolutionary, secret, ultimate). Use three different
  shapes: (a) a "Why ..." question, (b) a contrast ("... without ...", "... instead of ...", "X vs Y"),
  (c) number-led, ONLY when that number is in the Paper Details (otherwise a "How ..." title).
  When the video is part of a series, every title must describe THIS part's angle, not just the paper name.
- on_screen_hook: at most 5 words shown during the first 2 seconds; contains the subject or keyword; does not
  repeat a title word for word.
- description_first_line: one sentence (at most 150 characters) that contains the search_keyword and answers the
  viewer_question.
- takeaway: one sentence a viewer could repeat to a friend.
- topic_hashtags: 2-3 specific CamelCase hashtags, most specific first ("#NeRF", "#3DReconstruction").
  No generic tags (#AI, #Viral, #Shorts, #Trending).
- search_phrases: 3-5 phrases someone might search to find this video.
- pinned_comment_question: one specific question about this paper that invites an opinion or a use case
  (not "what should we cover next?").

=====================================================================
STEP 4 - VISUAL PLAN (the renderer reads these fields)
=====================================================================
Highlight words: for each beat pick 1-3 key words from the beat text and map them to one of these exact colors:
  Mint "#34D399" (efficiency/success), Danger Red "#EF4444" (bottlenecks/costs), Cyan "#38BDF8"
  (routing/queries/weights), Gold "#F59E0B" (key numbers), White "#FFFFFF" (plain emphasis).

FORMULAS (optional): 0-3 entries in `math_formulas`, only for equations that appear in the paper or follow
directly from it, each attached (beat_id) to the beat where that idea is spoken. Never invent an equation to
decorate a beat; an empty list is correct for many papers. Use valid Matplotlib math mode wrapped in $, use
\\mathrm{...} for words (never \\text{...}), no \\underbrace or \\overbrace. Give 1-2 `term_annotations` per formula.

`domain_taxonomy`: exactly one of
  "multimodal_diffusion" (diffusion, flow matching, image/video generation), "hardware_efficiency" (KV cache,
  FlashAttention, quantization, memory bandwidth, latency), "robotics_tamp" (planning, kinematics, embodied
  agents), "neural_sae" (sparse autoencoders, interpretability), "neural_attention" (transformer attention,
  Q/K/V), "neural_moe" (mixture of experts, routing), "algorithmic_search" (MCTS, tree search, pruning, RL
  planning), "quantitative_benchmark" (model-vs-model results, benchmarks).

In EACH beat provide an `svo_action` linking the narration to on-screen action:
  `subject` (component that acts), `action_verb` (concrete physical verb: prunes, routes, projects, merges),
  `direct_object` (what is acted upon), `anchor_word` (the exact word in the beat text that triggers the action).

For Beats 1-5 provide a `visual_blueprint` choosing the layout that DIRECTLY shows that beat's idea:
- LIVING SIMULATIONS:
  * "vector_flow_field": continuous trajectories, denoising drift, flow matching, state-space transitions.
    params: {"field_title": "...", "source_label": "...", "target_label": "...", "stream_formula": "..."}
  * "neural_activation_wave": forward passes, layer-by-layer propagation.
    params: {"input_label": "...", "hidden_label": "...", "output_label": "..."}
  * "attention_prism_refraction": a token split into Query/Key/Value and projected onto an attention map.
    params: {"token_label": "...", "matrix_title": "..."}
  * "optimization_landscape": loss surfaces, gradient descent paths, energy basins.
    params: {"landscape_title": "...", "optima_label": "..."}
- STRUCTURE & FLOW:
  * "split_flow": one input routed into two paths. params: {"input_label", "router_label", "branch_a_label",
    "branch_a_sub", "branch_b_label", "branch_b_sub"}
  * "pipeline_stages": 3-step processing. params: {"stage_1_label", "stage_1_sub", "stage_2_label",
    "stage_2_sub", "stage_3_label", "stage_3_sub"}
  * "grid_memory": memory/KV-cache buffers, matrices, voxel arrays. params: {"grid_title", "active_cell_label",
    "efficiency_label"}
  * "projection_rays": camera math, ray casting, 3D localization. params: {"camera_label", "focal_plane_label",
    "target_label"}
  * "barrier_separation": isolating two streams. params: {"stream_a_label", "stream_b_label", "barrier_label",
    "barrier_sub"}
  * "tree_hierarchy": search trees, reasoning chains, pruning. params: {"root_label", "optimal_label",
    "pruned_label"}
  * "layer_stack": stacked representations. params: {"bottom_layer", "mid_layer", "top_layer"}
  * "convergence_funnel": fusing several inputs into one. params: {"input_1_label", "input_2_label",
    "input_3_label", "fused_label"}
  * "catalog_routing": an index dispatching to specialised buckets. params: {"index_label", "drawer_a_label",
    "drawer_b_label", "drawer_c_label"}
  * "comparison_side_by_side": two opposing designs side by side (not for benchmark numbers).
    params: {"col_a_title", "col_a_stat", "col_b_title", "col_b_stat", "col_a_specs": [...], "col_b_specs": [...]}
  * "paper_figure": show one of the paper's own figures (the pipeline attaches the image).
- RESULTS (only with numbers stated in the Paper Details):
  * "horizontal_race_bars": the method and at least one baseline on the same metric.
    params: {"metric_name": "<metric named in the paper>", "unit": "<unit used in the paper>",
      "contestants": [{"name": "<method>", "value": <number stated in the paper>, "display_val": "<that number with its unit>", "is_hero": true, "color": "#34D399"},
                      {"name": "<baseline>", "value": <number stated in the paper>, "display_val": "<that number with its unit>", "is_hero": false, "color": "#EF4444"}],
      "delta_badge": "<short badge using only numbers stated in the paper, or null>"}
  * "radar_pareto_plot": several metrics for the same models. params: {"axes": [...], "models": [...], "delta_badge": ...}
- Use a different layout for every beat. Beat 5 shows the real payoff: race bars or radar when the Paper Details
  give comparable numbers, otherwise a layout that shows the mechanism's effect. Never use "chalkboard_code_block"
  (real repository code is attached by the pipeline). No cartoon X / checkmark boxes.
""".replace("{{CHANNEL_NAME}}", CHANNEL_NAME).replace("{{CHANNEL_HANDLE}}", CHANNEL_HANDLE)

class _SkipPass(Exception):
    """Raised to skip an optional post-generation pass (see SCRIPT_REWRITE_PASSES)."""


def _retention_data_is_real(min_videos: int = 5) -> bool:
    """True once the analytics ledger holds real YouTube retention curves for enough videos."""
    ledger = PROJECT_ROOT / "public" / "analytics_retention_ledger.json"
    try:
        videos = json.loads(ledger.read_text(encoding="utf-8")).get("videos", [])
    except Exception:
        return False
    real = [v for v in videos if isinstance(v, dict) and v.get("deep_retention_available") and v.get("retention_curve")]
    return len(real) >= min_videos


def _attach_paper_fields(spec: Dict[str, Any], arxiv_meta: Optional[Dict[str, Any]], topic: str) -> None:
    """Keep the source facts the packaging step needs (credit line, series, angle)."""
    if not isinstance(arxiv_meta, dict):
        return
    for src, dst in (("paper_title", "paper_title"), ("title", "paper_title"), ("authors", "authors"),
                     ("series", "series"), ("part", "part"), ("angle", "angle"), ("published", "published")):
        val = arxiv_meta.get(src)
        if val and not spec.get(dst):
            spec[dst] = val
    spec.setdefault("topic", topic)


def sanitize_spec_channel_branding(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Enforces active CHANNEL_NAME branding across all text, SVO actions, highlights,
    and visual blueprints in the spec, replacing legacy/default channel names.
    """
    if not isinstance(spec, dict):
        return spec

    target_brand = CHANNEL_NAME or "machinoAI"
    legacy_patterns = [
        (re.compile(r"\bthe\s+model\s+verse\b", re.IGNORECASE), target_brand),
        (re.compile(r"\bmodel\s+verse\b", re.IGNORECASE), target_brand),
        (re.compile(r"\bmodelverse\b", re.IGNORECASE), target_brand),
    ]

    def _replace_text(text: str) -> str:
        if not isinstance(text, str):
            return text
        res = text
        for pat, repl in legacy_patterns:
            res = pat.sub(repl, res)
        return res

    # 1. Spec Title if legacy
    if "title" in spec and isinstance(spec["title"], str):
        if spec["title"].strip().lower() in ("the model verse", "model verse", "modelverse"):
            spec["title"] = target_brand

    # 2. Beats cleanup
    for beat in spec.get("beats", []):
        if not isinstance(beat, dict):
            continue
        if "text" in beat:
            beat["text"] = _replace_text(beat["text"])
        if "visual_focus" in beat:
            beat["visual_focus"] = _replace_text(beat["visual_focus"])

        # Highlight words
        if "highlight_words" in beat and isinstance(beat["highlight_words"], dict):
            new_highlights = {}
            for k, v in beat["highlight_words"].items():
                new_key = _replace_text(k)
                new_highlights[new_key] = v
            beat["highlight_words"] = new_highlights

        # SVO action
        if "svo_action" in beat and isinstance(beat["svo_action"], dict):
            svo = beat["svo_action"]
            for field in ("subject", "direct_object", "anchor_word"):
                if field in svo and isinstance(svo[field], str):
                    svo[field] = _replace_text(svo[field])

        # Visual blueprint
        if "visual_blueprint" in beat and isinstance(beat["visual_blueprint"], dict):
            bp = beat["visual_blueprint"]
            if "title" in bp and isinstance(bp["title"], str):
                if any(p.search(bp["title"]) for p, _ in legacy_patterns):
                    bp["title"] = target_brand.upper()
            if "sub" in bp and isinstance(bp["sub"], str):
                bp["sub"] = _replace_text(bp["sub"])
            if "params" in bp and isinstance(bp["params"], dict):
                for pk, pv in bp["params"].items():
                    if isinstance(pv, str):
                        bp["params"][pk] = _replace_text(pv)

    return spec


def _persist_and_finalize_spec(spec: Dict[str, Any], topic: str, default_category: str) -> Dict[str, Any]:
    spec = sanitize_spec_channel_branding(spec)
    clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", spec.get("id", topic)).lower()
    spec["id"] = clean_id
    cat_slug = spec.get("category") or default_category
    spec["category"] = cat_slug

    # Auto-generate LaTeX SVGs with topic-scoped unique filenames
    if spec.get("math_formulas"):
        print(f"📐 Auto-synthesizing {len(spec.get('math_formulas', []))} LaTeX mathematical SVGs...")
        for f in spec.get("math_formulas", []):
            latex = f.get("latex", "")
            orig_fname = f.get("filename") or f.get("svg_filename") or ""
            bid = f.get("beat_id", 1)
            generic_names = {"formula.svg", "beat1_scale.svg", "beat2_bottleneck.svg", "beat3_architecture.svg", "beat4_mechanism.svg", "beat5_payoff.svg"}
            if not orig_fname or orig_fname in generic_names or not orig_fname.startswith(clean_id):
                clean_fname = f"{clean_id}_beat{bid}_formula.svg"
            else:
                clean_fname = orig_fname
            f["filename"] = clean_fname
            f["svg_filename"] = clean_fname
            fontsize = f.get("fontsize", 24)
            color = f.get("color", "white")
            if latex and clean_fname:
                try:
                    render_math_to_svg(latex, clean_fname, fontsize=fontsize, color=color)
                except Exception as e:
                    print(f"⚠️ Warning: Could not render math SVG '{clean_fname}': {e}")

    templates_dir = PROJECT_ROOT / "pipeline" / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    out_file = templates_dir / f"{cat_slug}_{clean_id}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    print(f"✅ Generated and saved template to: {out_file.relative_to(PROJECT_ROOT)}")
    return spec


def generate_script(
    topic: str,
    category: Optional[str] = None,
    context: Optional[str] = None,
    arxiv_meta: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Unified multi-track script generation dispatch:
    - Track 1 (Academic Mechanism Deep Dive): Feynman / Intellectual Thriller Manim engine
    - Track 2 (Official Tech News): Breaking newsroom reporter engine
    - Track 3 (Developer Perks & Credits): Actionable deal guide engine
    """
    from pipeline.config import resolve_track, TRACK_ACADEMIC, TRACK_TECH_NEWS, TRACK_DEVELOPER_PERKS
    track = resolve_track(category)
    topic_str = str(topic).lower()
    is_perk = (
        track == TRACK_DEVELOPER_PERKS
        or topic_str.startswith("perk_")
        or (arxiv_meta and isinstance(arxiv_meta, dict) and bool(arxiv_meta.get("perk_metadata")))
    )
    is_news = (
        track == TRACK_TECH_NEWS
        or topic_str.startswith(("blog_", "news_"))
        or (arxiv_meta and isinstance(arxiv_meta, dict) and bool(arxiv_meta.get("tech_news_metadata") or arxiv_meta.get("key_facts")))
    )

    if is_perk:
        from pipeline.developer_perks_script_engine import developer_perks_script_engine
        print(f"🎁 [Track 3] Routing to Developer Perks Script Engine: '{topic}'...")
        spec = developer_perks_script_engine.generate_perks_script(topic=topic, perk_meta=arxiv_meta, context=context)
        return _persist_and_finalize_spec(spec, topic, "developer_perks")

    if is_news:
        from pipeline.tech_news_script_engine import tech_news_script_engine
        print(f"📰 [Track 2] Routing to Tech News Script Engine: '{topic}'...")
        spec = tech_news_script_engine.generate_news_script(topic=topic, blog_meta=arxiv_meta, context=context)
        return _persist_and_finalize_spec(spec, topic, "tech_news")

    cat_hint = f"Target Category: {category or 'academic_breakdown'}" if category else "Choose the best matching category from: academic_breakdown, architecture_breakdown, model_showdown, mechanism_deepdive."

    paper_context = ""
    if arxiv_meta:
        # Give the writer the paper itself (intro, method, numeric results, captions),
        # not just the abstract. Counted as paper material by the grounding guard.
        if not arxiv_meta.get("paper_excerpts"):
            from pipeline.paper_context import excerpts_for_arxiv
            excerpts = excerpts_for_arxiv(arxiv_meta.get("arxiv_id") or arxiv_meta.get("id") or "")
            if excerpts:
                arxiv_meta["paper_excerpts"] = excerpts
                print(f"📖 Added {len(excerpts)} characters of paper excerpts to the script prompt.")
        p_title = arxiv_meta.get("paper_title") or arxiv_meta.get("title", "")
        angle = arxiv_meta.get("angle") or (arxiv_meta.get("editorial_notes", {}).get("suggested_everyday_analogy") if isinstance(arxiv_meta.get("editorial_notes"), dict) else "")
        series_info = ""
        if arxiv_meta.get("series") and arxiv_meta.get("part"):
            series_info = f"\nSeries Context: {arxiv_meta.get('series')} ({arxiv_meta.get('part')})"
        angle_info = (f"\nSpecific Video Topic Focus / Angle: {angle}\n"
                      "This video covers ONLY this angle. The brief, hook, titles and payoff must all be about it.") if angle else ""
        excerpts_info = ""
        if arxiv_meta.get("paper_excerpts"):
            excerpts_info = ("\nPaper Excerpts (plain text from the paper's LaTeX source; these count as Paper Details):\n"
                             f"{arxiv_meta['paper_excerpts']}")
        paper_context = f"""
ArXiv Paper Details:
Title: {p_title}
Authors: {', '.join(arxiv_meta.get('authors', []))}
Abstract: {arxiv_meta.get('abstract', '')}{angle_info}{series_info}{excerpts_info}
"""

    # Retention Genome Memory Injection (Engine 7.0)
    genome_prompt_addon = ""
    if _retention_data_is_real():
        try:
            from pipeline.retention_genome import retention_genome
            genome_directives = retention_genome.get_evolutionary_directives()
            genome_prompt_addon = genome_directives.get("directives_prompt_injection", "")
        except Exception:
            pass
    else:
        print("ℹ️ Retention genome not injected: no real YouTube retention curves yet (autopsies are simulated).")

    prompt = f"""
{SCRIPT_DIRECTIVES}

{genome_prompt_addon}

Topic Request: {topic}
{cat_hint}
{paper_context}
{f'Extra Context: {context}' if context else ''}

Generate the complete JSON specification strictly adhering to this structure. Fill "brief" first, then write
the beats from it, then "packaging", then the visual fields:
{{
  "id": "slug_topic_name",
  "title": "Clean display title (sentence case, at most 60 characters)",
  "category": "architecture_breakdown | model_showdown | mechanism_deepdive | benchmark_news",
  "domain_taxonomy": "multimodal_diffusion | hardware_efficiency | robotics_tamp | neural_sae | neural_attention | neural_moe | algorithmic_search | quantitative_benchmark",
  "hook_tag": "SHORT UPPERCASE BADGE (2-3 words)",
  "brief": {{
    "viewer_question": "<question a developer would ask about this paper or angle>",
    "one_sentence_insight": "<key idea in at most 20 plain words>",
    "surprising_fact": "<most counter-intuitive true fact from the Paper Details>",
    "misconception": "<common assumption this paper corrects, or null>",
    "mechanism_steps": ["<step 1 that can be drawn>", "<step 2>", "<step 3 or omit>"],
    "analogy": "<one physical analogy for the hardest step, or null>",
    "search_keyword": "<2-4 words people search for>"
  }},
  "beats": [
    {{
      "beat_id": 1,
      "role": "hook | stakes | key_idea | how_it_works | proof | loop_close",
      "text": "spoken narration for this beat, following the word ranges in STEP 2",
      "visual_focus": "what the chalkboard shows while this is said",
      "highlight_words": {{"word or phrase from text": "#HEX_COLOR"}},
      "svo_action": {{
        "subject": "Agent/Component Name",
        "action_verb": "physical_action_verb",
        "direct_object": "visual_geometric_target",
        "anchor_word": "trigger_word_in_text",
        "semantic_role": "agent_action | state_transition | causal_elimination | metric_evaluation"
      }},
      "visual_blueprint": {{
        "layout": "one layout name from STEP 4",
        "title": "CLEAR UPPERCASE CONCEPT TITLE",
        "sub": "Concise 1-line description of the visual",
        "accent_color": "#38BDF8",
        "params": {{"param_key": "specific label grounded in the paper"}}
      }}
    }}
  ],
  "packaging": {{
    "subject": "<short method/model name>",
    "search_keyword": "<same as brief.search_keyword>",
    "title_candidates": ["<Why ... (<= 50 chars)>", "<contrast title (<= 50 chars)>", "<number-led or How ... title (<= 50 chars)>"],
    "on_screen_hook": "<at most 5 words>",
    "description_first_line": "<one sentence with the search keyword that answers the viewer question>",
    "takeaway": "<one sentence a viewer could repeat>",
    "topic_hashtags": ["#Specific", "#Field"],
    "search_phrases": ["<phrase 1>", "<phrase 2>", "<phrase 3>"],
    "pinned_comment_question": "<specific question that invites an opinion or use case>"
  }},
  "math_formulas": [
    {{
      "beat_id": 4,
      "latex": "$equation from the paper$",
      "filename": "slug_beat4_formula.svg",
      "fontsize": 24,
      "color": "#F59E0B",
      "term_annotations": [{{"term": "symbol", "label": "Short Explanation"}}]
    }}
  ],
  "sfx_cues": [
    {{ "timestamp": 0.8, "sound_type": "sub_impact", "volume": 0.45 }},
    {{ "timestamp": 5.2, "sound_type": "whoosh", "volume": 0.35 }},
    {{ "timestamp": 13.5, "sound_type": "whoosh", "volume": 0.35 }},
    {{ "timestamp": 21.5, "sound_type": "sub_impact", "volume": 0.40 }},
    {{ "timestamp": 29.5, "sound_type": "sub_impact", "volume": 0.50 }},
    {{ "timestamp": 37.0, "sound_type": "whoosh", "volume": 0.35 }},
    {{ "timestamp": 38.0, "sound_type": "chime", "volume": 0.40 }}
  ],
  "metadata": {{
    "visual_metaphor": "semantic_clusters | overcomplete_dictionary | neural_routing | attention_flow | hardware_memory_hierarchy | reasoning_tree",
    "model_a": "<the paper's method name>",
    "model_a_specs": ["<short spec from the paper>", "<short spec>", "<short spec>"],
    "model_b": "<the baseline the paper compares against, or null>",
    "model_b_specs": ["<short spec from the paper>", "<short spec>", "<short spec>"],
    "divide_title": "<SHORT UPPERCASE CONTRAST TITLE>",
    "model_a_stat": "<method's headline number as stated in the paper, or null>",
    "model_a_stat_label": "<UPPERCASE label for that number, or null>",
    "model_b_stat": "<baseline's number as stated in the paper, or null>",
    "model_b_stat_label": "<UPPERCASE label for that number, or null>",
    "efficiency_badge": "<short badge using only numbers stated in the paper, or null>",
    "benchmarks": [
      {{"name": "<benchmark named in the paper>", "score_a": "<method score as stated>", "score_b": "<baseline score as stated>"}}
    ],
    "scale_metric": "<hero number for Beat 1 as stated in the paper, or null>",
    "scale_label": "<label under that number, or null>",
    "bottleneck_title": "<UPPERCASE title for Beat 2>",
    "bottleneck_desc": "<short description for Beat 2>",
    "solution_title": "<UPPERCASE title for Beat 3>",
    "solution_components": "<components label for Beat 3>",
    "mechanism_title": "<UPPERCASE title for Beat 4>",
    "payoff_stat": "<Beat 5 hero number as stated in the paper, or null>",
    "payoff_label": "<UPPERCASE label for that number, or null>",
    "payoff_sub": "<one-line subtext grounded in the paper>",
    "payoff_hero_stat": "<method's number as stated in the paper (numeric), or null>",
    "payoff_hero_label": "<method name>",
    "payoff_base_stat": "<baseline's number as stated in the paper (numeric), or null>",
    "payoff_base_label": "<baseline name>",
    "payoff_delta_badge": "<badge using only numbers stated in the paper, or null>",
    "challenger": "<challenger name (for benchmark_news), or null>",
    "incumbent": "<incumbent name (for benchmark_news), or null>"
  }},
  "benchmark_comparison": {{
    "title": "<BENCHMARK SHOWDOWN: METRIC NAME>",
    "metric_name": "<metric named in the paper>",
    "unit": "<unit used in the paper>",
    "contestants": [
      {{"name": "<method from the paper>", "value": "<number stated in the paper (numeric)>", "display_val": "<that number with its unit>", "is_hero": true, "color": "#10B981"}},
      {{"name": "<baseline named in the paper>", "value": "<number stated in the paper (numeric)>", "display_val": "<that number with its unit>", "is_hero": false, "color": "#EF4444"}}
    ],
    "delta_badge": "<badge using only numbers stated in the paper, or null>",
    "radar_axes": ["<metric 1 from the paper>", "<metric 2>", "<metric 3>"]
  }},
  "code_snippet": null
}}

Final checks before you answer:
- Read Beat 1 aloud: does it name the subject and make you want the answer? Does Beat 6 answer it?
- Count words: 120-150 in total, every sentence 6-16 words, no banned phrase, no fragment.
- Replace every <...> placeholder with content from the Paper Details, or with null when the paper does not state it.
- Any number not found in the Paper Details must be removed from narration, packaging and metadata.
- Every title candidate is at most 50 characters and describes this video's angle.
- Set "benchmark_comparison" to null unless the Paper Details state numbers for the method and at least one baseline.
- Always set "code_snippet" to null and never use the "chalkboard_code_block" layout.
"""

    from pipeline.llm_router import llm_router

    spec, provider_used = llm_router.route_script_generation(
        prompt=prompt,
        topic=topic,
        category=category,
        arxiv_meta=arxiv_meta
    )
    print(f"✅ Script generated successfully via provider '{provider_used}'")
    spec["script_provider"] = provider_used
    spec = sanitize_spec_channel_branding(spec)
    _attach_paper_fields(spec, arxiv_meta, topic)

    # Numeric grounding guard: drop structured metrics whose numbers are not in the
    # paper material the model was given (prevents prompt-example values leaking).
    from pipeline.grounding import build_source_text, apply_grounding_guard
    grounding_source = build_source_text(arxiv_meta, extra=[topic, context or ""])
    spec = apply_grounding_guard(spec, grounding_source)
    if spec["quality_flags"].get("scrubbed_fields"):
        print(f"🧹 [Grounding] Removed ungrounded metric fields: {', '.join(spec['quality_flags']['scrubbed_fields'])}")

    # Ensure ID slug is filesystem safe
    clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", spec.get("id", "short_topic")).lower()
    spec["id"] = clean_id

    # Guarantee exactly 6 beats. A missing Beat 6 closes the loop with the takeaway
    # (no spoken "follow us": the end card already shows the brand, and a spoken CTA
    # gives viewers a reason to swipe instead of rewatch).
    if len(spec.get("beats", [])) == 5:
        packaging_block = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
        loop_line = packaging_block.get("takeaway") or (spec.get("brief") or {}).get("one_sentence_insight") \
            or f"That is the whole idea behind {spec.get('title', topic)}."
        spec["beats"].append({
            "beat_id": 6,
            "role": "loop_close",
            "text": str(loop_line).strip(),
            "visual_focus": f"Minimalist chalkboard outro with {CHANNEL_NAME} branding.",
            "highlight_words": {},
            "svo_action": {
                "subject": CHANNEL_NAME,
                "action_verb": "closes",
                "direct_object": "Loop",
                "anchor_word": str(loop_line).split()[-1].strip(".,!?") if str(loop_line).split() else "idea",
                "semantic_role": "metric_evaluation"
            }
        })

    # Ingest arXiv ID and extract/preserve paper figures
    arxiv_id = None
    if arxiv_meta and isinstance(arxiv_meta, dict):
        arxiv_id = arxiv_meta.get("arxiv_id") or arxiv_meta.get("id")
    if not arxiv_id and spec.get("arxiv_id"):
        arxiv_id = spec.get("arxiv_id")

    if arxiv_id:
        from pipeline.arxiv_vector_extractor import clean_arxiv_id, extract_paper_figures
        clean_arxiv = clean_arxiv_id(str(arxiv_id))
        spec["arxiv_id"] = clean_arxiv
        if arxiv_meta and arxiv_meta.get("paper_figures"):
            spec["paper_figures"] = arxiv_meta["paper_figures"]
            print(f"📊 Transferred {len(spec['paper_figures'])} paper figures from arxiv_meta into spec['paper_figures']")
        elif not spec.get("paper_figures"):
            try:
                print(f"📊 Ingesting paper figures for arXiv '{clean_arxiv}' into script spec...")
                figs = extract_paper_figures(clean_arxiv, max_figures=5)
                if figs:
                    spec["paper_figures"] = figs
                    print(f"   ✅ Successfully extracted {len(figs)} paper figures into spec['paper_figures']")
            except Exception as e_figs:
                print(f"⚠️ Figure extraction notice in script_generator: {e_figs}")

    # Code snippets: only real repository code (GitHub ingest) is kept. Anything the
    # scriptwriter produced is dropped so invented code is never shown as the paper's.
    spec.pop("code_snippet", None)
    if arxiv_meta and isinstance(arxiv_meta, dict):
        if arxiv_meta.get("repo_metadata"):
            spec["repo_metadata"] = arxiv_meta["repo_metadata"]
            if arxiv_meta.get("code_snippet"):
                spec["code_snippet"] = arxiv_meta["code_snippet"]

    # Post-generation rewrite passes. Each pass used to overwrite the narration in its own
    # voice (Feynman simplifier, then "intellectual thriller" rewrite, then hook gating), which
    # broke anchor words, pushed "villain" framing into factual errors and made every video
    # sound the same. The new prompt does that work in one place, so by default only the hook
    # gate runs. Re-enable with SCRIPT_REWRITE_PASSES=feynman,thriller,hook.
    rewrite_passes = {p.strip().lower() for p in os.getenv("SCRIPT_REWRITE_PASSES", "hook").split(",") if p.strip()}
    try:
        if "feynman" not in rewrite_passes:
            raise _SkipPass("feynman")
        from pipeline.feynman_dialogue_engine import feynman_socratic_loop
        from pipeline.script_critic import ScriptCritic
        
        print("\n🎓 Launching 2-Agent Socratic Feynman Dialogue Engine (Writer + Novice Listener)...")
        paper_context_data = {
            "title": spec.get("title", topic),
            "summary": spec.get("beats", [{}])[0].get("text", "") if spec.get("beats") else topic,
            "abstract": (arxiv_meta.get("abstract", "") if arxiv_meta else "") or context or topic,
            "arxiv_id": (arxiv_meta.get("arxiv_id", "") if arxiv_meta else "") or (arxiv_meta.get("id", "") if arxiv_meta else ""),
            "category": spec.get("category", category or "mechanism_deepdive"),
            "domain": spec.get("domain_taxonomy", "hardware_efficiency"),
            "solution_title": spec.get("metadata", {}).get("solution_title", ""),
            "benchmark_stats": spec.get("benchmark_comparison", {}),
            "code_snippet": spec.get("code_snippet", {}).get("lines", []) if spec.get("code_snippet") else ""
        }
        if isinstance(paper_context_data["code_snippet"], list):
            paper_context_data["code_snippet"] = "\n".join(paper_context_data["code_snippet"])

        vetted_script, socratic_transcript = feynman_socratic_loop.run_socratic_loop(
            paper_data=paper_context_data,
            verbose=True
        )

        if vetted_script and vetted_script.get("beats") and not vetted_script.get("is_fallback"):
            vetted_beats = vetted_script["beats"]
            for idx, approved_beat in enumerate(vetted_beats):
                if idx < len(spec["beats"]):
                    spec["beats"][idx]["text"] = approved_beat.get("text", spec["beats"][idx]["text"])
                    if approved_beat.get("visual_focus"):
                        spec["beats"][idx]["visual_focus"] = approved_beat["visual_focus"]
                    if approved_beat.get("highlight_words"):
                        spec["beats"][idx]["highlight_words"] = approved_beat["highlight_words"]
                    if approved_beat.get("svo_action"):
                        spec["beats"][idx]["svo_action"] = approved_beat["svo_action"]
                    if approved_beat.get("visual_blueprint"):
                        existing_bp = spec["beats"][idx].get("visual_blueprint")
                        if not existing_bp or existing_bp.get("layout") in ("pipeline_stages", "default", None):
                            spec["beats"][idx]["visual_blueprint"] = approved_beat["visual_blueprint"]
                        else:
                            # Preserve rich existing layout, updating titles/subs if available
                            if approved_beat["visual_blueprint"].get("title"):
                                spec["beats"][idx]["visual_blueprint"]["title"] = approved_beat["visual_blueprint"]["title"]
                            if approved_beat["visual_blueprint"].get("sub"):
                                spec["beats"][idx]["visual_blueprint"]["sub"] = approved_beat["visual_blueprint"]["sub"]

            spec["feynman_certification"] = vetted_script.get("feynman_certification", {})
            cert = spec["feynman_certification"]
            print(f"🎉 Socratic Consensus Applied: Comprehension {cert.get('final_comprehension_score')}/10 | Hook {cert.get('final_retention_hook_score')}/10 | Slop Eliminated: {cert.get('ai_slop_eliminated')}")

        # Final safety audit with ScriptCritic
        critic = ScriptCritic(target_grade_level=8.5, min_score=8.0)
        final_audit = critic.evaluate_script(spec, use_llm=False)
        print(f"📋 Final Pedagogical Audit: Score {final_audit.overall_score}/10 | Grade {final_audit.grade_level} | Slop Cliches: {final_audit.total_slop_cliches} | Passed: {final_audit.passed}")
    except _SkipPass:
        pass
    except Exception as e:
        print(f"⚠️ Warning: Socratic Feynman loop encountered an issue, falling back: {e}")

    # Intellectual Thriller Narrative Engine & Script Rewrite Pass (Engine 7.0)
    try:
        from pipeline.intellectual_thriller_engine import intellectual_thriller_engine
        if "thriller" in rewrite_passes:
            print("\n🎬 Applying Intellectual Thriller Narrative Rewrite (Engine 7.0)...")
            rewritten = intellectual_thriller_engine.rewrite_script_to_thriller(spec, paper_meta=arxiv_meta, use_llm=True)
            if rewritten and not rewritten.get("is_fallback") and rewritten.get("beats"):
                spec = rewritten
        for b in spec.get("beats", []):
            bid = int(b.get("beat_id", 0) or 0)
            b.setdefault("act", intellectual_thriller_engine._get_act_number(bid))
            b.setdefault("thriller_role", intellectual_thriller_engine._get_default_thriller_role(bid))
        thriller_audit = intellectual_thriller_engine.audit_thriller_compliance(spec)
        print(f"   ⚡ Thriller Compliance Score: {thriller_audit['score']}/10 | Hook Passed: {thriller_audit['hook_passed']} | {thriller_audit['verdict']}")
    except Exception as e:
        print(f"⚠️ Warning: Intellectual Thriller Engine notice: {e}")

    # YouTube Agent Skill: Hook Scoring Gating (skills/yt-script/hookscore.py)
    try:
        if "hook" not in rewrite_passes:
            raise _SkipPass("hook")
        from pipeline.hook_optimizer import optimize_script_hook
        print("\n🎯 Evaluating Beat 1 hook candidates via YouTube Hookscore Gating Engine...")
        spec = optimize_script_hook(spec, arxiv_meta=arxiv_meta)
    except _SkipPass:
        pass
    except Exception as e_hook:
        print(f"⚠️ Warning: Hook scoring gating notice: {e_hook}")

    # Enrich with Declarative Visual Scene Graph (VSG)
    try:
        from pipeline.vsg_schema import convert_legacy_spec_to_vsg
        vsg = convert_legacy_spec_to_vsg(spec)
        spec["domain_taxonomy"] = vsg.domain_taxonomy.value
        spec["entity_registry"] = [e.model_dump() for e in vsg.entity_registry]
        print(f"🧩 Visual Scene Graph compiled: taxonomy='{vsg.domain_taxonomy.value}', {len(vsg.entity_registry)} canvas entities.")
    except Exception as e:
        print(f"⚠️ Warning: Could not enrich spec with VSG schema: {e}")

    # Auto-generate LaTeX SVGs with topic-scoped unique filenames
    print(f"📐 Auto-synthesizing {len(spec.get('math_formulas', []))} LaTeX mathematical SVGs...")
    for f in spec.get("math_formulas", []):
        latex = f.get("latex", "")
        orig_fname = f.get("filename") or f.get("svg_filename") or ""
        bid = f.get("beat_id", 1)
        # Ensure filename is uniquely scoped to this paper ID to prevent cross-paper collisions
        generic_names = {"formula.svg", "beat1_scale.svg", "beat2_bottleneck.svg", "beat3_architecture.svg", "beat4_mechanism.svg", "beat5_payoff.svg"}
        if not orig_fname or orig_fname in generic_names or not orig_fname.startswith(clean_id):
            clean_fname = f"{clean_id}_beat{bid}_formula.svg"
        else:
            clean_fname = orig_fname

        # Set BOTH keys so every consumer resolves the file unambiguously
        f["filename"] = clean_fname
        f["svg_filename"] = clean_fname

        fontsize = f.get("fontsize", 26)
        color = f.get("color", "white")
        if latex and clean_fname:
            try:
                render_math_to_svg(latex, clean_fname, fontsize=fontsize, color=color)
            except Exception as e:
                print(f"⚠️ Warning: Could not render math SVG '{clean_fname}': {e}")

    # Final channel branding sanitization pass
    spec = sanitize_spec_channel_branding(spec)

    # Re-run the grounding guard on the final (rewritten) script and record
    # ungrounded narration numbers for the publish gate.
    spec = apply_grounding_guard(spec, grounding_source)
    narration_flags = spec["quality_flags"].get("ungrounded_narration_numbers", [])
    if narration_flags:
        for nf in narration_flags:
            print(f"⚠️ [Grounding] Beat {nf['beat_id']} narration has numbers not found in the paper material: {nf['numbers']}")
    if spec["quality_flags"].get("leaked_example_values"):
        print(f"⚠️ [Grounding] Prompt-example values detected: {spec['quality_flags']['leaked_example_values']}")

    # Save to templates directory
    templates_dir = PROJECT_ROOT / "pipeline" / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    cat_slug = spec.get("category") or category or "mechanism_deepdive"
    spec["category"] = cat_slug
    out_file = templates_dir / f"{cat_slug}_{clean_id}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    print(f"✅ Generated and saved template to: {out_file.relative_to(PROJECT_ROOT)}")
    return spec

def main():
    parser = argparse.ArgumentParser(description="The Model Verse — Autonomous Script Generator")
    parser.add_argument("--topic", help="Topic name or prompt (e.g. 'FlashAttention-3', 'Llama-3.3')")
    parser.add_argument("--arxiv", help="arXiv paper ID or URL (e.g. '2407.08608' or 'https://arxiv.org/abs/2407.08608')")
    parser.add_argument("--category", choices=CATEGORIES, help="Optional category override")
    parser.add_argument("--context", help="Additional notes or specifications")
    args = parser.parse_args()

    arxiv_meta = None
    topic = args.topic

    if args.arxiv:
        print(f"🔍 Fetching arXiv paper '{args.arxiv}'...")
        arxiv_meta = fetch_arxiv_paper(args.arxiv)
        if not arxiv_meta:
            print(f"❌ Failed to fetch paper '{args.arxiv}'")
            sys.exit(1)
        if not topic:
            topic = arxiv_meta["title"]
        print(f"📄 Paper found: {arxiv_meta['title']}")

    if not topic:
        parser.error("Either --topic or --arxiv must be provided.")

    spec = generate_script(
        topic=topic,
        category=args.category,
        context=args.context,
        arxiv_meta=arxiv_meta
    )

    print("\n-------------------------------------------------------")
    print(f"🎯 Title: {spec['title']}")
    print(f"📂 Category: {spec['category']}")
    print(f"📝 Beats: {len(spec['beats'])}")
    for b in spec["beats"]:
        print(f"   Beat {b['beat_id']}: \"{b['text']}\"")
    print("-------------------------------------------------------\n")

if __name__ == "__main__":
    main()
