"""
The Model Verse — Autonomous End-to-End Short Video Producer
Executes full-pipeline video generation from a single topic name, model profile, or arXiv URL:
  1. Ingests topic or arXiv metadata
  2. Generates 6-beat narrative script via Gemini 2.5 Flash
  3. Auto-synthesizes Computer Modern LaTeX vector SVGs
  4. Synthesizes Pocket TTS neural audio narration + procedural SFX
  5. Renders 3Blue1Brown chalkboard Manim scene with kinetic captions
  6. Muxes broadcast MP4 with FFmpeg and extracts verification keyframes
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from pipeline.config import (
    OUTPUT_DIR, FFMPEG_BIN, DEFAULT_VOICE,
    resolve_track, TRACK_ACADEMIC, TRACK_METADATA,
    select_production_voice
)
from pipeline.arxiv_fetcher import fetch_arxiv_paper
from pipeline.script_generator import generate_script
from pipeline.audio_synthesizer import synthesize_audio_for_spec
from pipeline.run_pipeline import render_scene, mux_final_short, extract_frames, CATEGORY_SCENE_MAP

def auto_produce(
    topic: str = None,
    arxiv: str = None,
    category: str = None,
    voice: str = None,
    speed: float = None,
    quality: str = "-qm",
    skip_script: bool = False,
    template: str = None,
    publish: bool = False,
    privacy: str = "unlisted",
    dry_run_publish: bool = False,
    enable_music: bool = True,
    legacy_engine: bool = False,
    paper_meta: Optional[Dict[str, Any]] = None,
    provider: Optional[str] = None,
    language: Optional[str] = None,
    skip_repair: bool = False,
    publish_instagram: bool = False,
    publish_x: bool = False,
    publish_linkedin: bool = False
) -> str:


    if language in ("both", "all", "dual"):
        print("\n=======================================================")
        print("🌐 DUAL-LANGUAGE PRODUCTION ENGINE: ENGLISH + HINDI")
        print("=======================================================\n")
        print("▶️ [1/2] Producing English Short (ElevenLabs / Eric)...")
        res_en = auto_produce(
            topic=topic,
            arxiv=arxiv,
            category=category,
            voice=voice,
            speed=speed,
            quality=quality,
            skip_script=skip_script,
            template=template,
            publish=publish,
            privacy=privacy,
            dry_run_publish=dry_run_publish,
            enable_music=enable_music,
            legacy_engine=legacy_engine,
            paper_meta=paper_meta,
            provider="elevenlabs",
            language="en",
            skip_repair=skip_repair,
            publish_instagram=publish_instagram,
            publish_x=publish_x,
            publish_linkedin=publish_linkedin
        )
        # Locate the template generated or used by the English pass
        hi_template = template
        if not hi_template and res_en:
            p_stem = Path(res_en).stem
            for cand in sorted(templates_dir.glob("*.json"), key=os.path.getmtime, reverse=True):
                c_stem = cand.stem
                cand_id = c_stem.replace("architecture_breakdown_", "").replace("mechanism_deepdive_", "").replace("model_showdown_", "").replace("benchmark_news_", "")
                if cand_id and cand_id in p_stem:
                    hi_template = str(cand)
                    print(f"📄 Reusing English visual blueprint template for Hindi pass: {cand.name}")
                    break

        print("\n▶️ [2/2] Producing Hindi Short (Sarvam AI / Shubh)...")
        res_hi = auto_produce(
            topic=topic,
            arxiv=arxiv,
            category=category,
            voice=None,
            speed=speed,
            quality=quality,
            skip_script=skip_script,
            template=hi_template,
            publish=publish,
            privacy=privacy,
            dry_run_publish=dry_run_publish,
            enable_music=enable_music,
            legacy_engine=legacy_engine,
            paper_meta=paper_meta,
            provider="sarvam",
            language="hi",
            skip_repair=skip_repair,
            publish_instagram=publish_instagram,
            publish_x=publish_x,
            publish_linkedin=publish_linkedin
        )


        print("\n🎉 Both English and Hindi videos produced and processed successfully!")
        return json.dumps({"en": res_en, "hi": res_hi})

    print("\n=======================================================")
    print("🚀 THE MODEL VERSE — AUTONOMOUS SHORT VIDEO PRODUCER")
    print("=======================================================\n")

    if speed is None:
        try:
            from pipeline.analytics_feedback import get_recommended_pacing
            speed = get_recommended_pacing().get("tts_speed", 1.12)
            print(f"⚡ Dynamic Audience Retention Pacing Applied: {speed}x speech delivery")
        except Exception:
            speed = 1.10

    templates_dir = PROJECT_ROOT / "pipeline" / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)

    template_path = None
    spec = None

    if template:
        template_path = Path(template).resolve()
        if template_path.exists():
            with open(template_path, "r", encoding="utf-8") as f:
                spec = json.load(f)
            topic = spec.get("title", topic or "Untitled")
            print(f"📄 Loaded specified template: {template_path.name}")
        else:
            raise FileNotFoundError(f"Specified template not found: {template}")

    arxiv_meta = paper_meta
    if not arxiv_meta and arxiv and not spec:
        clean_arxiv_str = str(arxiv).strip()
        if clean_arxiv_str.startswith("perk_") or category in ("developer_perks", "startup_credits", "perks"):
            from pipeline.tech_perks_fetcher import tech_perks_fetcher
            perk_rec = tech_perks_fetcher.get_verified_perk(clean_arxiv_str)
            if perk_rec:
                arxiv_meta = perk_rec.to_candidate_spec()
        elif clean_arxiv_str.startswith(("blog_", "news_")) or category in ("tech_news", "official_blogs", "blogs", "news"):
            from pipeline.official_blogs_fetcher import official_blogs_fetcher
            blog_rec = official_blogs_fetcher.get_blog(clean_arxiv_str) or official_blogs_fetcher.find_blog(clean_arxiv_str)
            if blog_rec:
                arxiv_meta = blog_rec.to_candidate_spec()

        if not arxiv_meta:
            print(f"🔍 Step 1: Ingesting arXiv paper '{arxiv}'...")
            arxiv_meta = fetch_arxiv_paper(arxiv)
            if not arxiv_meta:
                raise RuntimeError(f"Could not retrieve paper metadata for '{arxiv}'")
        if not topic:
            topic = arxiv_meta.get("title", "Untitled")
        print(f"📄 Ingested: {topic}")
    elif arxiv_meta and not topic:
        topic = arxiv_meta.get("title", "Untitled")
        print(f"📄 Using provided metadata: {topic}")

    if not topic and not spec:
        raise ValueError("Either topic, arxiv, or template must be provided.")

    if skip_script and not spec:
        # Search for existing template
        query_words = [w.lower().strip(":-_.,") for w in topic.split() if len(w) >= 4]
        for p in sorted(templates_dir.glob("*.json")):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
                d_id = d.get("id", "").lower()
                p_name = p.stem.lower()
                topic_lower = topic.lower()
                if (topic_lower in d_id or d_id in topic_lower or 
                    topic_lower in p_name or p_name in topic_lower or
                    any(w in d_id or w in p_name for w in query_words)):
                    spec = d
                    template_path = p
                    print(f"📄 Loaded existing template: {p.name}")
                    break
        if not spec:
            print("⚠️ Existing template not found. Generating fresh script...")

    if not spec:
        print(f"🧠 Step 2: Generating brand-new script directly from paper for '{topic}'...")
        spec = generate_script(
            topic=topic,
            category=category,
            arxiv_meta=arxiv_meta,
            context=(
                json.dumps(arxiv_meta.get("format_profile"), sort_keys=True)
                if arxiv_meta and arxiv_meta.get("format_profile")
                else None
            )
        )
        template_path = templates_dir / f"{spec['category']}_{spec['id']}.json"

    # Step 2.3: Extract native arXiv chalkboard-recolored vector figures (skip GitHub code repositories and perks)
    arxiv_id_to_fetch = spec.get("arxiv_id") or arxiv or (arxiv_meta.get("id") if arxiv_meta else None)
    if (arxiv_id_to_fetch and 
        not str(arxiv_id_to_fetch).startswith("gh_") and 
        not str(arxiv_id_to_fetch).startswith("perk_") and 
        not spec.get("paper_figures")):
        spec["arxiv_id"] = arxiv_id_to_fetch
        try:
            from pipeline.arxiv_vector_extractor import extract_vector_figures
            print(f"\n📊 Step 2.3: Extracting native vector figures from arXiv '{arxiv_id_to_fetch}'...")
            figs = extract_vector_figures(arxiv_id_to_fetch, max_figures=3)
            if figs:
                spec["paper_figures"] = figs
                print(f"   ✅ Extracted {len(figs)} chalkboard-recolored vector diagrams from publication!")
        except Exception as e:
            print(f"   ℹ️ arXiv figure extraction notice: {e}")

    # Ensure code kernel or perk metadata from metadata is preserved in spec for Manim director
    if arxiv_meta and isinstance(arxiv_meta, dict) and arxiv_meta.get("code_snippet"):
        if not spec.get("code_snippet") or arxiv_meta.get("repo_metadata"):
            spec["code_snippet"] = arxiv_meta["code_snippet"]
    if arxiv_meta and isinstance(arxiv_meta, dict) and arxiv_meta.get("repo_metadata"):
        spec["repo_metadata"] = arxiv_meta["repo_metadata"]
    if arxiv_meta and isinstance(arxiv_meta, dict) and arxiv_meta.get("perk_metadata"):
        spec["perk_metadata"] = arxiv_meta["perk_metadata"]
    if arxiv_meta and isinstance(arxiv_meta, dict) and arxiv_meta.get("format_profile"):
        spec["content_format"] = arxiv_meta.get("content_format")
        spec["format_profile"] = arxiv_meta["format_profile"]

    # Step 2.4: Localize script into Hindi/Hinglish if requested
    if language in ("hi", "hindi") and spec.get("language") != "hi":
        from pipeline.hindi_localizer import localize_spec_to_hindi
        print(f"\n🇮🇳 Step 2.4: Localizing script into Conversational Hindi/Hinglish...")
        spec = localize_spec_to_hindi(spec)
        template_path = templates_dir / f"{spec['category']}_{spec['id']}.json"
        with open(template_path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)

    # Step 2.5: Script Pedagogy & Comprehensibility Audit
    print(f"\n🎙️ Step 2.5: Running Script Pedagogy & Comprehensibility Audit...")
    from pipeline.script_critic import ScriptCritic
    script_critic = ScriptCritic()
    script_report = script_critic.evaluate_script(spec, use_llm=False)
    print(f"   📊 Pedagogical Score: {script_report.overall_score}/10 | Audience Level: Grade {script_report.grade_level} | Reading Ease: {script_report.reading_ease}/100")
    print(f"   💡 Everyday Analogies Found: {script_report.total_analogies} | Heavy Academic Jargon: {script_report.total_critical_jargon}")
    if not script_report.passed:
        print(f"   ⚠️ Script Warning: {script_report.summary_verdict}")
    else:
        print(f"   ✅ Script Quality Gate Passed: Conversational, accessible, and grounded in everyday examples.")

    # Step 2.8: Script-Driven Visual Storyboard Synthesis
    print(f"\n🎨 Step 2.8: Designing bespoke script-driven visual storyboard...")
    try:
        from pipeline.visual_director import VisualDirector
        visual_director = VisualDirector()
        spec = visual_director.prepare_storyboard_for_spec(spec)
        with open(template_path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
    except Exception as e:
        print(f"⚠️ Visual Director bypassed: {e}")

    # Resolve target scene track before visual synthesis dispatch
    resolved_category = spec.get("category", category or "academic_breakdown")
    track = resolve_track(resolved_category)
    track_meta = TRACK_METADATA[track]

    # Step 2.9: Autonomous Bespoke Manim Visual Synthesis (Visual Engine 6.0 for Academic Papers)
    # Generated Manim snippets are experimental and must not silently replace
    # validated visual blueprints in production renders. Opt in explicitly
    # when experimenting with the bespoke synthesizer.
    bespoke_visuals_enabled = os.getenv("ENABLE_BESPOKE_VISUALS", "true").lower() in {"1", "true", "yes"}
    if track == TRACK_ACADEMIC and bespoke_visuals_enabled:
        print(f"\n🔬 Step 2.9: Synthesizing bespoke 3b1b Manim visual modules on the fly...")
        try:
            from pipeline.bespoke_visual_synthesizer import bespoke_synthesizer
            for idx, beat in enumerate(spec.get("beats", [])):
                b_id = beat.get("beat_id", idx + 1)
                # Prioritize authentic arXiv figures for Beat 3 if available
                if b_id == 3 and spec.get("paper_figures"):
                    continue
                bespoke_synthesizer.synthesize_visual_for_beat(spec, beat, b_id)
        except Exception as e:
            print(f"⚠️ Bespoke visual synthesis notice: {e}")
    elif track == TRACK_ACADEMIC:
        print("\n🔬 Step 2.9: Bespoke visual synthesis disabled; using validated blueprint compositions.")

    if not legacy_engine:
        scene_file = track_meta["scene_file"]
        scene_class = track_meta["scene_class"]
        engine_label = f"{track_meta['display_name']} ({track_meta['badge']})"
    else:
        scene_info = CATEGORY_SCENE_MAP.get(resolved_category, CATEGORY_SCENE_MAP["mechanism_deepdive"])
        scene_file = scene_info["file"]
        scene_class = scene_info["class"]
        engine_label = f"Legacy Template ({scene_class})"

    print(f"\n🎯 Title: {spec['title']}")
    print(f"📂 Category: {resolved_category.upper()}")
    print(f"🧩 Engine: {engine_label}")
    resolved_lang = language or spec.get("language") or "en"
    resolved_prov = provider or spec.get("tts_provider") or os.environ.get("TTS_PROVIDER") or "elevenlabs"
    if resolved_prov == "auto":
        resolved_prov = "sarvam" if resolved_lang in ("hi", "hindi") else "elevenlabs"
    resolved_voice = select_production_voice(voice or spec.get("voice"), provider=resolved_prov)
    print(f"🎙️ Narration: {resolved_prov.upper()} ({resolved_lang}, {resolved_voice or 'default'}) at {speed}x speed")

    # Step 3: Synthesize Audio & Procedural SFX
    print("\n🎙️ Step 3: Synthesizing neural audio narration, procedural SFX, and ambient soundtrack...")
    audio_results = synthesize_audio_for_spec(
        spec,
        voice=resolved_voice,
        speed=speed,
        enable_music=enable_music,
        provider=resolved_prov,
        language=resolved_lang
    )
    master_audio = audio_results["master_audio"]
    audio_duration = audio_results.get("total_duration", 40.0)
    timing_data = audio_results.get("timing_data", [])
    if not master_audio or not Path(master_audio).exists() or audio_duration <= 0:
        raise RuntimeError("Audio synthesis did not produce a valid master audio artifact.")

    # Enrich spec with millisecond-exact beat durations & acoustic word timings
    for b in spec.get("beats", []):
        for td in timing_data:
            if td["beat_id"] == b.get("beat_id"):
                b["audio_duration"] = td["duration"]
                b["slot_duration"] = td["slot_duration"]
                b["start"] = td["start"]
                b["end"] = td["end"]
                b["word_timings"] = td.get("word_timings", [])

    # Persist the timing-enriched spec so Manim uses exact timestamps
    with open(template_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    # Step 4: Render 3Blue1Brown Blackboard Manim Scene
    print(f"\n🎬 Step 4: Rendering 3b1b Manim blackboard scene ({quality}) via {engine_label}...")
    raw_video = render_scene(
        scene_file=scene_file,
        scene_class=scene_class,
        quality=quality,
        spec_path=str(template_path)
    )

    # Step 5: Mux Final Broadcast Short
    print("\n🚀 Step 5: Muxing broadcast MP4 with synchronized kinetic captions...")
    final_output = str(PROJECT_ROOT / f"final_{spec['id']}_{resolved_category}.mp4")
    mux_final_short(raw_video, master_audio, final_output)
    try:
        from pipeline.visual_director import record_visual_history
        record_visual_history(spec)  # lets the next videos avoid repeating these layouts
    except Exception as e_hist:
        print(f"⚠️ Visual history notice: {e_hist}")

    # Step 6: Extract Inspection Keyframes & Generate High-CTR Poster
    print("\n📸 Step 6: Extracting inspection keyframes and generating high-CTR poster...")
    frames_dir = str(PROJECT_ROOT / f"frames_{spec['id']}")
    extract_frames(final_output, frames_dir, category=resolved_category, spec=spec)

    from pipeline.thumbnail_generator import thumbnail_generator
    from scripts.generate_thumbnail import find_best_keyframe
    best_kf = find_best_keyframe(spec['id'])
    poster_path = thumbnail_generator.generate(spec=spec, base_keyframe_path=best_kf)
    print(f"🖼️ High-CTR YouTube Shorts Poster: {poster_path}")

    # Step 6.5: Closed-Loop VLM Critic Quality Audit & Self-Healing Loop (Phase 6)
    print("\n🧐 Step 6.5: Auditing visual quality & 3b1b compliance via Gemini Vision VLM Critic...")
    audit_report = None
    try:
        from pipeline.vlm_critic import vlm_critic
        from pipeline.fast_beat_renderer import render_beat_keyframe, DRAFT_CACHE_DIR
        import shutil

        audit_report = vlm_critic.audit_batch_keyframes(frames_dir, spec)
        avg_score = audit_report.get('average_score', 0.0)
        print(f"   📊 Initial VLM Quality Score: {avg_score:.2f}/10.0")

        # Self-Healing Loop if score < 8.5 (and not skip_repair).
        # Only worth running when a vision model actually scored the frames: heuristic
        # placeholder scores never change, so "repairs" would just shift the layout blindly
        # and re-render every beat for nothing.
        vision_verified = audit_report.get("vision_verified", True)
        if not vision_verified:
            print("   ℹ️ No vision model inspected the keyframes (Gemini/Ollama unavailable); "
                  "skipping layout self-healing.")
        needs_repair = (
            (not audit_report.get("passed_quality_gate", True))
            and (not skip_repair)
            and vision_verified
        )
        repair_iteration = 0
        max_repair_iterations = 2
        patches_applied = False

        if skip_repair:
            print("   ℹ️ VLM Critic self-healing bypassed (--skip-repair specified).")

        while needs_repair and repair_iteration < max_repair_iterations:
            repair_iteration += 1
            print(f"\n🔧 [Phase 6 Auto-Repair] Entering Self-Healing Loop (Iteration {repair_iteration}/{max_repair_iterations})...")

            # Clear draft video cache so new patches are rendered fresh
            if DRAFT_CACHE_DIR.exists():
                for stale in DRAFT_CACHE_DIR.glob("draft_*.mp4"):
                    try:
                        stale.unlink()
                    except Exception:
                        pass

            beat_evals = audit_report.get("beat_evaluations", [])
            iteration_patched = False

            for b_eval in beat_evals:
                b_id = b_eval.get("beat_id", 1)
                b_score = b_eval.get("overall_score", 0.0)
                suggested_patches = b_eval.get("suggested_patches", [])

                # Skip beats that already pass the threshold
                if b_score >= 8.5:
                    continue

                if not suggested_patches:
                    continue

                print(f"   🎯 Auto-repairing Beat {b_id} (Score: {b_score:.1f}/10, Patches: {len(suggested_patches)})...")
                if "layout_overrides" not in spec:
                    spec["layout_overrides"] = {}
                if str(b_id) not in spec["layout_overrides"]:
                    spec["layout_overrides"][str(b_id)] = {}

                # Save checkpoint for rollback
                prev_overrides = json.loads(json.dumps(spec["layout_overrides"][str(b_id)]))

                # Apply proposed patches — merge by entity_id (accumulate dx/dy additively)
                for patch in suggested_patches:
                    ent_id = patch.get("entity_id", "hero_visual")
                    dx = float(patch.get("dx", 0.0))
                    dy = float(patch.get("dy", 0.0))
                    scale_m = float(patch.get("scale_multiplier", 1.0))
                    existing = spec["layout_overrides"][str(b_id)].get(ent_id, {"dx": 0.0, "dy": 0.0, "scale_multiplier": 1.0})
                    spec["layout_overrides"][str(b_id)][ent_id] = {
                        "dx": round(existing.get("dx", 0.0) + dx, 3),
                        "dy": round(existing.get("dy", 0.0) + dy, 3),
                        "scale_multiplier": round(existing.get("scale_multiplier", 1.0) * scale_m, 3)
                    }
                    print(f"      Applied patch to '{ent_id}': dx={dx:+.2f}, dy={dy:+.2f}, scale={scale_m:.2f}")

                # Re-render keyframe for this beat with patched layout
                target_png = Path(frames_dir) / f"{b_id:02d}_beat_{b_id}_repaired.png"
                rendered_kf = render_beat_keyframe(
                    spec=spec,
                    beat_id=b_id,
                    output_png_path=str(target_png),
                    layout_patches=spec["layout_overrides"].get(str(b_id), {})
                )

                if rendered_kf and Path(rendered_kf).exists():
                    re_eval = vlm_critic.audit_keyframe(rendered_kf, spec, beat_id=b_id)
                    new_score = re_eval.get("overall_score", 0.0)
                    print(f"      Re-audit score: {new_score:.1f}/10 (Previous: {b_score:.1f}/10)")

                    # Monotonic acceptance: accept only if score improves or holds
                    if new_score >= b_score:
                        print(f"      ✅ Patch accepted (+{new_score - b_score:.1f} score gain)!")
                        iteration_patched = True
                        patches_applied = True
                        try:
                            canonical_frame = Path(frames_dir) / f"beat_{b_id:02d}.png"
                            shutil.copy2(str(target_png), str(canonical_frame))
                        except Exception:
                            pass
                    else:
                        print(f"      ↩️ Score regressed ({new_score:.1f} < {b_score:.1f}). Rolling back Beat {b_id}.")
                        spec["layout_overrides"][str(b_id)] = prev_overrides
                else:
                    print(f"      ⚠️ Keyframe render failed for Beat {b_id}. Rolling back.")
                    spec["layout_overrides"][str(b_id)] = prev_overrides

            if iteration_patched:
                # Persist spec with accepted patches
                with open(template_path, "w", encoding="utf-8") as f:
                    json.dump(spec, f, indent=2)
                # Re-audit against the freshly-patched keyframes in frames_dir
                audit_report = vlm_critic.audit_batch_keyframes(frames_dir, spec)
                needs_repair = not audit_report.get("passed_quality_gate", True)
                avg_after = audit_report.get('average_score', 0.0)
                print(f"   📊 Post-Repair VLM Quality Score: {avg_after:.2f}/10.0")
            else:
                print("   ℹ️ No patches accepted this iteration — stopping repair loop.")
                break

        if patches_applied:
            print("\n🔄 Re-rendering final master scene with accepted layout patches...")
            raw_video = render_scene(
                scene_file=scene_file,
                scene_class=scene_class,
                quality=quality,
                spec_path=str(template_path)
            )
            mux_final_short(raw_video, master_audio, final_output)
            extract_frames(final_output, frames_dir, category=resolved_category, spec=spec)
            print("   ✅ Master render and keyframes updated with patched layout.")

        production_publish = publish or publish_instagram or publish_x or publish_linkedin
        vision_verified = audit_report.get("vision_verified", True)
        explicit_require = os.getenv("REQUIRE_VLM_QA")
        if explicit_require is not None:
            require_vlm_qa = explicit_require.lower() in {"1", "true", "yes"}
        else:
            # Default: block only when a real vision model looked at the frames and failed
            # them. When no vision model was reachable, the publish gate decides instead
            # (PUBLISH_GATE_REQUIRE_VLM: warn and publish, or hold as private).
            require_vlm_qa = production_publish and vision_verified

        if audit_report.get("passed_quality_gate"):
            print("   ✅ VLM Critic Quality Gate: PASSED (Broadcast Quality)")
        else:
            print("   ℹ️ VLM Critic Quality Gate: Best-effort self-healing completed.")
            if not vision_verified:
                print("   ⚠️ Vision QA unavailable: no vision model inspected the frames; "
                      "deferring to the publish gate.")
            if require_vlm_qa:
                raise RuntimeError("VLM quality gate did not pass; production publishing is blocked.")
    except Exception as e:
        import traceback
        print(f"   ⚠️ VLM Critic Audit bypassed: {e}")
        traceback.print_exc()
        production_publish = publish or publish_instagram or publish_x or publish_linkedin
        require_vlm_qa = os.getenv(
            "REQUIRE_VLM_QA",
            "true" if production_publish else "false",
        ).lower() in {"1", "true", "yes"}
        if require_vlm_qa:
            raise RuntimeError("VLM quality audit failed; production publishing is blocked.") from e


    # Step 6.8: Publish gate — decide whether this video may go out publicly.
    from pipeline.publish_gate import evaluate_publish_gate, apply_gate_to_publishing, save_gate_report, print_gate
    print("\n🚦 Step 6.8: Publish gate...")
    gate = evaluate_publish_gate(spec, vlm_report=audit_report, script_report=script_report)
    gate_action = apply_gate_to_publishing(gate, privacy)
    gate["action"] = gate_action
    spec["publish_gate"] = gate
    save_gate_report(gate, final_output)
    try:
        with open(template_path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
    except Exception:
        pass
    print_gate(gate, gate_action)
    upload_privacy = gate_action["privacy"]
    allow_youtube = gate_action["youtube_upload"]
    allow_cross_post = gate_action["cross_post"]

    # Step 7: Automated YouTube Shorts Distribution
    if (publish and allow_youtube) or dry_run_publish:
        from pipeline.publisher import generate_shorts_metadata, upload_short
        print("\n🚀 Step 7: YouTube Shorts automated distribution...")
        metadata = generate_shorts_metadata(spec, final_output)
        if dry_run_publish:
            print("\n=======================================================")
            print("🔍 YOUTUBE SHORTS METADATA PREVIEW (DRY-RUN)")
            print("=======================================================\n")
            print(f"🎯 TITLE: {metadata['title']}")
            print(f"📝 DESCRIPTION:\n{metadata['description']}\n")
            print(f"🏷️ TAGS: {', '.join(metadata['tags'])}")
            print(f"💬 PINNED COMMENT: {metadata['pinned_comment']}")
            print(f"🔒 PRIVACY STATUS: {privacy.upper()}")
            print("=======================================================\n")
        else:
            try:
                upload_res = upload_short(final_output, metadata, privacy_status=upload_privacy)
                spec["youtube_upload"] = upload_res
                # Save companion upload info file for caller inspection
                try:
                    upload_info_path = Path(final_output).with_suffix(".upload_info.json")
                    with open(upload_info_path, "w", encoding="utf-8") as uf:
                        json.dump(upload_res, uf, indent=2)
                except Exception:
                    pass
                if template_path:
                    try:
                        with open(template_path, "w", encoding="utf-8") as tf:
                            json.dump(spec, tf, indent=2)
                    except Exception:
                        pass
            except Exception as e:
                import traceback
                print("\n" + "=" * 60)
                print(f"❌ CRITICAL ERROR: YouTube automated upload failed: {e}")
                traceback.print_exc()
                print("=" * 60 + "\n")
                print(f"💡 The produced broadcast video is saved and ready at:\n   {final_output}")
                meta_dump_path = Path(final_output).with_suffix(".youtube_metadata.json")
                try:
                    with open(meta_dump_path, "w", encoding="utf-8") as mf:
                        json.dump(metadata, mf, indent=2)
                    print(f"📄 Saved YouTube metadata for manual upload to:\n   {meta_dump_path}")
                except Exception:
                    pass
                if os.environ.get("CI") == "true" or os.environ.get("GITHUB_ACTIONS") == "true":
                    raise e

    # Step 8: Automated Instagram Reels Distribution
    should_publish_ig = allow_cross_post and (publish_instagram or (publish and os.getenv("PUBLISH_INSTAGRAM", "false").lower() == "true"))
    if should_publish_ig or dry_run_publish:
        from pipeline.instagram_caption_generator import generate_instagram_post, format_full_caption_with_hashtags
        from pipeline.instagram_publisher import instagram_publisher
        print("\n📸 Step 8: Instagram Reels automated distribution...")
        ig_post = generate_instagram_post(spec)

        # Determine optimal thumbnail offset for Instagram Reel cover (eliminates 0ms black frame)
        thumb_offset_ms = 2500
        try:
            if spec.get("beats") and len(spec["beats"]) > 0:
                b1 = spec["beats"][0]
                dur = float(b1.get("slot_duration", b1.get("duration", 5.0)))
                # Center of Beat 1 is typically 2000-3000ms where title card & graphics are static and vibrant
                thumb_offset_ms = int(min(3500, max(1500, dur * 500)))
        except Exception:
            thumb_offset_ms = 2500

        cover_url = os.getenv("INSTAGRAM_COVER_URL") or spec.get("metadata", {}).get("cover_url")

        if dry_run_publish:
            print("\n=======================================================")
            print("🔍 INSTAGRAM REELS PREVIEW (DRY-RUN)")
            print("=======================================================\n")
            print(f"🪝 HOOK: {ig_post['hook']}")
            print(f"🖼️ POSTER OFFSET: {thumb_offset_ms}ms" + (f" (Cover URL: {cover_url})" if cover_url else ""))
            print(f"📝 CAPTION:\n{format_full_caption_with_hashtags(ig_post)}\n")
            print(f"💬 FIRST COMMENT: {ig_post['first_comment']}")
            print("=======================================================\n")
        elif should_publish_ig:
            try:
                instagram_publisher.publish_reel(
                    final_output,
                    ig_post,
                    cover_url=cover_url,
                    thumb_offset=thumb_offset_ms
                )
            except Exception as e_ig:
                print(f"\n⚠️ Instagram automated publish skipped or failed: {e_ig}")

    # Step 9: Automated X (Twitter) Video Thread Distribution
    should_publish_x = allow_cross_post and (publish_x or (publish and os.getenv("PUBLISH_TWITTER", os.getenv("PUBLISH_X", "false")).lower() == "true"))
    if should_publish_x or dry_run_publish:
        from pipeline.x_thread_generator import generate_x_thread, calculate_tweet_length
        from pipeline.x_publisher import x_publisher
        print("\n🧵 Step 9: X (Twitter) 4-tweet video thread automated distribution...")
        x_tweets = generate_x_thread(spec)
        if dry_run_publish:
            print("\n=======================================================")
            print("🔍 X (TWITTER) THREAD PREVIEW (DRY-RUN)")
            print("=======================================================\n")
            for i, tw in enumerate(x_tweets, 1):
                eff_len = calculate_tweet_length(tw)
                attached = " [📹 Attached Video]" if i == 1 else ""
                print(f"--- TWEET {i}/4 ({eff_len}/280 chars){attached} ---")
                print(f"{tw}\n")
            print("=======================================================\n")
        elif should_publish_x:
            try:
                x_publisher.publish_video_thread(final_output, spec)
            except Exception as e_x:
                print(f"\n⚠️ X automated publish skipped or failed: {e_x}")

    # Step 10: Automated LinkedIn Video Distribution
    should_publish_li = allow_cross_post and (publish_linkedin or (publish and os.getenv("PUBLISH_LINKEDIN", "false").lower() == "true"))
    if should_publish_li or dry_run_publish:
        from pipeline.linkedin_copy_generator import generate_linkedin_post
        from pipeline.linkedin_publisher import linkedin_publisher
        print("\n💼 Step 10: LinkedIn automated video distribution...")
        li_post = generate_linkedin_post(spec)
        if dry_run_publish:
            print("\n=======================================================")
            print("🔍 LINKEDIN POST PREVIEW (DRY-RUN)")
            print("=======================================================\n")
            print(f"🪝 HOOK:\n{li_post['hook']}\n")
            print(f"📝 COMMENTARY:\n{li_post['commentary']}\n")
            print(f"💬 FIRST COMMENT:\n{li_post['first_comment']}\n")
            print("=======================================================\n")
        elif should_publish_li:
            try:
                linkedin_publisher.publish_video(final_output, spec)
            except Exception as e_li:
                print(f"\n⚠️ LinkedIn automated publish skipped or failed: {e_li}")

    print("\n=======================================================")
    print("🎉 AUTONOMOUS VIDEO PRODUCTION COMPLETE!")


    print(f"🎥 Video: {final_output}")
    print(f"🖼️ Frames: {frames_dir}/")
    print("=======================================================\n")
    return final_output

def main():
    # Preprocess sys.argv so --quality -qm becomes --quality=-qm
    new_argv = []
    i = 0
    while i < len(sys.argv):
        if sys.argv[i] == "--quality" and i + 1 < len(sys.argv) and sys.argv[i+1].startswith("-"):
            new_argv.append(f"--quality={sys.argv[i+1]}")
            i += 2
        else:
            new_argv.append(sys.argv[i])
            i += 1
    sys.argv = new_argv

    parser = argparse.ArgumentParser(description="The Model Verse — Autonomous Short Video Producer")
    parser.add_argument("--topic", help="Topic name or prompt (e.g. 'FlashAttention-3', 'DeepSeek-R1')")
    parser.add_argument("--arxiv", help="arXiv paper ID or URL (e.g. '2407.08608')")
    parser.add_argument("--template", help="Path to existing spec JSON template")
    parser.add_argument("--category", choices=list(CATEGORY_SCENE_MAP.keys()), help="Optional category override")
    parser.add_argument("--voice", default=None, help="TTS voice/speaker override (e.g. 'eric', 'shubh', 'am_eric')")
    parser.add_argument("--speed", type=float, default=1.10, help="Speech speed (default: 1.10)")
    parser.add_argument("--provider", choices=["auto", "elevenlabs", "sarvam", "pocket"], default=None, help="TTS provider override (auto, elevenlabs, sarvam, pocket)")
    parser.add_argument("--lang", "--language", dest="lang", choices=["en", "hi", "both", "all"], default="en", help="Narration language code: 'en' (ElevenLabs), 'hi' (Sarvam AI), or 'both' (dual-production)")
    parser.add_argument("--quality", default="-qh", help="Manim render quality (-ql, -qm, -qh)")
    parser.add_argument("--skip-script", action="store_true", help="Skip script generation if template exists")
    parser.add_argument("--publish", action="store_true", help="Upload produced video to YouTube Shorts")
    parser.add_argument("--publish-instagram", action="store_true", help="Also publish produced video as an Instagram Reel via Meta Graph API")
    parser.add_argument("--publish-x", "--publish-twitter", dest="publish_x", action="store_true", help="Also publish produced video as a 4-tweet thread to X (Twitter)")
    parser.add_argument("--publish-linkedin", action="store_true", help="Also publish produced video as a post to LinkedIn")
    parser.add_argument("--privacy", choices=["unlisted", "public", "private"], default="unlisted", help="Upload privacy status (default: unlisted)")
    parser.add_argument("--dry-run-publish", action="store_true", help="Preview YouTube title, tags, description without uploading")
    parser.add_argument("--no-music", action="store_true", help="Disable procedural lo-fi ambient background music")
    parser.add_argument("--skip-repair", action="store_true", help="Skip VLM Critic self-healing layout repair iterations")
    args = parser.parse_args()

    if not args.topic and not args.arxiv and not args.template:
        parser.error("Either --topic, --arxiv, or --template must be specified.")

    qual = args.quality
    if qual:
        q_low = qual.lower().strip()
        if q_low in ["ql", "low"]: qual = "-ql"
        elif q_low in ["qm", "medium", "med"]: qual = "-qm"
        elif q_low in ["qh", "high"]: qual = "-qh"
        elif not qual.startswith("-"): qual = f"-{qual}"
    else:
        qual = "-qh"

    auto_produce(
        topic=args.topic,
        arxiv=args.arxiv,
        template=args.template,
        category=args.category,
        voice=args.voice,
        speed=args.speed,
        quality=qual,
        skip_script=args.skip_script,
        publish=args.publish,
        privacy=args.privacy,
        dry_run_publish=args.dry_run_publish,
        enable_music=not args.no_music,
        provider=args.provider,
        language=args.lang,
        skip_repair=args.skip_repair,
        publish_instagram=args.publish_instagram,
        publish_x=args.publish_x,
        publish_linkedin=args.publish_linkedin
    )


if __name__ == "__main__":
    main()
