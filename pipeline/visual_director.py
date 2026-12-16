"""
The Model Verse — Script-Driven Visual Director (Visual Engine 4.0)
Reads the voiceover script, conceptual shifts, and physical analogies for each beat,
and maps them to full-screen composable Manim visual primitives and authentic arXiv figures.
Eliminates canned toy motifs and fragile SVG synthesizers.
"""

import os
import sys
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from pipeline.config import WORKSPACE_ROOT
from manim_engine.primitives.visual_compositions import BLUEPRINT_COMPOSITION_REGISTRY
from manim_engine.primitives.text_utils import trim_words
from pipeline.layout_params import normalize_layout_params

VISUAL_ASSETS_DIR = PROJECT_ROOT / "public" / "visual_assets"

# ---------------------------------------------------------------------------------------
# Cross-video variety
# ---------------------------------------------------------------------------------------
# Every video used to have the same skeleton: paper figure at beat 3, code at beat 4, race
# bars at beat 5. Layouts are now chosen by the beat's narrative role, and a small history
# of recent videos steers away from repeating the same layouts in the same places.
VISUAL_HISTORY_PATH = Path(os.getenv("VISUAL_HISTORY_PATH", str(PROJECT_ROOT / "data" / "visual_history.json")))
VISUAL_HISTORY_KEEP = 20
ROLE_BY_POSITION = {1: "hook", 2: "stakes", 3: "key_idea", 4: "how_it_works", 5: "proof", 6: "loop_close"}
STOPWORDS_CAPTION = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "our", "we", "is", "are",
                     "this", "that", "from", "by", "at", "as", "its", "it", "be", "figure", "fig", "small", "using"}


def beat_role(beat: Dict[str, Any], beat_id: int) -> str:
    role = str(beat.get("role") or "").strip().lower()
    return role if role in ROLE_BY_POSITION.values() else ROLE_BY_POSITION.get(int(beat_id or 0), "how_it_works")


def load_visual_history(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    try:
        data = json.loads(Path(path or VISUAL_HISTORY_PATH).read_text(encoding="utf-8"))
        return [h for h in data if isinstance(h, dict)][-VISUAL_HISTORY_KEEP:]
    except Exception:
        return []


def record_visual_history(spec: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Remember which layout each role got, so the next videos can avoid repeating it."""
    plan = spec.get("visual_plan")
    if not isinstance(plan, dict) or not plan.get("layouts"):
        return
    target = Path(path or VISUAL_HISTORY_PATH)
    history = [h for h in load_visual_history(target) if h.get("id") != spec.get("id")]
    history.append({"id": spec.get("id"), **plan})
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(history[-VISUAL_HISTORY_KEEP:], indent=1), encoding="utf-8")
    except Exception as e:
        print(f"⚠️ Could not record visual history: {e}")


def _recent_layout_counts(history: List[Dict[str, Any]], last_n: int = 4) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for h in history[-last_n:]:
        for layout in set((h.get("layouts") or {}).values()):
            counts[layout] = counts.get(layout, 0) + 1
    return counts


def _recent_role_layouts(history: List[Dict[str, Any]], role: str, last_n: int = 2) -> List[str]:
    out = []
    for h in history[-last_n:]:
        layout = (h.get("role_layouts") or {}).get(role)
        if layout:
            out.append(layout)
    return out


def _caption_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9]{2,}", str(text or "").lower()) if w not in STOPWORDS_CAPTION}


def _retention_data_is_real(min_videos: int = 5) -> bool:
    ledger = PROJECT_ROOT / "public" / "analytics_retention_ledger.json"
    try:
        videos = json.loads(ledger.read_text(encoding="utf-8")).get("videos", [])
    except Exception:
        return False
    return sum(1 for v in videos if isinstance(v, dict) and v.get("deep_retention_available") and v.get("retention_curve")) >= min_videos

VISUAL_ASSETS_DIR.mkdir(parents=True, exist_ok=True)


class VisualDirector:
    """
    Script-Driven Visual Director that designs bespoke graphic scenes for every beat.
    Directly aligns voiceover beats to intuitive, full-screen 3Blue1Brown visual compositions.
    """

    NUMERIC_LAYOUTS = {
        "horizontal_race_bars", "race_bars", "benchmark_race", "drag_race_bars", "comparative_bars",
        "radar_pareto_plot", "radar_plot", "spider_chart", "pareto_frontier", "pareto_tradeoff",
    }
    RADAR_LAYOUTS = {"radar_pareto_plot", "radar_plot", "spider_chart", "pareto_frontier", "pareto_tradeoff"}

    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY")

    @staticmethod
    def _tech_news_semantic_role(beat: Dict[str, Any], beat_id: int) -> str:
        """Return the meaning-driven visual role for a tech-news beat.

        Beat order remains the compatibility fallback, but generated scripts now
        carry an explicit semantic role so renderers do not have to guess from
        position alone.
        """
        text = " ".join(
            str(beat.get(key, ""))
            for key in ("text", "visual_focus", "everyday_analogy")
        ).lower()
        if beat_id == 1:
            return "launch"
        if any(k in text for k in ("benchmark", "score", "leaderboard", "baseline", "percent", "%")):
            return "benchmark"
        if any(k in text for k in ("post-training", "post training", "agent", "training compute", "reinforcement", "reward", "self-check")):
            return "training_loop"
        if any(k in text for k in ("context", "token window", "latency", "faster", "speed", "throughput", "memory")):
            return "context_speed"
        if any(k in text for k in ("api", "available", "availability", "access", "pricing", "price", "weights")):
            return "availability"
        if any(k in text for k in ("launched", "launch", "release", "announced", "introducing", "new model")):
            return "launch"
        if beat_id == 6:
            return "product"
        return {1: "launch", 2: "context_speed", 3: "training_loop", 4: "benchmark", 5: "availability", 6: "product"}.get(beat_id, "product")

    @staticmethod
    def _tech_news_blueprint(
        beat: Dict[str, Any],
        topic: str,
        beat_id: int,
    ) -> Optional[Dict[str, Any]]:
        """Map a tech-news claim to one concrete mechanism visual.

        Tech-news scripts have a stable narrative arc, but their generated
        blueprint names are often presentation labels (for example,
        ``news_pricing_table``) rather than layouts in the composition
        registry. Keep this mapping local to the director so the scene stays
        agnostic and each beat gets a distinct visual mechanism.
        """
        if beat_id not in {1, 2, 3, 4, 5}:
            return None

        existing = beat.get("visual_blueprint") or {}
        focus = str(beat.get("visual_focus", "")).strip()
        svo = beat.get("svo_action") or {}
        subject = str(svo.get("subject") or topic).strip()
        action = str(svo.get("action_verb") or "transforms").strip()
        obj = str(svo.get("direct_object") or "production output").strip()
        title = str(existing.get("title") or f"{topic.upper()[:22]}: BEAT {beat_id}")
        sub = focus[:65] or str(existing.get("sub") or "Mechanism-driven technology news visual")
        semantic_role = VisualDirector._tech_news_semantic_role(beat, beat_id)

        # The beat number is the primary narrative contract. Keyword checks
        # below only refine the title/labels; they never permit a duplicate
        # layout or let a pricing beat fall through to the benchmark visual.
        if beat_id == 1:
            return {
                "layout": "pipeline_stages",
                "semantic_role": semantic_role,
                "title": title,
                "sub": sub,
                "accent_color": "#38BDF8",
                "stage_1_label": f"STAGE 1: {subject.upper()[:18]}",
                "stage_1_sub": "Official release signal",
                "stage_2_label": f"STAGE 2: {obj.upper()[:18]}",
                "stage_2_sub": "Model becomes available",
                "stage_3_label": "STAGE 3: PRODUCTION STACK",
                "stage_3_sub": "Ready for real workloads",
            }

        if beat_id == 2:
            return {
                "layout": "comparison_side_by_side",
                "semantic_role": semantic_role,
                "title": title,
                "sub": sub,
                "accent_color": "#F59E0B",
                "col_a_title": "PREVIOUS GENERATION",
                "col_a_stat": "Latency, cost, or scale ceiling",
                "col_b_title": f"{subject.upper()[:18]} REBUILD",
                "col_b_stat": "The constraint the release targets",
            }

        if beat_id == 3:
            return {
                "layout": "layer_stack",
                "semantic_role": semantic_role,
                "title": title,
                "sub": sub,
                "accent_color": "#A855F7",
                "bottom_layer": "L1: POST-TRAINING COMPUTE",
                "mid_layer": f"L2: {action.upper()[:18]} + AGENT LOOP",
                "top_layer": f"L3: {obj.upper()[:18]}",
            }

        if beat_id == 4:
            return {
                "layout": "horizontal_race_bars",
                "semantic_role": semantic_role,
                "title": title,
                "sub": sub,
                "accent_color": "#10B981",
                "metric_name": "VERIFIED BENCHMARK",
                "unit": "SCORE",
                "contestants": [
                    {
                        "name": f"{subject[:14]} (NEW)",
                        "value": 100.0,
                        "display_val": "NEW RESULT",
                        "is_hero": True,
                        "color": "#10B981",
                    },
                    {
                        "name": "FRONTIER BASELINE",
                        "value": 85.0,
                        "display_val": "BASELINE",
                        "is_hero": False,
                        "color": "#38BDF8",
                    },
                    {
                        "name": "PREVIOUS RELEASE",
                        "value": 72.0,
                        "display_val": "PREVIOUS",
                        "is_hero": False,
                        "color": "#64748B",
                    },
                ],
                "delta_badge": "VERIFIED RESULT — COMPARE THE GAP",
            }

        # Beat 5 is deliberately a catalog: pricing and availability are a
        # routing/access decision, not another benchmark chart.
        return {
            "layout": "catalog_routing",
            "semantic_role": semantic_role,
            "title": title,
            "sub": sub,
            "accent_color": "#34D399",
            "index_label": f"{topic.upper()[:18]} ACCESS DESK",
            "drawer_a_label": "API TIER",
            "drawer_b_label": "PRICE / 1M TOKENS",
            "drawer_c_label": "AVAILABLE NOW",
        }

    def _is_tech_news(self, spec: Dict[str, Any]) -> bool:
        """Return whether this storyboard uses the tech-news narrative arc."""
        category = str(spec.get("category") or spec.get("domain_taxonomy") or "").lower()
        return category == "tech_news" or bool(spec.get("tech_news_metadata"))

    @staticmethod
    def _contestant_params(benchmark: Any) -> List[Dict[str, Any]]:
        return [
            {"name": c.name, "value": c.value, "display_val": c.raw_str, "is_hero": c.is_hero, "color": c.color}
            for c in benchmark.contestants
        ]

    CODE_LAYOUTS = {
        "chalkboard_code_block", "chalkboard_code", "code_block", "code_execution_trace",
        "syntax_code_block", "code_kernel", "ast_code_trace", "ast_tree",
    }

    def _numeric_layout_has_data(self, blueprint: Dict[str, Any], verified_benchmark: Any, verified_code: bool = False) -> bool:
        """
        True if the blueprint is a plain layout, or a data layout with real data to show.
        Fills race-bar contestants from the verified benchmark when the blueprint has none.
        A numeric/code layout without data would otherwise render the primitive's demo
        numbers or demo code, or invented values from the LLM.
        """
        layout = blueprint.get("layout")
        if layout in self.CODE_LAYOUTS:
            return verified_code  # code layouts are filled from the repo snippet by the code branch
        if layout not in self.NUMERIC_LAYOUTS:
            return True
        params = blueprint.get("params") if isinstance(blueprint.get("params"), dict) else {}
        if layout in self.RADAR_LAYOUTS:
            return bool(params.get("models") or blueprint.get("models"))
        if params.get("contestants") or blueprint.get("contestants"):
            return True
        if verified_benchmark is not None:
            params = dict(params)
            params["contestants"] = self._contestant_params(verified_benchmark)
            params.setdefault("metric_name", verified_benchmark.metric_name)
            params.setdefault("unit", verified_benchmark.unit)
            if verified_benchmark.delta_badge:
                params.setdefault("delta_badge", verified_benchmark.delta_badge)
            blueprint["params"] = params
            return True
        return False

    # Stock phrases that used to be baked into every synthesized diagram (and sometimes made
    # claims the paper never made, e.g. "O(1) CONSTANT LATENCY", "dx/dt = v_theta(x, t)").
    # They are dropped so pipeline.layout_params fills the slots from the beat instead.
    FILLER_LABELS = {
        "Semantic Representation", "Geometric Spatial Depth", "O(1) CONSTANT LATENCY",
        "TEMPORAL FORGETTING", "Blur & Memory Wipeout", "O(1) Sharp Coherence",
        "ORTHOGONAL PENALTY BARRIER", "Zero cross-stream interference", "L2: LATENT REASONING",
        "L2: ROUTING & CONFIDENCE", "STREAM A", "EXPERT 3: REASONING", "Raw high-dimensional inputs",
        "Core mathematical transformation", "Target reconstructed state", "OBSERVER CAMERA POSE",
        "dx/dt = v_theta(x, t)", "PRUNED DEAD END", "DISCARDED PATH", "BASELINE PATH", "Prior approach",
    }

    def _strip_filler(self, cand: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in cand.items() if not (isinstance(v, str) and v in self.FILLER_LABELS)}

    def synthesize_visual_blueprint(
        self,
        beat: Dict[str, Any],
        topic: str,
        beat_id: int,
        used_layouts: Optional[set] = None,
        verified_benchmark: Any = None,
        verified_code: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Derives a rich, context-specific visual blueprint for a beat if not already provided
        by the script generator. Analyzes spoken text, visual focus, analogies, and SVO actions.
        Guarantees layout diversity so no two beats in the same video repeat the same layout.
        """
        used = used_layouts or set()
        text = (beat.get("text", "") + " " + beat.get("visual_focus", "") + " " + str(beat.get("everyday_analogy", ""))).lower()
        svo = beat.get("svo_action", {})
        hl_keys = list(beat.get("highlight_words", {}).keys())

        subj = svo.get("subject", hl_keys[0] if hl_keys else "Signal Stream")
        action = svo.get("action_verb", "transforms")
        obj = svo.get("direct_object", hl_keys[1] if len(hl_keys) > 1 else "Latent Output")
        v_focus = beat.get("visual_focus", "")

        candidates = []

        # Physics Simulation 1: Vector Flow Field / Continuous Latent Trajectory
        if any(k in text for k in ["vector", "flow", "drift", "field", "manifold", "trajectory", "stream", "continuous", "velocity", "diffusion", "denois", "fluid"]):
            candidates.append({
                "layout": "vector_flow_field",
                "title": f"VECTOR FLOW FIELD: {trim_words(subj.upper(), 16)}",
                "sub": trim_words(v_focus, 65) or "Continuous velocity streamlines guiding latent trajectory drift",
                "accent_color": "#38BDF8",
                "field_title": f"CONTINUOUS {trim_words(topic.upper(), 16)} MANIFOLD",
                "source_label": f"SOURCE: {trim_words(subj.upper(), 14)}",
                "target_label": f"TARGET: {trim_words(obj.upper(), 14)}",
                "stream_formula": "dx/dt = v_theta(x, t)"
            })

        # Physics Simulation 2: Neural Activation Wave / Synaptic Network
        if any(k in text for k in ["neural", "activation", "synap", "network", "pulse", "firing", "deep layer", "neuron", "forward pass", "cascade"]):
            candidates.append({
                "layout": "neural_activation_wave",
                "title": f"SYNAPTIC PROPAGATION: {trim_words(subj.upper(), 14)}",
                "sub": trim_words(v_focus, 65) or "Propagating activation wave across dense synaptic layers",
                "accent_color": "#A855F7",
                "input_label": f"L1: {trim_words(subj.upper(), 14)}",
                "hidden_label": "L2: LATENT REASONING",
                "output_label": f"L3: {trim_words(obj.upper(), 14)}"
            })

        # Physics Simulation 3: Attention Prism Refraction / Optical Splitting
        if any(k in text for k in ["prism", "attention", "refract", "query", "key", "value", "qkv", "beam", "optical", "token split"]):
            candidates.append({
                "layout": "attention_prism_refraction",
                "title": "ATTENTION PRISM REFRACTION",
                "sub": trim_words(v_focus, 65) or "Token laser beam refracted into Query, Key, and Value vectors",
                "accent_color": "#F59E0B",
                "token_label": f"TOKEN: {trim_words(subj.upper(), 14)}",
                "matrix_title": f"{trim_words(topic.upper(), 16)} ATTENTION"
            })

        # Physics Simulation 4: 2.5D Loss Landscape / Gradient Descent Basin
        if any(k in text for k in ["loss", "landscape", "surface", "gradient", "basin", "descent", "roll", "valley", "minimum", "optimiz", "energy"]):
            candidates.append({
                "layout": "optimization_landscape",
                "title": "LOSS LANDSCAPE DESCENT",
                "sub": trim_words(v_focus, 65) or "Optimization trajectory rolling through energy basin into global minimum",
                "accent_color": "#34D399",
                "landscape_title": f"{trim_words(topic.upper(), 16)} OBJECTIVE SURFACE",
                "optima_label": f"OPTIMA: {trim_words(obj.upper(), 14)}"
            })

        # 1. Split / Diverging / Bifurcated Flow
        if any(k in text for k in ["split", "dual", "bifurcat", "two path", "branch", "two stream", "decoupl", "separate semantic"]):
            candidates.append({
                "layout": "split_flow",
                "title": f"BIFURCATED ROUTING: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "Decoupling high-level semantics from low-level geometric depth",
                "accent_color": "#38BDF8",
                "input_label": f"UNIFIED {trim_words(topic.upper(), 16)} STREAM",
                "router_label": f"{trim_words(subj.upper(), 14)} ROUTER",
                "branch_a_label": f"STREAM A: {trim_words(subj.upper(), 14)}",
                "branch_a_sub": "Semantic Representation",
                "branch_b_label": f"STREAM B: {trim_words(obj.upper(), 14)}",
                "branch_b_sub": "Geometric Spatial Depth"
            })

        # 2. Catalog / Library / Index / Drawer Dispatch
        if any(k in text for k in ["library", "catalog", "index", "desk", "drawer", "dispatch", "sort", "unbounded"]):
            candidates.append({
                "layout": "catalog_routing",
                "title": f"CENTRAL INDEX DISPATCH: {trim_words(subj.upper(), 16)}",
                "sub": trim_words(v_focus, 65) or "Instant O(1) hash map routing queries to specialized drawers",
                "accent_color": "#38BDF8",
                "index_label": f"{trim_words(topic.upper(), 18)} INDEX DESK",
                "drawer_a_label": f"EXPERT 1: {trim_words(subj, 12)}",
                "drawer_b_label": f"EXPERT 2: {trim_words(obj, 12)}",
                "drawer_c_label": "EXPERT 3: REASONING"
            })

        # 3. Camera / Spatial Ray-casting / Perspective / Coordinates
        if any(k in text for k in ["camera math", "camera rays", "projective", "perspective", "sightline", "ray", "focal plane"]):
            candidates.append({
                "layout": "projection_rays",
                "title": f"PROJECTIVE GEOMETRY: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "Mapping camera rays to local stored spatial feature anchors",
                "accent_color": "#38BDF8",
                "camera_label": "OBSERVER CAMERA POSE",
                "focal_plane_label": f"{trim_words(topic.upper(), 18)} FOCAL PLANE",
                "target_label": f"ANCHOR: {trim_words(obj.upper(), 22)}"
            })

        # 4. Memory / Cache / Grid / Matrix / Spatial Slots
        if any(k in text for k in ["memory", "grid", "cache", "kv", "buffer", "matrix", "cell", "store", "slot"]):
            candidates.append({
                "layout": "grid_memory",
                "title": f"SPATIAL MEMORY MATRIX: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "O(1) constant-latency query over persistent memory grid",
                "accent_color": "#38BDF8",
                "grid_title": f"{trim_words(topic.upper(), 22)} COORDINATE GRID",
                "active_cell_label": f"HIT: {trim_words(subj.upper(), 14)}",
                "efficiency_label": "O(1) CONSTANT LATENCY"
            })

        # Showdown: Horizontal Benchmark Race Bars — only with verified numbers.
        # (A radar plot is never synthesized here: we have no real multi-metric data.)
        if verified_benchmark is not None and any(k in text for k in ["throughput", "tflops", "race", "speedup", "faster", "benchmark", "leaderboard", "tokens/s", "drag race", "baseline", "outperform", "gflops", "speed", "accuracy", "score"]):
            candidates.append({
                "layout": "horizontal_race_bars",
                "title": verified_benchmark.title,
                "sub": trim_words(v_focus, 65) or "Results reported in the paper",
                "accent_color": "#10B981",
                "metric_name": verified_benchmark.metric_name,
                "unit": verified_benchmark.unit,
                "contestants": self._contestant_params(verified_benchmark),
                "delta_badge": verified_benchmark.delta_badge
            })

        # Code Execution: Chalkboard Code Block — only with real repository code.
        # (Previously this generated fake lines like `def execute_<verb>(tensor_in): ...`.)
        if verified_code and verified_code.get("lines") and (beat_id in [3, 4, 5] or beat_id is None) and any(k in (text + " " + topic.lower()) for k in ["function", "kernel", "algorithm", "implementation", "compile", "python", "cuda", "syntax", "source code", "snippet"]):
            candidates.append({
                "layout": "chalkboard_code_block",
                "title": f"KERNEL IMPLEMENTATION: {trim_words(subj.upper(), 16)}",
                "sub": trim_words(v_focus, 65) or "Core loop from the open-source repository",
                "accent_color": "#38BDF8",
                "filename": verified_code.get("filename", "kernel.py"),
                "language": verified_code.get("language", "python"),
                "lines": verified_code.get("lines", []),
                "highlight_lines": verified_code.get("highlight_lines", [1]),
                "trace_register": verified_code.get("trace_register", f"⚡ ACTIVE STATE: {trim_words(obj.upper(), 24)}"),
                "delta_badge": (verified_code.get("explanation") or "")[:52]
            })

        # 5. Mirror / Blur / Contrast / Side-by-Side Comparison
        if any(k in text for k in ["mirror", "reflection", "forget", "blur", "versus", "compare", "traditional", "prior", "baseline", "monolithic"]):
            candidates.append({
                "layout": "comparison_side_by_side",
                "title": f"COHERENCE VS DECAY: {trim_words(subj.upper(), 16)}",
                "sub": trim_words(v_focus, 65) or "Contrasting persistent spatial memory against temporal decay",
                "accent_color": "#34D399",
                "col_a_title": "TEMPORAL FORGETTING",
                "col_a_stat": "Blur & Memory Wipeout",
                "col_b_title": f"{trim_words(topic.upper(), 14)} PERSISTENCE",
                "col_b_stat": "O(1) Sharp Coherence"
            })

        # 6. Barrier / Wall / Penalty / Anti-bleed / Isolation
        if any(k in text for k in ["barrier", "wall", "penalty", "bleed", "isolate", "prevent", "guard", "forcefield"]):
            candidates.append({
                "layout": "barrier_separation",
                "title": f"ORTHOGONAL BARRIER: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "Strict penalty prevents cross-talk between latent streams",
                "accent_color": "#EF4444",
                "stream_a_label": f"STREAM 1: {trim_words(subj.upper(), 14)}",
                "stream_b_label": f"STREAM 2: {trim_words(obj.upper(), 14)}",
                "barrier_label": "ORTHOGONAL PENALTY BARRIER",
                "barrier_sub": "Zero cross-stream interference"
            })

        # 7. Tree / Decision Hierarchy / Search / Reasoning / Choice
        if any(k in text for k in ["tree", "search", "mcts", "reason", "decision", "choice", "prun", "binary game"]):
            candidates.append({
                "layout": "tree_hierarchy",
                "title": f"DECISION TREE: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "Pruning low-confidence candidates to isolate optimal choice",
                "accent_color": "#34D399",
                "root_label": f"{trim_words(topic.upper(), 16)} QUERY",
                "optimal_label": f"CHOSEN: {trim_words(subj.upper(), 16)}",
                "pruned_label": "PRUNED DEAD END"
            })

        # 8. Stack / Layers / Judgment / Deep Hierarchy
        if any(k in text for k in ["layer", "stack", "deep", "hierarchy", "level", "judgment", "scores"]):
            candidates.append({
                "layout": "layer_stack",
                "title": f"LAYERED COMPOSITION: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "Hierarchical abstraction assembling high-confidence decisions",
                "accent_color": "#38BDF8",
                "bottom_layer": f"L1: {trim_words(subj.upper(), 18)} INPUTS",
                "mid_layer": "L2: ROUTING & CONFIDENCE",
                "top_layer": f"L3: {trim_words(obj.upper(), 18)} OUTPUT"
            })

        # 9. Convergence / Funnel / Multimodal Fusion
        if any(k in text for k in ["funnel", "multimodal", "fuse", "combine", "converge", "aggregate", "condens"]):
            candidates.append({
                "layout": "convergence_funnel",
                "title": f"MULTIMODAL FUSION: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or "Harmonizing multiple streams into a unified representation",
                "accent_color": "#38BDF8",
                "input_1_label": "STREAM A",
                "input_2_label": f"{trim_words(subj, 12)}",
                "input_3_label": f"{trim_words(obj, 12)}",
                "fused_label": f"{trim_words(topic.upper(), 20)} UNIFIED CORE"
            })

        # Default fallback candidate: Sequential Pipeline Stages
        pipeline_cand = {
            "layout": "pipeline_stages",
            "title": f"{trim_words(topic.upper(), 20)}: {trim_words(subj.upper(), 16)}",
            "sub": trim_words(v_focus, 65) or f"Sequential transformation from {subj.lower()} to {obj.lower()}",
            "accent_color": "#38BDF8",
            "stage_1_label": f"STAGE 1: {trim_words(subj.upper(), 18)}",
            "stage_1_sub": "Raw high-dimensional inputs",
            "stage_2_label": f"STAGE 2: {trim_words(action.upper(), 18)} ENGINE",
            "stage_2_sub": "Core mathematical transformation",
            "stage_3_label": f"STAGE 3: {trim_words(obj.upper(), 18)}",
            "stage_3_sub": "Target reconstructed state"
        }
        candidates.append(pipeline_cand)

        # Order: keep keyword relevance, but push layouts that recent videos used a lot to the
        # back, so the channel does not show the same diagram type day after day. Retention
        # genome multipliers only apply once real retention curves exist.
        recent = getattr(self, "_recent_counts", {}) or {}
        multipliers = {}
        if _retention_data_is_real():
            try:
                from pipeline.retention_genome import retention_genome
                multipliers = {c["layout"]: retention_genome.get_blueprint_multiplier(c["layout"]) for c in candidates}
            except Exception:
                multipliers = {}
        indexed = list(enumerate(candidates))
        indexed.sort(key=lambda ic: (
            ic[1]["layout"] == "pipeline_stages",          # generic fallback always last
            recent.get(ic[1]["layout"], 0) >= 2,           # used in 2+ of the last 4 videos
            -multipliers.get(ic[1]["layout"], 1.0),
            ic[0],
        ))
        sorted_candidates = [c for _, c in indexed]

        # Select highest-retention candidate not already used in this video
        for cand in sorted_candidates:
            if cand["layout"] not in used:
                return self._strip_filler(cand)

        # Keyword matches exhausted: rotate through other non-numeric layouts so beats
        # that lost a fake race-bar / code visual don't all collapse to pipeline_stages.
        generic_fallbacks = [
            {
                "layout": "layer_stack",
                "title": f"LAYERED VIEW: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or f"How {subj.lower()} builds up to {obj.lower()}",
                "accent_color": "#38BDF8",
                "bottom_layer": f"L1: {trim_words(subj.upper(), 18)}",
                "mid_layer": f"L2: {trim_words(action.upper(), 18)}",
                "top_layer": f"L3: {trim_words(obj.upper(), 18)}"
            },
            {
                "layout": "split_flow",
                "title": f"BEFORE VS AFTER: {trim_words(subj.upper(), 16)}",
                "sub": trim_words(v_focus, 65) or f"Contrasting the old path with {subj.lower()}",
                "accent_color": "#34D399",
                "input_label": f"{trim_words(topic.upper(), 18)} INPUT",
                "router_label": f"{trim_words(action.upper(), 14)}",
                "branch_a_label": "BASELINE PATH",
                "branch_a_sub": "Prior approach",
                "branch_b_label": f"{trim_words(subj.upper(), 16)}",
                "branch_b_sub": f"{trim_words(obj, 24)}"
            },
            {
                "layout": "convergence_funnel",
                "title": f"WHAT IT COMBINES: {trim_words(subj.upper(), 16)}",
                "sub": trim_words(v_focus, 65) or f"Inputs converging into {obj.lower()}",
                "accent_color": "#A855F7",
                "input_1_label": f"{trim_words(subj, 12)}",
                "input_2_label": f"{trim_words(action, 12)}",
                "input_3_label": f"{trim_words(obj, 12)}",
                "fused_label": f"{trim_words(topic.upper(), 20)}"
            },
            {
                "layout": "tree_hierarchy",
                "title": f"DECISION PATH: {trim_words(subj.upper(), 18)}",
                "sub": trim_words(v_focus, 65) or f"Which branch leads to {obj.lower()}",
                "accent_color": "#F59E0B",
                "root_label": f"{trim_words(topic.upper(), 16)}",
                "optimal_label": f"{trim_words(obj.upper(), 16)}",
                "pruned_label": "DISCARDED PATH"
            },
        ]
        offset = getattr(self, "_seed", 0) % len(generic_fallbacks)
        rotated = generic_fallbacks[offset:] + generic_fallbacks[:offset]
        rotated.sort(key=lambda c: recent.get(c["layout"], 0) >= 2)
        for cand in rotated:
            if cand["layout"] not in used:
                return self._strip_filler(cand)

        # If all candidates used, fallback to the top match
        return self._strip_filler(sorted_candidates[0])

    def prepare_storyboard_for_spec(
        self,
        spec: Dict[str, Any],
        allow_figure_extraction: bool = True,
    ) -> Dict[str, Any]:
        """
        Plans the visual choreography for each beat based on the voiceover script.
        Assigns by narrative role (not by beat number):
          - proof beat: benchmark race bars / radar when verified numbers exist
          - the beat whose words best match a paper figure caption: that figure
          - the how-it-works beat: real repository code, when there is any
          - everything else: composable visual blueprints, avoiding layouts recent videos overused
        """
        clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", spec.get("id", "short_topic")).lower()
        topic = spec.get("title", clean_id)
        beats = spec.get("beats", [])
        paper_figures = [f for f in spec.get("paper_figures", []) if isinstance(f, dict)]
        arxiv_target = spec.get("arxiv_id")
        if (
            allow_figure_extraction
            and not paper_figures
            and arxiv_target
            and not str(arxiv_target).startswith("perk_")
            and not str(arxiv_target).startswith("gh_")
        ):
            try:
                from pipeline.arxiv_vector_extractor import extract_paper_figures, clean_arxiv_id
                clean_id = clean_arxiv_id(str(arxiv_target))
                print(f"   ℹ️ VisualDirector fallback: lazily extracting paper figures for arXiv '{clean_id}'...")
                extracted = extract_paper_figures(clean_id, max_figures=5)
                paper_figures = [f for f in extracted if isinstance(f, dict)]
                if paper_figures:
                    spec["paper_figures"] = paper_figures
            except Exception as e_figs:
                print(f"⚠️ VisualDirector fallback figure extraction notice: {e_figs}")

        used_layouts = set()

        # Benchmark numbers backed by the spec (grounded) or the paper's LaTeX tables.
        # None means there is nothing real to chart, so no beat gets a numeric layout.
        from pipeline.benchmark_extractor import BenchmarkExtractor
        verified_benchmark = BenchmarkExtractor().extract_verified(spec)
        from pipeline.grounding import has_verified_code
        verified_code = has_verified_code(spec)
        if spec.get("code_snippet") and not verified_code:
            print("   ℹ️ Ignoring code_snippet: not from a real repository (no repo_metadata or placeholder code).")
        if verified_benchmark is None:
            print("   ℹ️ No verified benchmark numbers found — numeric layouts (race bars / radar) disabled for this video.")

        print(f"\n🎬 [VisualDirector 4.0] Designing Script-Driven Visual Storyboard for '{topic}'...")

        # Role-based placement + cross-video variety (see module notes).
        import hashlib
        history = load_visual_history()
        self._recent_counts = _recent_layout_counts(history)
        self._seed = int(hashlib.sha1(str(spec.get("id", clean_id)).encode("utf-8")).hexdigest()[:8], 16)
        roles = {b.get("beat_id", i + 1): beat_role(b, b.get("beat_id", i + 1)) for i, b in enumerate(beats)}
        proof_beat_id = next((bid for bid, r in sorted(roles.items()) if r == "proof" and bid <= 5), 5)
        figure_beat_id, figure_choice = self._choose_figure_beat(beats, roles, paper_figures, history, proof_beat_id)
        code_beat_id = self._choose_code_beat(roles, figure_beat_id, proof_beat_id)
        if figure_beat_id or code_beat_id:
            print(f"   🧭 Placement: proof=beat {proof_beat_id}, paper figure=beat {figure_beat_id}, code=beat {code_beat_id}")
        # Layouts the scriptwriter chose for specific beats are reserved for those beats, so a
        # beat that needs a synthesized visual does not take another beat's well-fitting layout.
        reserved_by_beat = {}
        for i, b in enumerate(beats):
            bid = b.get("beat_id", i + 1)
            bp = b.get("visual_blueprint")
            if bid <= 5 and isinstance(bp, dict) and bp.get("layout") in BLUEPRINT_COMPOSITION_REGISTRY \
                    and bp.get("layout") not in ("paper_figure", "paper_architecture_figure", "arxiv_figure", "official_figure"):
                reserved_by_beat[bid] = bp["layout"]

        for i, b in enumerate(beats):
            b_id = b.get("beat_id", i + 1)
            if b_id > 5:
                continue

            # Tech-news beats use a deliberate mechanism arc rather than the
            # generic keyword scorer. This also runs before the historical
            # beat-5 benchmark special case, so pricing/availability remains
            # a catalog visual instead of being misclassified as a benchmark.
            if self._is_tech_news(spec):
                tech_news_blueprint = self._tech_news_blueprint(b, topic, b_id)
                if tech_news_blueprint and tech_news_blueprint.get("layout") == "horizontal_race_bars":
                    if verified_benchmark is not None:
                        tech_news_blueprint["contestants"] = self._contestant_params(verified_benchmark)
                        tech_news_blueprint["metric_name"] = verified_benchmark.metric_name
                        tech_news_blueprint["unit"] = verified_benchmark.unit
                        tech_news_blueprint["delta_badge"] = verified_benchmark.delta_badge or ""
                    else:
                        # No real numbers: never draw bars with made-up lengths.
                        tech_news_blueprint = {
                            "layout": "split_flow",
                            "semantic_role": tech_news_blueprint.get("semantic_role"),
                            "title": tech_news_blueprint.get("title"),
                            "sub": tech_news_blueprint.get("sub"),
                            "accent_color": "#10B981",
                            "input_label": f"{trim_words(topic.upper(), 18)}",
                            "router_label": "WHAT CHANGED",
                            "branch_a_label": "BEFORE",
                            "branch_a_sub": "Previous release",
                            "branch_b_label": "NOW",
                            "branch_b_sub": trim_words(str(b.get("visual_focus", "")), 24) or "This release",
                        }
                if tech_news_blueprint:
                    layout_name = tech_news_blueprint["layout"]
                    if layout_name not in used_layouts:
                        b["visual_blueprint"] = tech_news_blueprint
                        b["motif_type"] = "visual_composition"
                        b["motif_params"] = dict(tech_news_blueprint)
                        b["kinetic_action"] = "blueprint_transform"
                        used_layouts.add(layout_name)
                        print(f"   ✨ Beat {b_id}: Assigned Tech News mechanism blueprint '{layout_name}'")
                        continue

            # -------------------------------------------------------------
            # BEAT 5: Automated Showdown & Benchmark Visualizer (Visual Engine 5.0)
            # -------------------------------------------------------------
            if b_id == proof_beat_id and verified_benchmark is not None:
                v_foc = b.get("visual_focus", "")
                if len(v_foc) > 55:
                    v_foc = trim_words(v_foc, 55).rsplit(" ", 1)[0]

                b_comp = verified_benchmark

                b_text = (b.get("text", "") + " " + v_foc).lower()
                if b_comp.radar_models and any(k in b_text for k in ["radar", "spider", "pareto", "tradeoff", "trade-off", "frontier", "dimensions"]):
                    layout_name = "radar_pareto_plot"
                    params = {
                        "title": f"TRADE-OFFS: {trim_words(topic.upper(), 26)}",
                        "sub": v_foc or "Multi-dimensional performance tradeoff across frontier architectures",
                        "axes": b_comp.radar_axes,
                        "models": b_comp.radar_models,
                        "delta_badge": b_comp.delta_badge
                    }
                    action = "pulse"
                else:
                    layout_name = "horizontal_race_bars"
                    params = {
                        "title": b_comp.title,
                        "sub": v_foc or "Quantitative empirical evaluation against frontier baselines",
                        "metric_name": b_comp.metric_name,
                        "unit": b_comp.unit,
                        "contestants": [
                            {
                                "name": c.name,
                                "value": c.value,
                                "display_val": c.raw_str,
                                "is_hero": c.is_hero,
                                "color": c.color
                            }
                            for c in b_comp.contestants
                        ],
                        "delta_badge": b_comp.delta_badge
                    }
                    action = "bar_fill"

                b["motif_type"] = layout_name
                b["kinetic_action"] = action
                b["visual_blueprint"] = {
                    "layout": layout_name,
                    "title": params["title"],
                    "sub": params["sub"],
                    "params": params
                }
                b["motif_params"] = params
                used_layouts.add(layout_name)
                print(f"   ✨ Beat {b_id}: Assigned '{layout_name}' (benchmark payoff)")
                continue


            # -------------------------------------------------------------
            # BEAT 3: Authentic Paper Figure (if extracted from arXiv)
            # -------------------------------------------------------------
            if paper_figures and b_id == figure_beat_id:
                top_fig = figure_choice or paper_figures[0]
                if not isinstance(top_fig, dict):
                    top_fig = {}
                fig_svg = top_fig.get("svg_path")
                fig_img = top_fig.get("image_path")
                arxiv_id = spec.get("arxiv_id") or ""

                # Resolve relative paths if cached
                if fig_svg and not os.path.exists(fig_svg):
                    if (PROJECT_ROOT / fig_svg).exists():
                        fig_svg = str(PROJECT_ROOT / fig_svg)
                    else:
                        rel_match = re.search(r"(public/arxiv_cache/.*)", fig_svg)
                        if rel_match:
                            loc = str(PROJECT_ROOT / rel_match.group(1))
                            if os.path.exists(loc):
                                fig_svg = loc
                            else:
                                fig_svg = None

                if fig_img and not os.path.exists(fig_img):
                    if (PROJECT_ROOT / fig_img).exists():
                        fig_img = str(PROJECT_ROOT / fig_img)
                    else:
                        rel_match = re.search(r"(public/arxiv_cache/.*)", fig_img)
                        if rel_match:
                            loc = str(PROJECT_ROOT / rel_match.group(1))
                            if os.path.exists(loc):
                                fig_img = loc
                            else:
                                fig_img = None

                if (fig_svg and os.path.exists(fig_svg)) or (fig_img and os.path.exists(fig_img)):
                    topic_core = topic.split(":")[0].strip().upper()
                    fig_title = f"{trim_words(topic_core, 24)}: FIGURE"
                    b["motif_type"] = "paper_figure"
                    b["visual_blueprint"] = {
                        "layout": "paper_figure",
                        "title": fig_title,
                        "sub": trim_words(b.get("visual_focus", ""), 65) or "Official architectural diagram from arXiv source",
                        "params": {
                            "svg_path": fig_svg,
                            "image_path": fig_img,
                            "arxiv_id": arxiv_id,
                            "title": fig_title,
                            "sub": trim_words(b.get("visual_focus", ""), 65) or "Official architectural diagram from arXiv source",
                            "badge_text": "PRIMARY ARCHITECTURE SPECIFICATION",
                            "caption": top_fig.get("caption", "Architecture Overview"),
                            "preferred_renderer": "vector" if fig_svg else "raster"
                        }
                    }
                    b["motif_params"] = b["visual_blueprint"]["params"]
                    b["kinetic_action"] = "figure_scan"
                    used_layouts.add("paper_figure")
                    active_path = fig_svg or fig_img
                    print(f"   ✨ Beat {b_id}: Assigned the paper's own figure '{os.path.basename(active_path)}'")
                    continue

            # -------------------------------------------------------------
            # BEAT 3 or 4: Open-Source Code Kernel (if code_snippet present)
            # -------------------------------------------------------------
            code_data = spec.get("code_snippet") if verified_code else None
            if code_data and "chalkboard_code_block" not in used_layouts and b_id == code_beat_id:
                code_filename = code_data.get("filename", "kernel.py")
                b["motif_type"] = "chalkboard_code_block"
                b["kinetic_action"] = "pulse"
                code_params = {
                    "title": f"CODE: {trim_words(topic.upper(), 28)}",
                    "sub": trim_words(b.get("visual_focus", ""), 65) or "Open-source kernel executing inside GPU memory",
                    "filename": code_filename,
                    "language": code_data.get("language", "python"),
                    "lines": code_data.get("lines", []),
                    "highlight_lines": code_data.get("highlight_lines", [2, 3]),
                    "trace_register": code_data.get("trace_register", "⚡ ACTIVE STATE TRACE"),
                    "delta_badge": code_data.get("explanation", "⚡ ZERO OVERHEAD HARDWARE KERNEL")[:52]
                }
                b["visual_blueprint"] = {
                    "layout": "chalkboard_code_block",
                    "title": code_params["title"],
                    "sub": code_params["sub"],
                    "params": code_params
                }
                b["motif_params"] = code_params
                used_layouts.add("chalkboard_code_block")
                print(f"   ✨ Beat {b_id}: Assigned 'chalkboard_code_block' ({code_filename})")
                continue

            # -------------------------------------------------------------
            # NARRATIVE BEATS (1, 2, 4, and 3 without paper figure):
            # Composable Visual Blueprint (Visual Engine 4.0)
            # -------------------------------------------------------------
            blueprint = b.get("visual_blueprint")
            # The scriptwriter's layout is "stale" when the last two videos used it for the same role.
            stale_layout = None
            if isinstance(blueprint, dict) and blueprint.get("layout"):
                if _recent_role_layouts(history, roles.get(b_id, ""), 2).count(blueprint["layout"]) >= 2:
                    stale_layout = blueprint["layout"]
            figure_layouts = ("paper_figure", "paper_architecture_figure", "arxiv_figure", "official_figure")
            # A scriptwriter-chosen figure layout without a real figure for this beat would render
            # an empty frame; the real figure (if any) is placed on figure_beat_id above.
            orphan_figure = isinstance(blueprint, dict) and blueprint.get("layout") in figure_layouts
            if (
                not blueprint or not isinstance(blueprint, dict) or not blueprint.get("layout")
                or blueprint.get("layout") in used_layouts
                or orphan_figure
                or stale_layout
                or not self._numeric_layout_has_data(blueprint, verified_benchmark, verified_code)
            ):
                avoid = set(used_layouts) | ({stale_layout} if stale_layout else set())
                avoid |= {l for other, l in reserved_by_beat.items() if other != b_id}
                synthesized = self.synthesize_visual_blueprint(
                    b, topic, b_id, used_layouts=avoid, verified_benchmark=verified_benchmark,
                    verified_code=spec.get("code_snippet") if verified_code else None
                )
                if stale_layout and not orphan_figure and synthesized.get("layout") == "pipeline_stages" and blueprint.get("layout") not in used_layouts:
                    pass  # no better alternative: keep the scriptwriter's choice
                else:
                    if stale_layout:
                        print(f"   🔁 Beat {b_id}: '{stale_layout}' was used for this role in the last 2 videos; switched to '{synthesized.get('layout')}'")
                    blueprint = synthesized
                    b["visual_blueprint"] = blueprint

            layout = blueprint.get("layout", "pipeline_stages")
            used_layouts.add(layout)
            params = blueprint.get("params", {})
            # Flatten top-level blueprint metadata into params for the composition
            composition_params = {
                "layout": layout,
                "title": trim_words(str(blueprint.get("title") or topic).upper(), 40),
                "sub": trim_words(str(blueprint.get("sub") or b.get("visual_focus", "")), 70),
                "accent_color": blueprint.get("accent_color", "#38BDF8"),
            }
            # Merge any explicit sub-params
            for k, v in blueprint.items():
                if k not in ["layout", "title", "sub", "accent_color", "params"]:
                    composition_params[k] = v
            if isinstance(params, dict):
                composition_params.update(params)

            # Map mis-named / empty params onto the diagram's real label slots and fill
            # the rest from the beat, so the diagram never shows its built-in demo labels.
            label_params, filled = normalize_layout_params(layout, composition_params, b, topic)
            composition_params.update(label_params)
            if filled:
                print(f"   🏷️ Beat {b_id}: filled diagram labels from the beat: {', '.join(filled)}")
            if isinstance(blueprint.get("params"), dict):
                # keep the scene's later params merge consistent with the normalized labels
                blueprint["params"] = {k: v for k, v in label_params.items()
                                       if k not in ("layout", "title", "sub", "accent_color")}

            b["motif_type"] = "visual_composition"
            b["motif_params"] = composition_params
            b["kinetic_action"] = "blueprint_transform"
            print(f"   ✨ Beat {b_id}: Assigned Composable Visual Blueprint '{layout}' ({composition_params.get('title')})")

        if not self._is_tech_news(spec):
            self._apply_gallery_variety(beats, roles, history, topic)

        layouts = {}
        for i, b in enumerate(beats):
            bid = b.get("beat_id", i + 1)
            if bid <= 5:
                layouts[str(bid)] = (b.get("visual_blueprint") or {}).get("layout") or b.get("motif_type")
        spec["visual_plan"] = {
            "layouts": layouts,
            "role_layouts": {roles.get(int(k), k): v for k, v in layouts.items() if v},
            "figure_beat": figure_beat_id,
            "figure_role": roles.get(figure_beat_id) if figure_beat_id else None,
            "code_beat": code_beat_id,
        }
        spec["script_driven_visuals"] = True
        return spec

    # Layouts that carry this paper's own material (its figure, its code, its numbers) are
    # never swapped for a gallery design.
    PROTECTED_LAYOUTS = {"paper_figure", "paper_architecture_figure", "arxiv_figure", "official_figure",
                         "chalkboard_code_block", "chalkboard_code", "code_block", "code_execution_trace",
                         "syntax_code_block"} | NUMERIC_LAYOUTS
    GALLERY_RECENT_VIDEOS = int(os.getenv("GALLERY_RECENT_VIDEOS", "4"))   # 4 uploads = one day
    GALLERY_ACCENTS = ["#38BDF8", "#34D399", "#F59E0B", "#A78BFA", "#FB7185"]

    def _apply_gallery_variety(self, beats, roles, history, topic) -> None:
        """
        Swap a beat's diagram for a design from the 100+ diagram gallery when the diagram
        appeared in any of the last few videos, repeats within this video, or is the generic
        pipeline fallback. GALLERY_MODE=off disables this; GALLERY_MODE=always swaps every
        eligible beat.
        """
        mode = os.getenv("GALLERY_MODE", "auto").strip().lower()
        if mode == "off":
            return
        try:
            from manim_engine.primitives.diagram_gallery import GALLERY
            from pipeline.gallery_picker import (_beat_text, gallery_blueprint, history_ages, keyword_score,
                                                 pick_gallery_design)
        except Exception as e:
            print(f"⚠️ Diagram gallery unavailable ({e}); keeping built-in diagrams.")
            return
        recent = set()
        for h in history[-self.GALLERY_RECENT_VIDEOS:]:
            recent |= set((h.get("layouts") or {}).values())
        design_age, family_age = history_ages(history)
        layout_age = {}   # any layout -> videos since it was last used (1 = previous video)
        for ago, h in enumerate(reversed(history), start=1):
            for l in (h.get("layouts") or {}).values():
                layout_age.setdefault(l, ago)
        used_families = set()
        seen_here = []
        for b in beats:
            bp = b.get("visual_blueprint") or {}
            if isinstance(bp, dict) and bp.get("layout") in GALLERY:
                used_families.add(GALLERY[bp["layout"]].family)

        # Pass 1 (in beat order): which beats keep their diagram, which need a fresh one.
        to_swap = []
        for i, b in enumerate(beats):
            bid = b.get("beat_id", i + 1)
            if bid > 5:
                continue
            bp = b.get("visual_blueprint") if isinstance(b.get("visual_blueprint"), dict) else {}
            layout = bp.get("layout") or b.get("motif_type")
            if layout in self.PROTECTED_LAYOUTS or (layout in GALLERY and layout not in seen_here):
                seen_here.append(layout)
                continue
            if layout in recent:
                why = "recent videos used it"
            elif layout in seen_here:
                why = "repeat in this video"
            elif not layout or layout not in BLUEPRINT_COMPOSITION_REGISTRY or layout == "pipeline_stages":
                why = "generic fallback"
            elif mode == "always":
                why = "GALLERY_MODE=always"
            else:
                seen_here.append(layout)
                continue
            to_swap.append((b, bid, bp, layout, why))

        # Pass 2: the beats with the clearest topic pick first, so a beat that is plainly about
        # a feedback loop gets the loop picture even if an earlier beat also mentions feedback.
        def clarity(item):
            b = item[0]
            return -max((keyword_score(d.keywords, _beat_text(b), focus=str(b.get("visual_focus") or "").lower())
                         for d in GALLERY.values()), default=0.0)
        for b, bid, bp, layout, why in sorted(to_swap, key=clarity):
            role = roles.get(bid, "how_it_works")
            key = pick_gallery_design(b, role, design_age, family_age, used_families, self._seed, bid)
            # When every fitting gallery design was also seen lately, keep whichever picture
            # was seen longer ago (unless the current one repeats inside this video).
            current_ok = layout in BLUEPRINT_COMPOSITION_REGISTRY and layout != "pipeline_stages" and layout not in seen_here
            if not key or (mode != "always" and current_ok and key in design_age
                           and layout_age.get(layout, 10 ** 6) > design_age[key]):
                seen_here.append(layout)
                continue
            title = trim_words(str(bp.get("title") or b.get("headline") or GALLERY[key].defaults[0]).upper(), 40)
            sub = trim_words(str(b.get("visual_focus") or bp.get("sub") or GALLERY[key].describes), 70)
            accent = self.GALLERY_ACCENTS[(self._seed + bid) % len(self.GALLERY_ACCENTS)]
            new_bp = gallery_blueprint(key, b, title, sub, accent, topic)
            b["visual_blueprint"] = new_bp
            b["motif_type"] = "visual_composition"
            b["motif_params"] = {"layout": key, "title": title, "sub": sub, "accent_color": accent,
                                 **new_bp["params"]}
            b["kinetic_action"] = "blueprint_transform"
            used_families.add(GALLERY[key].family)
            seen_here.append(key)
            print(f"   🖼️ Beat {bid}: '{layout}' -> gallery design '{key}' ({why}; labels {new_bp['params']['labels']})")

    def _choose_figure_beat(self, beats, roles, paper_figures, history, proof_beat_id):
        """Pick the beat (and figure) where the paper's own figure fits best, by caption overlap."""
        if not paper_figures:
            return None, None
        recent_roles = [h.get("figure_role") for h in history[-2:]]
        best = None
        for i, b in enumerate(beats):
            bid = b.get("beat_id", i + 1)
            role = roles.get(bid)
            if bid > 5 or bid == proof_beat_id or role not in ("stakes", "key_idea", "how_it_works"):
                continue
            words = _caption_words(f"{b.get('text', '')} {b.get('visual_focus', '')}")
            for fig in paper_figures:
                if not isinstance(fig, dict):
                    continue
                cap = _caption_words(f"{fig.get('caption', '')} {fig.get('stem', '')}")
                score = 2.0 * len(words & cap)
                score += {"key_idea": 1.0, "how_it_works": 0.6, "stakes": 0.2}.get(role, 0.0)
                if recent_roles.count(role) >= 2:
                    score -= 1.5
                score += ((self._seed >> (bid % 16)) & 3) * 0.1  # deterministic tie-break per video
                if best is None or score > best[0]:
                    best = (score, bid, fig)
        return (best[1], best[2]) if best else (None, None)

    @staticmethod
    def _choose_code_beat(roles, figure_beat_id, proof_beat_id):
        for want in ("how_it_works", "key_idea", "stakes"):
            for bid, role in sorted(roles.items()):
                if role == want and bid <= 5 and bid not in (figure_beat_id, proof_beat_id):
                    return bid
        return None
