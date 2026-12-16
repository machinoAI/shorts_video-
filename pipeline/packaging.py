"""
Packaging for every upload: title, description, hashtags, tags, captions, pinned comment.

Why this module exists
----------------------
The old packaging produced "<Paper> Explained #Shorts" for 46 of the last 50 uploads,
gave every part of a 5-part series the same title (NeRF x3, BERT x2, ...), sorted
hashtags alphabetically (so the three shown above the title were always the generic
#AIResearch #ComputerScience #DeepLearning) and pasted 15-20 hashtags into Instagram,
which now accepts at most 5.

Platform rules this module follows (checked December 2026)
-----------------------------------------------------------
* YouTube: up to three description hashtags are shown by the title; more than 60
  hashtags and YouTube ignores all of them. We use 3-5, most specific first.
* YouTube Shorts: the title is not shown in the Shorts player, but it is what search,
  the channel page and browse surfaces use. Keep it <= 50 chars (mobile lint), lead with
  the subject, no ALL CAPS, no hype words. "#Shorts" is not required.
* Instagram: hard limit of 5 hashtags per Reel since December 2025; keyword-first caption.
* Search on YouTube / TikTok / Instagram reads speech and on-screen text, so the same
  keyword should appear in the hook narration, the on-screen hook, the title and the
  first line of the description.

Everything here is deterministic and offline. The scriptwriter can supply a
`packaging` block (see SCRIPT_DIRECTIVES); this module validates it, scores it and fills
gaps. It never invents numbers: a title digit must appear in the script or paper text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TITLE_MAX_CHARS = 50          # pipeline.youtube_publisher.MOBILE_SHORTS_MAX_CHARS
TITLE_MIN_CHARS = 18
YOUTUBE_HASHTAGS = 4          # 3 shown by the title + 1 supporting
INSTAGRAM_HASHTAGS = 5        # platform hard limit
X_HASHTAGS = 2
LINKEDIN_HASHTAGS = 3
YOUTUBE_TAGS_CHAR_BUDGET = 480  # API limit is 500 incl. quotes/commas

HYPE_WORDS = {
    "insane", "crazy", "shocking", "shocks", "destroys", "destroyed", "mindblowing",
    "mind-blowing", "revolutionary", "revolutionize", "revolutionizes", "gamechanger",
    "game-changer", "game-changing", "unbelievable", "epic", "ultimate", "secret",
    "everything", "nobody", "killed", "kills", "dead", "insanely",
}
GENERIC_TITLE_PATTERNS = [
    r"\bexplained\b\s*(#shorts)?\s*$",
    r"^(the|a|an)\s+\w+\s+explained",
    r"\bdeep dive\b",
    r"\boverview\b",
]
STOP = {"the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are", "with",
        "how", "why", "what", "this", "that", "it", "its", "by", "from", "at", "as", "vs"}

# Topic hashtags per domain / category, most specific first. CamelCase, no spaces.
DOMAIN_HASHTAGS: Dict[str, List[str]] = {
    "multimodal_diffusion": ["DiffusionModels", "GenerativeAI", "ComputerVision"],
    "hardware_efficiency": ["GPU", "LLMInference", "DeepLearning"],
    "robotics_tamp": ["Robotics", "EmbodiedAI", "RobotLearning"],
    "neural_sae": ["Interpretability", "LLM", "DeepLearning"],
    "neural_attention": ["Transformers", "LLM", "DeepLearning"],
    "neural_moe": ["MixtureOfExperts", "LLM", "DeepLearning"],
    "algorithmic_search": ["ReinforcementLearning", "AI", "DeepLearning"],
    "quantitative_benchmark": ["AIBenchmarks", "LLM", "MachineLearning"],
    "rag_architectures": ["RAG", "LLM", "MachineLearning"],
    "reasoning_models": ["Reasoning", "LLM", "MachineLearning"],
}
KEYWORD_HASHTAGS: List[Tuple[Tuple[str, ...], List[str]]] = [
    (("diffusion", "denois", "image generation", "video generation"), ["DiffusionModels", "GenerativeAI"]),
    (("nerf", "radiance field", "gaussian splat", "3d reconstruction", "view synthesis"), ["ComputerVision", "3DReconstruction"]),
    (("robot", "humanoid", "locomotion", "manipulation", "embodied"), ["Robotics", "EmbodiedAI"]),
    (("humanoid",), ["Humanoid"]),
    (("retrieval", "rag", "retriever"), ["RAG", "LLM"]),
    (("attention", "transformer"), ["Transformers"]),
    (("reinforcement", " rl ", "policy gradient", "q-learning", "reward"), ["ReinforcementLearning"]),
    (("vision", "image", "convolution", "cnn", "pixel"), ["ComputerVision"]),
    (("language model", "llm", "gpt"), ["LLM", "NLP"]),
    (("gpu", "kernel", "cuda", "memory bandwidth", "kv cache", "quantiz"), ["GPU", "LLMInference"]),
    (("agent", "tool use", "planning"), ["AIAgents"]),
    (("mixture of experts", "moe"), ["MixtureOfExperts"]),
    (("interpretab", "sparse autoencoder"), ["Interpretability"]),
    (("deepseek",), ["DeepSeek"]),
]
UMBRELLA_HASHTAGS = ["AI", "MachineLearning"]


# ----------------------------------------------------------------------------- helpers

def _calm_case(text: str) -> str:
    """'NEURAL RADIANCE FIELDS: THE 3D GENESIS' -> 'Neural Radiance Fields: The 3D Genesis'."""
    t = str(text or "").strip()
    letters = [c for c in t if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        return " ".join(w if (len(w) <= 4 and w.isupper() and len(t.split()) > 1 and w in ("AI", "LLM", "GPU", "RL", "RAG", "MOE", "CNN", "GAN", "VAE")) else w.capitalize() for w in t.split())
    return t


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _words(text: str) -> List[str]:
    return [w for w in _norm(text).split() if w]


def _content_words(text: str) -> set:
    return {w for w in _words(text) if w not in STOP and len(w) > 1}


def _numbers(text: str) -> List[str]:
    return [n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", str(text or ""))]


def _spec_source_text(spec: Dict[str, Any], extra: Iterable[str] = ()) -> str:
    """Everything a packaging line may draw numbers from: narration + paper material."""
    parts: List[str] = [str(spec.get("title", "")), str(spec.get("topic", ""))]
    for b in spec.get("beats", []) or []:
        if isinstance(b, dict):
            parts.append(str(b.get("text", "")))
    for key in ("abstract", "paper_excerpts", "angle"):
        if isinstance(spec.get(key), str):
            parts.append(spec[key])
    meta = spec.get("metadata") if isinstance(spec.get("metadata"), dict) else {}
    parts.extend(str(v) for v in meta.values() if isinstance(v, (str, int, float)))
    parts.extend(str(e) for e in extra)
    return "\n".join(parts)


def to_hashtag(label: str) -> Optional[str]:
    """'Flash Attention 3' -> '#FlashAttention3'; keeps acronyms; drops junk."""
    raw = re.sub(r"^#+", "", str(label or "").strip())
    if not raw:
        return None
    if re.fullmatch(r"[A-Za-z0-9]+", raw) and not raw.islower() and not raw.isupper():
        tag = raw  # already CamelCase-ish
    else:
        pieces = re.split(r"[^A-Za-z0-9]+", raw)
        tag = "".join(p if (p.isupper() or any(c.isupper() for c in p[1:])) else p[:1].upper() + p[1:]
                      for p in pieces if p)
    if not tag or len(tag) > 30 or tag.isdigit():
        return None
    return "#" + tag


def _dedupe_hashtags(tags: Iterable[Optional[str]]) -> List[str]:
    seen, out = set(), []
    for t in tags:
        if not t:
            continue
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


# ----------------------------------------------------------------------------- subject

def subject_name(spec: Dict[str, Any]) -> str:
    """Short name of the thing the video is about ('NeRF', 'FlashAttention-3')."""
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    meta = spec.get("metadata") if isinstance(spec.get("metadata"), dict) else {}
    for cand in (packaging.get("subject"), spec.get("model_name"), meta.get("model_a")):
        if isinstance(cand, str) and 1 < len(cand.strip()) <= 40 and not cand.strip().startswith("<"):
            return re.split(r"\s+/\s+|\s+\+\s+", cand.strip())[0][:32]
    title = str(spec.get("paper_title") or spec.get("title") or spec.get("id") or "AI").strip()
    head = re.split(r"[:—–|]| - ", title)[0].strip()
    # "Neural Radiance Fields (NeRF)" -> "NeRF"
    m = re.search(r"\(([A-Za-z][A-Za-z0-9\-]{1,15})\)", head)
    if m:
        return m.group(1)
    words = head.split()
    if len(head) > 32:
        head = " ".join(words[:4])
    return head or "AI"


def series_part(spec: Dict[str, Any]) -> Optional[str]:
    """'2/5' style part marker from the topic queue, or the 'Part N' in the title."""
    candidates = [spec.get("part")]
    if isinstance(spec.get("series_meta"), dict):
        candidates.append(spec["series_meta"].get("part"))
    for part in candidates:
        if isinstance(part, str) and re.fullmatch(r"\s*\d+\s*/\s*\d+\s*", part):
            return part.replace(" ", "")
    m = re.search(r"\bpart\s*(\d+)\b", f"{spec.get('title', '')} {spec.get('topic', '')}", re.I)
    return m.group(1) if m else None


# ----------------------------------------------------------------------------- history

def load_title_history(extra_paths: Sequence[Path] = ()) -> List[str]:
    """Titles already published (analytics ledger + digest history)."""
    titles: List[str] = []
    paths = [PROJECT_ROOT / "public" / "analytics_retention_ledger.json",
             PROJECT_ROOT / "pipeline" / "digest_history.json", *extra_paths]
    for p in paths:
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        stack = [data]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for k, v in cur.items():
                    if k in ("title", "youtube_title", "published_title") and isinstance(v, str):
                        titles.append(v)
                    elif isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(cur, list):
                stack.extend(cur)
    return titles


def _too_similar(title: str, history: Sequence[str]) -> bool:
    a = _content_words(re.sub(r"#\w+", "", title))
    if not a:
        return False
    for h in history:
        b = _content_words(re.sub(r"#\w+", "", h))
        if not b:
            continue
        if a == b or len(a & b) / max(1, len(a | b)) >= 0.75:
            return True
    return False


# ----------------------------------------------------------------------------- titles

def score_title(title: str, spec: Dict[str, Any], history: Sequence[str] = (),
                source_text: Optional[str] = None) -> Tuple[int, List[str]]:
    """0-100 score plus reasons. Hard failures return a negative score."""
    t = str(title or "").strip()
    reasons: List[str] = []
    if not t:
        return -100, ["empty"]
    n = len(t)
    if n > TITLE_MAX_CHARS:
        return -50, [f"{n} chars > {TITLE_MAX_CHARS}"]
    if n < TITLE_MIN_CHARS:
        return -40, [f"{n} chars < {TITLE_MIN_CHARS}"]
    lowered = t.lower()
    hype = [w for w in _words(t) if w in HYPE_WORDS]
    if hype:
        return -60, [f"hype words: {', '.join(hype)}"]
    src = source_text if source_text is not None else _spec_source_text(spec)
    src_nums = set(_numbers(src))
    bad = [x for x in _numbers(t) if x not in src_nums and not re.fullmatch(r"(19|20)\d\d", x)]
    if bad:
        return -80, [f"number not in script/paper: {', '.join(bad)}"]
    if history and _too_similar(t, history):
        return -70, ["too similar to a published title"]

    score = 60
    subj = subject_name(spec)
    subj_words = _content_words(subj)
    title_words = _content_words(t)
    if subj_words and subj_words <= title_words:
        score += 15
        reasons.append("names the subject")
        if _words(t)[: len(_words(subj)) + 2] and _words(subj)[0] in _words(t)[:4]:
            score += 5
            reasons.append("subject near the front")
    else:
        score -= 15
        reasons.append("subject missing")
    caps = [w for w in t.split() if len(w) > 5 and w.isupper() and not any(c.isdigit() for c in w)]
    if caps:
        score -= 10 * len(caps)
        reasons.append("shouting")
    if any(re.search(p, lowered) for p in GENERIC_TITLE_PATTERNS):
        score -= 15
        reasons.append("generic 'X Explained' pattern")
    # Directional (small) effects from 2026 Shorts title studies: number-led and "why" titles.
    if re.match(r"^\d", t):
        score += 8
        reasons.append("number-led")
    elif lowered.startswith("why "):
        score += 6
        reasons.append("why-question")
    if re.search(r"\b(vs\.?|instead of|without|not)\b", lowered):
        score += 4
        reasons.append("contrast")
    if re.search(r"\byou(r)?\b", lowered):
        score += 2
    if "#shorts" in lowered:
        score -= 3  # wastes characters; Shorts are detected from format
    if 28 <= n <= 46:
        score += 5
    return max(0, min(100, score)), reasons


def _fit(text: str, limit: int = TITLE_MAX_CHARS) -> Optional[str]:
    """Normalise whitespace; return None when it does not fit (never cut mid-phrase)."""
    t = re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".")
    return t if 0 < len(t) <= limit else None


GENERIC_FALLBACKS = ("How {subj} Actually Works", "What {subj} Changed in AI")


def fallback_title_candidates(spec: Dict[str, Any]) -> List[str]:
    """Deterministic candidates built from the spec when the scriptwriter gave none."""
    subj = subject_name(spec)
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    meta = spec.get("metadata") if isinstance(spec.get("metadata"), dict) else {}
    out: List[str] = []
    q = packaging.get("viewer_question")
    if isinstance(q, str) and q.strip():
        out.append(_fit(q.strip().rstrip("?") + "?"))
    angle = spec.get("angle")
    if not angle and isinstance(spec.get("editorial_notes"), dict):
        angle = spec["editorial_notes"].get("suggested_everyday_analogy")
    title = str(spec.get("title", ""))
    letters = [c for c in title if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) < 0.6:
        out.append(_fit(title))  # the scriptwriter's display title, when it is not shouting
    if ":" in title:
        tail = title.split(":", 1)[1].strip()
        tail = re.sub(r"^part\s*\d+\s*[-:]\s*", "", tail, flags=re.I)
        if tail:
            out.append(_fit(f"{subj}: {tail}"))
    if isinstance(angle, str) and angle.strip():
        first = re.split(r"[.;:]", angle.strip())[0]
        out.append(_fit(f"{subj}: {first}"))
    sol = meta.get("solution_title")
    if isinstance(sol, str) and sol.strip() and not sol.strip().startswith("<"):
        out.append(_fit(f"How {subj} Uses {sol.strip().title()}"))
    bott = meta.get("bottleneck_title")
    if isinstance(bott, str) and bott.strip() and not bott.strip().startswith("<"):
        out.append(_fit(f"Why {subj} Beat the {bott.strip().title()}"))
    out.extend(_fit(g.format(subj=subj)) for g in GENERIC_FALLBACKS)
    return [o for o in out if o]


def choose_title(spec: Dict[str, Any], history: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Pick the best grounded, non-duplicate title. Returns {title, score, reasons, ranked}."""
    history = list(history) if history is not None else load_title_history()
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    subj = subject_name(spec)
    generic = {_norm(g.format(subj=subj)) for g in GENERIC_FALLBACKS}
    cands: List[Tuple[str, int]] = []
    for c in packaging.get("title_candidates") or []:
        if isinstance(c, str) and c.strip():
            cands.append((re.sub(r"\s*#shorts\b", "", c, flags=re.I).strip(), 5))
    for c in fallback_title_candidates(spec):
        cands.append((c, -12 if _norm(c) in generic else 0))
    src = _spec_source_text(spec)
    ranked = []
    seen = set()
    for c, bonus in cands:
        key = _norm(c)
        if not key or key in seen:
            continue
        seen.add(key)
        s, why = score_title(c, spec, history, source_text=src)
        if s >= 0:
            s = max(0, min(100, s + bonus))
            if bonus > 0:
                why = why + ["written for this paper"]
            elif bonus < 0:
                why = why + ["generic fallback"]
        ranked.append({"title": c, "score": s, "reasons": why})
    ranked.sort(key=lambda r: r["score"], reverse=True)
    best = ranked[0] if ranked and ranked[0]["score"] >= 0 else None
    if best is None:
        # Everything failed (e.g. all duplicates): make the subject + part unique.
        part = series_part(spec)
        t = _fit(f"{subj}, Part {part}" if part else f"{subj} in One Minute") or subj[:TITLE_MAX_CHARS]
        best = {"title": t, "score": 0, "reasons": ["fallback"]}
    return {**best, "ranked": ranked[:8]}


# ----------------------------------------------------------------------------- hashtags & tags

def topic_hashtags(spec: Dict[str, Any]) -> List[str]:
    """Ordered candidates: subject, scriptwriter's topic tags, domain, keywords, umbrella."""
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    subj = subject_name(spec)
    # A subject only makes a useful hashtag when it is a name, not a headline.
    out: List[Optional[str]] = [to_hashtag(subj) if len(subj.split()) <= 3 and len(subj) <= 22 else None]
    for t in packaging.get("topic_hashtags") or []:
        out.append(to_hashtag(t))
    title_blob = _norm(" ".join([str(spec.get("title", "")), str(spec.get("paper_title", "")), str(spec.get("id", ""))]))
    beats_blob = _norm(" ".join(str(b.get("text", "")) for b in spec.get("beats", []) or [] if isinstance(b, dict)))
    for keys, tags in KEYWORD_HASHTAGS:
        hits_title = sum(len(re.findall(rf"\b{re.escape(k.strip())}", title_blob)) for k in keys)
        hits_beats = sum(len(re.findall(rf"\b{re.escape(k.strip())}", beats_blob)) for k in keys)
        if hits_title or hits_beats >= 2:
            out.extend(to_hashtag(t) for t in tags)
    domain = str(spec.get("domain_taxonomy") or "")
    out.extend(to_hashtag(t) for t in DOMAIN_HASHTAGS.get(domain, []))
    out.extend(to_hashtag(t) for t in UMBRELLA_HASHTAGS)
    tags = _dedupe_hashtags(out)
    # Hashtags longer than the subject itself rarely get searched; keep it tidy.
    return [t for t in tags if 2 <= len(t) <= 26]


def hashtags_for(spec: Dict[str, Any], platform: str = "youtube") -> List[str]:
    tags = topic_hashtags(spec)
    limit = {"youtube": YOUTUBE_HASHTAGS, "instagram": INSTAGRAM_HASHTAGS,
             "x": X_HASHTAGS, "linkedin": LINKEDIN_HASHTAGS}.get(platform, YOUTUBE_HASHTAGS)
    return tags[:limit]


def youtube_tags(spec: Dict[str, Any], title: str) -> List[str]:
    """Search-phrase tags (not hashtags) within YouTube's 500-character budget."""
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    subj = subject_name(spec)
    raw: List[str] = []
    for k in (packaging.get("search_keyword"), subj, f"{subj} explained", f"how {subj} works",
              spec.get("paper_title"), str(spec.get("title", "")).split(":")[0]):
        if isinstance(k, str) and k.strip():
            raw.append(_calm_case(k.strip()))
    for k in packaging.get("search_phrases") or []:
        if isinstance(k, str):
            raw.append(k.strip())
    raw += [h.lstrip("#") for h in topic_hashtags(spec)]
    seen, out, used = set(), [], 0
    for tag in raw:
        tag = re.sub(r"[<>\"]", "", tag)[:100].strip()
        key = tag.lower()
        if not tag or key in seen:
            continue
        cost = len(tag) + (2 if " " in tag else 0) + 1
        if used + cost > YOUTUBE_TAGS_CHAR_BUDGET:
            break
        seen.add(key)
        out.append(tag)
        used += cost
    return out


# ----------------------------------------------------------------------------- description

def description_first_line(spec: Dict[str, Any]) -> str:
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    for k in ("description_first_line", "takeaway"):
        v = packaging.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    beats = [b for b in spec.get("beats", []) or [] if isinstance(b, dict) and b.get("text")]
    subj = subject_name(spec)
    if len(beats) >= 3:
        return f"{subj} in under a minute: {beats[2]['text'].strip()}"
    if beats:
        return beats[0]["text"].strip()
    return f"How {subj} works."


def paper_credit(spec: Dict[str, Any]) -> Optional[str]:
    title = spec.get("paper_title") or (spec.get("title") if spec.get("arxiv_id") else None)
    arxiv_id = spec.get("arxiv_id")
    if not arxiv_id:
        m = re.search(r"\b(\d{4}\.\d{4,5})\b", f"{spec.get('id', '')} {spec.get('arxiv_url', '')}")
        arxiv_id = m.group(1) if m else None
    if not (title or arxiv_id):
        return None
    authors = spec.get("authors") if isinstance(spec.get("authors"), list) else []
    who = ""
    if authors:
        who = f" by {authors[0]}" + (" et al." if len(authors) > 1 else "")
    url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ""
    line = f"📄 Paper: {_calm_case(title) if title else arxiv_id}{who}"
    return line + (f"\n{url}" if url else "")


def build_description(spec: Dict[str, Any], title: str, hashtags: Sequence[str],
                      channel: Dict[str, str], source_block: Optional[str] = None,
                      chapters: Optional[str] = None) -> str:
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    lines: List[str] = [description_first_line(spec)]
    takeaway = packaging.get("takeaway")
    if isinstance(takeaway, str) and takeaway.strip() and takeaway.strip() != lines[0]:
        lines += ["", takeaway.strip()]
    q = packaging.get("viewer_question")
    if isinstance(q, str) and q.strip():
        lines += ["", f"Question this answers: {q.strip()}"]
    credit = source_block or paper_credit(spec)
    if credit:
        lines += ["", credit]
    series = spec.get("series")
    part = series_part(spec)
    if isinstance(series, str) and series.strip():
        lines += ["", f"📚 Series: {series.strip()}" + (f" (part {part})" if part else "")]
    if chapters:
        lines += ["", "⏱️ Chapters", chapters]
    if channel:
        lines += ["", f"▶ More AI papers in plain English: {channel.get('url', '')}".rstrip()]
    if hashtags:
        lines += ["", " ".join(hashtags)]
    return "\n".join(lines).strip()


def pinned_comment(spec: Dict[str, Any], fallback: Optional[str] = None) -> str:
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    q = packaging.get("pinned_comment_question")
    if isinstance(q, str) and 10 <= len(q.strip()) <= 220:
        return q.strip()
    subj = subject_name(spec)
    return fallback or f"Where would {subj} break first in a real project? Best answer gets a follow-up video. 👇"


# ----------------------------------------------------------------------------- instagram / x

def instagram_caption(spec: Dict[str, Any], body: Optional[str] = None) -> Dict[str, str]:
    """Keyword-first caption + at most 5 hashtags."""
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else {}
    first = packaging.get("search_keyword") or subject_name(spec)
    line1 = description_first_line(spec)
    if _norm(first) not in _norm(line1):
        line1 = f"{first}: {line1}"
    caption = body.strip() if isinstance(body, str) and body.strip() else line1
    if _norm(first) not in _norm(caption[:125]):
        caption = f"{line1}\n\n{caption}"
    return {"caption": caption, "hashtags": " ".join(hashtags_for(spec, "instagram"))}


def limit_hashtags(text: str, limit: int) -> str:
    """Keep the first `limit` hashtags in a block of text, drop the rest."""
    count = 0

    def _keep(m: "re.Match[str]") -> str:
        nonlocal count
        count += 1
        return m.group(0) if count <= limit else ""

    out = re.sub(r"#[A-Za-z0-9_]+", _keep, text or "")
    return re.sub(r"[ \t]{2,}", " ", out).strip()
