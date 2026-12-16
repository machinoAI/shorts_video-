"""
Paper excerpts for the scriptwriter.

The scriptwriter used to see only the title and abstract. Abstracts rarely contain the
concrete mechanism or the comparison that makes a good Beat 4/5, so scripts drifted
into vague claims ("demolished prior benchmarks") or invented ones. This module pulls a
compact, plain-text digest from the arXiv LaTeX source the pipeline already downloads
for figure extraction: the introduction's opening, the method section's opening,
result sentences that carry numbers, the conclusion, and figure/table captions.

The digest is added to arxiv_meta["paper_excerpts"]; pipeline.grounding counts it as
paper material, so numbers quoted from it pass the numeric grounding guard.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

MAX_CHARS = int(os.getenv("PAPER_EXCERPT_MAX_CHARS", "7000"))

SECTION_RE = re.compile(r"\\(section|subsection)\*?\{([^}]*)\}")
CAPTION_RE = re.compile(r"\\caption\{")


def _read_tex_files(source_dir: Path) -> str:
    files = sorted(source_dir.rglob("*.tex"), key=lambda p: p.stat().st_size, reverse=True)
    if not files:
        return ""
    main = next((f for f in files if "\\begin{document}" in f.read_text(errors="ignore")), files[0])
    text = main.read_text(errors="ignore")

    # Inline \input{...} / \include{...} one level deep.
    def _inline(m: "re.Match[str]") -> str:
        name = m.group(2).strip()
        cand = (main.parent / name)
        for c in (cand, cand.with_suffix(".tex")):
            try:
                if c.is_file() and source_dir.resolve() in c.resolve().parents:
                    return c.read_text(errors="ignore")
            except Exception:
                continue
        return ""

    return re.sub(r"\\(input|include)\{([^}]*)\}", _inline, text)


def _balanced(text: str, start: int) -> str:
    """Contents of the {...} group that opens at text[start-1]."""
    depth, i = 1, start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i - 1]


def latex_to_plain(tex: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", tex)                                   # comments
    t = re.sub(r"\\begin\{(figure|table|algorithm|equation|align)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", " [equation] ", t, flags=re.S)
    t = re.sub(r"\$([^$]{1,80})\$", r"\1", t)                              # short inline math -> text
    t = re.sub(r"\\(cite|citep|citet|ref|eqref|label|footnote|url)\*?(\[[^\]]*\])?\{[^}]*\}", "", t)
    t = re.sub(r"\\(textbf|textit|emph|texttt|mathrm|mathbf|text|underline)\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)                    # remaining commands
    t = re.sub(r"[{}~]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _sections(tex: str) -> List[Dict[str, str]]:
    body = tex.split("\\begin{document}", 1)[-1]
    marks = list(SECTION_RE.finditer(body))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        out.append({"title": m.group(2).strip(), "level": m.group(1), "body": body[m.end():end]})
    return out


def _first_sentences(text: str, max_chars: int) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    out, used = [], 0
    for s in sents:
        if used + len(s) > max_chars:
            break
        out.append(s)
        used += len(s) + 1
    return " ".join(out)


def _numeric_sentences(text: str, max_chars: int) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    keep = [s for s in sents if re.search(r"\d", s) and re.search(
        r"(%|×|x\b|times|faster|fewer|less|more|improv|outperform|accuracy|speed|reduc|BLEU|F1|top-1|score|error)",
        s, re.I) and 40 <= len(s) <= 400]
    out, used = [], 0
    for s in keep:
        if used + len(s) > max_chars:
            break
        out.append(s)
        used += len(s) + 1
    return " ".join(out)


def _captions(tex: str, max_chars: int) -> List[str]:
    caps, used = [], 0
    for m in CAPTION_RE.finditer(tex):
        c = latex_to_plain(_balanced(tex, m.end()))
        if len(c) < 20:
            continue
        c = c[:260]
        if used + len(c) > max_chars:
            break
        caps.append(c)
        used += len(c)
    return caps


def extract_paper_excerpts(source_dir: Path, max_chars: int = MAX_CHARS) -> Optional[str]:
    """Plain-text digest of a LaTeX source folder, or None when nothing usable is found."""
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        return None
    tex = _read_tex_files(source_dir)
    if not tex:
        return None
    secs = _sections(tex)

    def find(*keys: str) -> Optional[Dict[str, str]]:
        for s in secs:
            if s["level"] == "section" and any(k in s["title"].lower() for k in keys):
                return s
        return None

    budget = max_chars
    parts: List[str] = []

    def add(label: str, text: str, share: float) -> None:
        nonlocal budget
        if not text:
            return
        limit = int(max_chars * share)
        chunk = text[:limit]
        if chunk and budget > 0:
            chunk = chunk[:budget]
            parts.append(f"[{label}] {chunk}")
            budget -= len(chunk)

    intro = find("introduction")
    method = find("method", "approach", "model", "architecture", "framework", "our ")
    results = find("experiment", "result", "evaluation")
    concl = find("conclusion", "discussion")
    if intro:
        add("Introduction", _first_sentences(latex_to_plain(intro["body"]), int(max_chars * 0.22)), 0.22)
    if method and method is not intro:
        add("Method", _first_sentences(latex_to_plain(method["body"]), int(max_chars * 0.26)), 0.26)
    if results:
        add("Results", _numeric_sentences(latex_to_plain(results["body"]), int(max_chars * 0.24)), 0.24)
    if concl:
        add("Conclusion", _first_sentences(latex_to_plain(concl["body"]), int(max_chars * 0.10)), 0.10)
    caps = _captions(tex, int(max_chars * 0.18))
    if caps:
        add("Figure and table captions", " | ".join(caps), 0.18)
    digest = "\n".join(parts).strip()
    return digest or None


def excerpts_for_arxiv(arxiv_id: str, download: bool = True) -> Optional[str]:
    """Digest for an arXiv id, downloading the e-print source when it is not cached."""
    if not arxiv_id or os.getenv("SCRIPT_USE_PAPER_SOURCE", "true").lower() in {"0", "false", "no"}:
        return None
    try:
        from pipeline.arxiv_vector_extractor import CACHE_BASE_DIR, clean_arxiv_id, download_arxiv_source
        cid = clean_arxiv_id(str(arxiv_id))
        source_dir = CACHE_BASE_DIR / cid / "source"
        if not (source_dir.exists() and any(source_dir.iterdir())):
            if not download:
                return None
            source_dir = download_arxiv_source(cid)
        return extract_paper_excerpts(source_dir) if source_dir else None
    except Exception as e:  # never block script generation on this
        print(f"⚠️ Paper excerpt extraction skipped: {e}")
        return None
