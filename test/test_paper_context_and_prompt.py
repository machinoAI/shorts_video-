"""Paper excerpts, the rewritten script prompt and formula normalisation."""

from pipeline.paper_context import extract_paper_excerpts, latex_to_plain

TEX = r"""
\documentclass{article}
\begin{document}
\title{Tiny Paper}
\section{Introduction}
Large models waste memory on padding tokens. We show that a simple packing step removes this waste \cite{x}.
It works with any \textbf{transformer} and needs no retraining.
\section{Method}
We sort sequences by length and pack them into fixed blocks. Attention masks keep packed sequences apart.
\begin{equation} y = Wx \end{equation}
\section{Experiments}
Packing reduces training time by 31\% on GLUE. Accuracy stays within 0.2 points of the baseline.
Some unrelated sentence without numbers.
\begin{figure}\caption{Packing \emph{three} sequences into one block of 512 tokens.}\end{figure}
\section{Conclusion}
Packing is a free speedup for fine-tuning.
\end{document}
"""


def test_excerpts_pull_intro_method_results_and_captions(tmp_path):
    (tmp_path / "main.tex").write_text(TEX)
    digest = extract_paper_excerpts(tmp_path)
    assert digest
    assert "[Introduction]" in digest and "padding tokens" in digest
    assert "[Method]" in digest and "pack them into fixed blocks" in digest
    assert "[Results]" in digest and "31" in digest and "unrelated sentence" not in digest
    assert "512 tokens" in digest
    assert "\\cite" not in digest and "\\textbf" not in digest


def test_latex_to_plain_strips_commands():
    assert latex_to_plain(r"A \textbf{bold} claim \cite{k} with $x^2$.") == "A bold claim with x^2."


def test_missing_source_returns_none(tmp_path):
    assert extract_paper_excerpts(tmp_path / "nope") is None


def test_grounding_counts_paper_excerpts():
    from pipeline.grounding import build_source_text
    text = build_source_text({"abstract": "short", "paper_excerpts": "reduces time by 31%"})
    assert "31%" in text


def test_prompt_contains_the_new_rules():
    from pipeline.script_generator import SCRIPT_DIRECTIVES
    for needle in ("STEP 1 - THINK BEFORE YOU WRITE", "LOOP CLOSE", "title_candidates",
                   "AT MOST 50 characters", "BANNED PHRASES", "NUMBERS RULE", "0-3 entries"):
        assert needle in SCRIPT_DIRECTIVES
    assert "EXACTLY 5 distinct" not in SCRIPT_DIRECTIVES
    assert "Follow {{CHANNEL_NAME}}" not in SCRIPT_DIRECTIVES


def test_router_keeps_only_written_formulas():
    from pipeline.llm_router import enforce_script_schema
    spec = {"id": "t", "beats": [{"beat_id": i, "text": f"Beat text {i} here"} for i in range(1, 7)],
            "math_formulas": [{"beat_id": 4, "latex": "$y = Wx$"}],
            "packaging": {"takeaway": "Packing is free speed."}}
    out = enforce_script_schema(spec, topic="t")
    assert [f["beat_id"] for f in out["math_formulas"]] == [4]
    assert all("TopK" not in f["latex"] for f in out["math_formulas"])


def test_router_beat6_closes_loop_without_follow_cta():
    from pipeline.llm_router import enforce_script_schema
    spec = {"id": "t", "beats": [{"beat_id": i, "text": f"Beat text {i} here"} for i in range(1, 6)],
            "packaging": {"takeaway": "Packing is a free speedup."}}
    out = enforce_script_schema(spec, topic="t")
    assert out["beats"][5]["text"] == "Packing is a free speedup."
