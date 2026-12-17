#!/usr/bin/env python3
"""
Convert paper/ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.md into a self-contained,
pdflatex-compatible arXiv LaTeX source (paper/ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.tex)
and run structural syntax checks (braces, environments, math delimiters, citations, ASCII safety).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.md"
TEX_PATH = ROOT / "ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.tex"

UNICODE_PROSE_MAP = {
    "\u2212": "-",          # minus sign −
    "\u2013": "--",         # en-dash –
    "\u2014": "---",        # em-dash —
    "\u00d7": r"$\times$",  # multiplication ×
    "\u00b1": r"$\pm$",     # plus-minus ±
    "\u2248": r"$\approx$", # approx ≈
    "\u2264": r"$\le$",     # <=
    "\u2265": r"$\ge$",     # >=
    "\u03bc": r"$\mu$",     # mu μ
    "\u00b2": r"$^2$",      # superscript 2 ²
    "\u00b0": r"$^\circ$",  # degree °
    "\u2192": r"$\to$",     # arrow →
    "\u1e63": r"\d{s}",     # ṣ
    "\u1e6d": r"\d{t}",     # ṭ
    "\u1e47": r"\d{n}",     # ṇ
    "\u015a": r"\'S",       # Ś
    "\u016b": r"\=u",       # ū
    "\u00fc": r"\"u",       # ü (Müller if any)
    "\u00a0": " ",          # nbsp
}

UNICODE_MATH_MAP = {
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u03bc": r"\mu",
    "\u00b2": "^2",
    "\u00d7": r"\times",
    "\u00b1": r"\pm",
    "\u2248": r"\approx",
    "\u2264": r"\le",
    "\u2265": r"\ge",
    "\u00a0": " ",
}

BOX_ASCII_MAP = {
    "▲": "^",
    "►": ">",
    "▼": "v",
    "│": "|",
    "─": "-",
    "┌": "+",
    "┐": "+",
    "└": "+",
    "┘": "+",
    "┬": "+",
    "┴": "+",
    "┼": "+",
}


def ascii_sanitize_code(s: str) -> str:
    for k, v in BOX_ASCII_MAP.items():
        s = s.replace(k, v)
    s = (
        s.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
        .replace("\u03bc", "u")
        .replace("\u00b2", "^2")
        .replace("\u00b1", "+/-")
        .replace("\u00d7", "x")
    )
    return s


def escape_latex_plain(text: str) -> str:
    out = []
    for ch in text:
        if ch in UNICODE_PROSE_MAP:
            out.append(UNICODE_PROSE_MAP[ch])
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        else:
            out.append(ch)
    return "".join(out)


def clean_math(m: str) -> str:
    for k, v in UNICODE_MATH_MAP.items():
        m = m.replace(k, v)
    return m


def format_inline(md_inline: str, math_mode_in_table: bool = False) -> str:
    """Convert inline markdown (code, math, bold, italic, links, citations) into LaTeX."""
    slots = []

    def stash(tex_str: str) -> str:
        idx = len(slots)
        slots.append(tex_str)
        return f"@@SLOT{idx}@@"

    s = md_inline

    # 1. Inline code `...`
    def _code(m):
        inner = ascii_sanitize_code(m.group(1))
        inner_esc = (
            inner.replace("\\", r"\textbackslash{}")
            .replace("{", r"\{")
            .replace("}", r"\}")
            .replace("_", r"\_")
            .replace("%", r"\%")
            .replace("&", r"\&")
            .replace("#", r"\#")
            .replace("$", r"\$")
            .replace("~", r"\textasciitilde{}")
            .replace("^", r"\textasciicircum{}")
        )
        return stash(rf"\texttt{{{inner_esc}}}")

    s = re.sub(r"`([^`\n]+)`", _code, s)

    # 2. Inline math $...$
    def _math(m):
        return stash(f"${clean_math(m.group(1))}$")

    s = re.sub(r"(?<!\\)\$([^\n$]+?)(?<!\\)\$", _math, s)

    # 3. Markdown links [text](url)
    def _link(m):
        lbl = escape_latex_plain(m.group(1))
        url = m.group(2)
        return stash(rf"\href{{{url}}}{{{lbl}}}")

    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", _link, s)

    # 4. Bare URLs
    def _bare_url(m):
        url = m.group(0).rstrip(".,;:")
        suffix = m.group(0)[len(url):]
        return stash(rf"\url{{{url}}}{suffix}")

    s = re.sub(r"https?://[^\s)>]+", _bare_url, s)

    # 5. Citations [1], [13]
    def _cite(m):
        return stash(rf"\cite{{ref{m.group(1)}}}")

    s = re.sub(r"\[(\d{1,2})\]", _cite, s)

    # 6. Bold **...** and Italic *...*
    def _bold(m):
        # Recurse on inside while preserving existing slots
        inner = m.group(1)
        return stash(rf"\textbf{{{restore_slots(escape_preserving_slots(inner, slots), slots)}}}")

    # Better: convert **...** and *...* via placeholders after splitting by slots
    s = re.sub(r"\*\*(.+?)\*\*", lambda m: f"@@BOLD_S@@{m.group(1)}@@BOLD_E@@", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", lambda m: f"@@ITAL_S@@{m.group(1)}@@ITAL_E@@", s)

    # Escape plain text segments only (preserving @@SLOTn@@ and formatting markers)
    token_re = re.compile(r"(@@SLOT\d+@@|@@BOLD_S@@|@@BOLD_E@@|@@ITAL_S@@|@@ITAL_E@@)")
    parts = token_re.split(s)
    rendered = []
    for p in parts:
        if p == "@@BOLD_S@@":
            rendered.append(r"\textbf{")
        elif p == "@@BOLD_E@@":
            rendered.append("}")
        elif p == "@@ITAL_S@@":
            rendered.append(r"\textit{")
        elif p == "@@ITAL_E@@":
            rendered.append("}")
        elif p.startswith("@@SLOT"):
            idx = int(p[6:-2])
            rendered.append(slots[idx])
        else:
            rendered.append(escape_latex_plain(p))
    return "".join(rendered)


def escape_preserving_slots(text: str, slots: list) -> str:
    return text


def restore_slots(text: str, slots: list) -> str:
    return text


def convert_markdown_to_tex(md_text: str) -> str:
    lines = md_text.splitlines()
    # Extract abstract & body & references
    # Header is lines 0..6, Abstract is lines 8..25, body is lines 27..refs-1
    ref_idx = next(i for i, l in enumerate(lines) if l.strip() == "### References")
    abs_start = next(i for i, l in enumerate(lines) if l.strip() == "### Abstract")
    intro_start = next(i for i, l in enumerate(lines) if l.strip().startswith("### 1. Introduction"))

    abstract_lines = lines[abs_start + 1 : intro_start - 1]
    body_lines = lines[intro_start:ref_idx]
    ref_lines = lines[ref_idx + 1 :]

    def render_blocks(block_lines):
        out = []
        i = 0
        in_item_stack = []  # list of 'itemize' | 'enumerate'

        def close_lists(target_depth=0):
            while len(in_item_stack) > target_depth:
                env = in_item_stack.pop()
                out.append(rf"\end{{{env}}}")

        while i < len(block_lines):
            raw = block_lines[i]
            s = raw.strip()

            # Horizontal rule
            if s == "---":
                close_lists(0)
                i += 1
                continue

            # Blank line
            if not s:
                i += 1
                continue

            # Fenced code block
            if s.startswith("```"):
                close_lists(0)
                i += 1
                code_buf = []
                while i < len(block_lines) and not block_lines[i].strip().startswith("```"):
                    code_buf.append(ascii_sanitize_code(block_lines[i]))
                    i += 1
                i += 1
                out.append(r"\begin{verbatim}")
                out.extend(code_buf)
                out.append(r"\end{verbatim}")
                continue

            # Display math $$...$$ (single line or multi-line)
            if s.startswith("$$"):
                close_lists(0)
                if s.endswith("$$") and len(s) > 4:
                    math_inner = clean_math(s[2:-2].strip())
                    i += 1
                else:
                    buf = [s[2:]]
                    i += 1
                    while i < len(block_lines) and "$$" not in block_lines[i]:
                        buf.append(block_lines[i])
                        i += 1
                    if i < len(block_lines):
                        buf.append(block_lines[i].replace("$$", ""))
                        i += 1
                    math_inner = clean_math("\n".join(buf).strip())
                out.append(r"\[")
                out.append(math_inner)
                out.append(r"\]")
                continue

            # Blockquote
            if s.startswith(">"):
                close_lists(0)
                quote_txt = format_inline(s.lstrip("> ").strip())
                out.append(r"\begin{quote}")
                out.append(quote_txt)
                out.append(r"\end{quote}")
                i += 1
                continue

            # Headings
            m_sec = re.match(r"^###\s+(\d+)\.\s+(.+)$", s)
            m_sub_num = re.match(r"^#{3,4}\s+\d+\.\d+\s+(.+)$", s)
            m_h4 = re.match(r"^#{3,4}\s+(.+)$", s)
            if m_sec:
                close_lists(0)
                out.append(rf"\section{{{format_inline(m_sec.group(2))}}}")
                i += 1
                continue
            elif m_sub_num:
                close_lists(0)
                out.append(rf"\subsection{{{format_inline(m_sub_num.group(1))}}}")
                i += 1
                continue
            elif m_h4:
                close_lists(0)
                title = m_h4.group(1).rstrip(":")
                out.append(rf"\subsubsection*{{{format_inline(title)}}}")
                i += 1
                continue

            # Bold Table Caption **Table ...**
            if re.match(r"^\*\*Table\s+\d+[A-Z]?:.*\*\*$", s):
                close_lists(0)
                out.append(r"\vspace{0.5em}\noindent" + format_inline(s) + r"\par\vspace{0.25em}")
                i += 1
                continue

            # Markdown Table
            if s.startswith("|") and i + 1 < len(block_lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", block_lines[i + 1]):
                tbl_lines = []
                while i < len(block_lines) and block_lines[i].strip().startswith("|"):
                    tbl_lines.append(block_lines[i].strip())
                    i += 1
                headers = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
                alignments = [c.strip() for c in tbl_lines[1].strip("|").split("|")]
                rows = [[c.strip() for c in r.strip("|").split("|")] for r in tbl_lines[2:]]

                ncols = len(headers)
                col_spec = []
                for idx, a in enumerate(alignments):
                    # First column or wide text column uses X (wrapping)
                    if idx == 0 or ncols >= 8:
                        col_spec.append(r">{\raggedright\arraybackslash}X" if a.startswith(":---") and not a.endswith(":") else r">{\centering\arraybackslash}X")
                    else:
                        col_spec.append("c" if a.startswith(":---:") else "l")
                if all("X" not in c for c in col_spec):
                    col_spec[0] = r">{\raggedright\arraybackslash}X"

                tab_font = r"\scriptsize" if ncols >= 8 else r"\footnotesize"
                out.append(r"\begin{center}")
                out.append(tab_font)
                out.append(r"\setlength{\tabcolsep}{3pt}")
                out.append(rf"\begin{{tabularx}}{{\linewidth}}{{{''.join(col_spec)}}}")
                out.append(r"\toprule")
                out.append(" & ".join(rf"\textbf{{{format_inline(h)}}}" for h in headers) + r" \\")
                out.append(r"\midrule")
                for r in rows:
                    while len(r) < ncols:
                        r.append("")
                    out.append(" & ".join(format_inline(c) for c in r[:ncols]) + r" \\")
                out.append(r"\bottomrule")
                out.append(r"\end{tabularx}")
                out.append(r"\end{center}")
                continue

            # List items (detect indentation level)
            indent = len(raw) - len(raw.lstrip(" "))
            m_ul = re.match(r"^\s*[-*]\s+(.*)$", raw)
            m_ol = re.match(r"^\s*(\d+)\.\s+(.*)$", raw)
            if m_ul or m_ol:
                desired_env = "itemize" if m_ul else "enumerate"
                depth = 1 if indent < 2 else 2
                if len(in_item_stack) > depth:
                    close_lists(depth)
                if len(in_item_stack) == depth and in_item_stack[-1] != desired_env:
                    close_lists(depth - 1)
                while len(in_item_stack) < depth:
                    in_item_stack.append(desired_env)
                    out.append(rf"\begin{{{desired_env}}}")

                item_text = m_ul.group(1) if m_ul else m_ol.group(2)
                cont_lines = [item_text]
                i += 1
                while i < len(block_lines):
                    nxt = block_lines[i]
                    ns = nxt.strip()
                    if (
                        not ns
                        or ns.startswith("---")
                        or ns.startswith("###")
                        or ns.startswith("```")
                        or ns.startswith("|")
                        or ns.startswith("$$")
                        or re.match(r"^\s*[-*]\s+", nxt)
                        or re.match(r"^\s*\d+\.\s+", nxt)
                    ):
                        break
                    cont_lines.append(ns)
                    i += 1
                out.append(r"\item " + format_inline(" ".join(cont_lines)))
                continue

            # Regular paragraph
            close_lists(0)
            para = [s]
            i += 1
            while i < len(block_lines):
                nxt = block_lines[i]
                ns = nxt.strip()
                if (
                    not ns
                    or ns == "---"
                    or ns.startswith("###")
                    or ns.startswith("```")
                    or ns.startswith("$$")
                    or ns.startswith(">")
                    or ns.startswith("|")
                    or re.match(r"^\s*[-*]\s+", nxt)
                    or re.match(r"^\s*\d+\.\s+", nxt)
                ):
                    break
                para.append(ns)
                i += 1
            out.append(format_inline(" ".join(para)))
            out.append("")

        close_lists(0)
        return "\n".join(out)

    abstract_tex = render_blocks(abstract_lines)
    body_tex = render_blocks(body_lines)

    bib_items = []
    for rl in ref_lines:
        rs = rl.strip()
        m_ref = re.match(r"^\*\s+\[(\d+)\]\s+(.+)$", rs)
        if m_ref:
            bib_items.append(rf"\bibitem{{ref{m_ref.group(1)}}} {format_inline(m_ref.group(2))}")

    doc = rf"""\documentclass[11pt]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs,array,tabularx}}
\usepackage{{microtype}}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{{hyperref}}

\title{{Adaptive Nikhilam Base-Deviation Multipliers in Quantized LLMs:\\High Centroid-Bypass Eligibility vs.\ Post-Synthesis 7nm Energy Trade-Offs}}
\author{{Karthik Srinivasan\\
\textit{{Independent Researcher}}\\
\texttt{{karthik.srinivasan02@gmail.com}} $\cdot$ \url{{https://github.com/ksriniv2/adaptive-nikhilam-llm}}}}
\date{{2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
{abstract_tex}
\end{{abstract}}

{body_tex}

\begin{{thebibliography}}{{13}}
{chr(10).join(bib_items)}
\end{{thebibliography}}

\end{{document}}
"""
    return doc


def validate_tex(tex: str):
    # 1. Check ASCII cleanly (allow only standard ASCII printable + newlines)
    non_ascii = [(idx + 1, ch) for idx, ch in enumerate(tex) if ord(ch) > 127]
    assert not non_ascii, f"Non-ASCII chars found (first 5): {non_ascii[:5]}"

    # 2. Check environment balancing
    begins = re.findall(r"\\begin\{([a-zA-Z*]+)\}", tex)
    ends = re.findall(r"\\end\{([a-zA-Z*]+)\}", tex)
    assert len(begins) == len(ends), f"Unmatched begin/end counts: {len(begins)} vs {len(ends)}"

    # Strip verbatim blocks for brace & math delimiter checks
    no_verb = re.sub(r"\\begin\{verbatim\}[\s\S]*?\\end\{verbatim\}", "", tex)
    no_verb_escaped = no_verb.replace(r"\{", "").replace(r"\}", "").replace(r"\$", "")
    depth = 0
    for i, c in enumerate(no_verb_escaped):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            assert depth >= 0, f"Negative brace depth near: {no_verb_escaped[max(0, i-40):i+40]}"
    assert depth == 0, f"Unclosed braces: depth={depth}"

    # 3. Check inline $ parity per line/paragraph (ignoring \[ \])
    dollar_count = no_verb_escaped.count("$")
    assert dollar_count % 2 == 0, f"Odd inline $ count: {dollar_count}"

    # 4. Check citations match bibitems 1..13
    bibs = set(re.findall(r"\\bibitem\{(ref\d+)\}", tex))
    cites = set(re.findall(r"\\cite\{(ref\d+)\}", tex))
    assert bibs == {f"ref{i}" for i in range(1, 14)}, f"Unexpected bibitems: {sorted(bibs)}"
    assert bibs == cites, f"Citation mismatch: missing={bibs - cites}, extra={cites - bibs}"
    print(f"LaTeX syntax & citation validation PASSED ({len(begins)} envs, {len(bibs)} refs, {len(tex):,} bytes ASCII).")


def main():
    md_src = MD_PATH.read_text(encoding="utf-8")
    tex_src = convert_markdown_to_tex(md_src)
    TEX_PATH.write_text(tex_src, encoding="utf-8")
    validate_tex(tex_src)
    print(f"Wrote {TEX_PATH}")


if __name__ == "__main__":
    main()
