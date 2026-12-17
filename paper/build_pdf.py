#!/usr/bin/env python3
"""Render paper/ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.md to PDF via Headless Chrome + KaTeX."""
import html
import re
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.md"
PDF_PATH = ROOT / "ADAPTIVE_NIKHILAM_QUANTIZED_LLM_PAPER.pdf"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def protect_code_and_math(md_text: str):
    code_slots = []
    math_slots = []

    def _stash_code(m):
        idx = len(code_slots)
        code_slots.append(m.group(0))
        return f"@@CODE_{idx}@@"

    # Protect fenced code blocks and inline backticks from math scanning
    text = re.sub(r"```[\s\S]*?```", _stash_code, md_text)
    text = re.sub(r"`[^`\n]+`", _stash_code, text)

    def _stash_display_math(m):
        idx = len(math_slots)
        math_slots.append(f"$${m.group(1)}$$")
        return f"@@MATH_{idx}@@"

    text = re.sub(r"\$\$([\s\S]+?)\$\$", _stash_display_math, text)

    def _stash_inline_math(m):
        idx = len(math_slots)
        math_slots.append(f"${m.group(1)}$")
        return f"@@MATH_{idx}@@"

    # Inline math: single $...$ not escaped and not spanning newlines without closing
    text = re.sub(r"(?<!\\)\$([^\n$]+?)(?<!\\)\$", _stash_inline_math, text)

    # Restore code before markdown-it parses Markdown + code fences
    for i, val in enumerate(code_slots):
        text = text.replace(f"@@CODE_{i}@@", val)
    return text, math_slots


def main():
    md_src = MD_PATH.read_text(encoding="utf-8")
    protected, math_slots = protect_code_and_math(md_src)

    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")
    body_html = md.render(protected)

    for i, mtex in enumerate(math_slots):
        body_html = body_html.replace(f"@@MATH_{i}@@", html.escape(mtex, quote=False))

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Adaptive Nikhilam Base-Deviation Multipliers in Quantized LLMs</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>
    @page {{
      size: letter;
      margin: 0.55in 0.55in 0.6in 0.55in;
    }}
    body {{
      font-family: "Times New Roman", Georgia, serif;
      font-size: 10.3pt;
      line-height: 1.42;
      color: #1a1a1a;
      max-width: 7.4in;
      margin: 0 auto;
    }}
    h1 {{
      font-size: 17pt;
      line-height: 1.25;
      margin-bottom: 0.45em;
      color: #111;
    }}
    h2, h3 {{
      font-size: 12.2pt;
      margin-top: 1.15em;
      margin-bottom: 0.4em;
      color: #111;
      border-bottom: 1px solid #d0d7de;
      padding-bottom: 0.15em;
      page-break-after: avoid;
    }}
    h4 {{
      font-size: 10.8pt;
      margin-top: 0.9em;
      margin-bottom: 0.3em;
      color: #222;
      page-break-after: avoid;
    }}
    p {{
      margin: 0.42em 0;
      text-align: justify;
    }}
    ul, ol {{
      margin: 0.4em 0 0.55em 0;
      padding-left: 1.45em;
    }}
    li {{
      margin-bottom: 0.25em;
    }}
    code {{
      font-family: "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 8.5pt;
      background: #f4f6f8;
      padding: 0.06em 0.25em;
      border-radius: 3px;
    }}
    pre {{
      background: #f6f8fa;
      border: 1px solid #e1e4e8;
      border-radius: 4px;
      padding: 0.55em 0.7em;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 7.4pt;
      line-height: 1.32;
      page-break-inside: avoid;
    }}
    pre code {{
      background: none;
      padding: 0;
      font-size: inherit;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 0.65em 0 0.95em 0;
      font-size: 7.4pt;
      line-height: 1.25;
      page-break-inside: avoid;
    }}
    th, td {{
      border: 1px solid #c9d1d9;
      padding: 3px 4px;
      vertical-align: top;
      overflow-wrap: anywhere;
    }}
    th {{
      background: #f0f3f6;
      font-weight: 700;
    }}
    tr:nth-child(even) td {{
      background: #fafbfc;
    }}
    blockquote {{
      border-left: 3px solid #6b7280;
      margin: 0.6em 0;
      padding: 0.2em 0.8em;
      color: #374151;
      background: #f9fafb;
    }}
    hr {{
      border: 0;
      border-top: 1px solid #d0d7de;
      margin: 1.0em 0;
    }}
    .katex-display {{
      margin: 0.5em 0;
      font-size: 0.92em;
      overflow-x: visible;
    }}
  </style>
</head>
<body>
{body_html}
<script>
  document.addEventListener("DOMContentLoaded", function() {{
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: "$$", right: "$$", display: true}},
        {{left: "$", right: "$", display: false}}
      ],
      throwOnError: false
    }});
  }});
</script>
</body>
</html>
"""
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(doc_html)
        tmp_html = Path(tmp.name)

    try:
        cmd = [
            str(CHROME_BIN),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--virtual-time-budget=10000",
            f"--print-to-pdf={PDF_PATH}",
            f"file://{tmp_html}",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        tmp_html.unlink(missing_ok=True)

    print(f"Generated {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
