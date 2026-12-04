"""Build docs/demo/demo.svg: an animated terminal replaying real TokIO output.

    python docs/demo/make_demo_svg.py

Every output line below is copied from an actual run of tokio-ai 0.7.1 on SPY
daily prices (docs/demo/demo_session.py reproduces it), shortened only by
dropping clauses and timestamps. Lab(vs="market") compares each variant with
holding SPY at the same average exposure.
"""

from html import escape
from pathlib import Path

# (kind, text): "in" = typed by the user, "out" = printed, "err" = error, "ok"/"bad" = verdict, "gap" = blank
LINES = [
    ("in", '>>> lab = tokio_ai.Lab(tokio_ai.load_prices("SPY"), vs="market")'),
    ("in", ">>> lab.run(peek, n=20)   # quietly uses tomorrow's close"),
    ("err", "LookaheadError: peek(n=20) uses future data: its position at 1996-08-15"),
    ("err", "was 1 on the full data but 0 when the data stops at 1996-08-15."),
    ("gap", ""),
    ("in", ">>> for fast in (10, 20, 50):"),
    ("in", "...     for slow in (100, 150, 200):"),
    ("in", "...         lab.run(sma_cross, fast=fast, slow=slow)"),
    ("in", ">>> print(lab.check())"),
    ("bad", "NOT SIGNIFICANT after correcting for 9 trials (p=0.2952, alpha=0.05)."),
    ("out", "Strongest variant: sma_cross(fast=50, slow=200)."),
    ("out", "Allowing for serial dependence in the P&L, p=0.1279 before any correction for trials."),
    ("out", "Haircut Sharpe after 9 trials: 0.09."),
]

COL = {"in": "#e6edf3", "out": "#9da7b3", "err": "#ff7b72", "bad": "#f2cc60", "ok": "#7ee787"}
W, LH, PAD, TOP = 860, 22, 22, 50
H = TOP + LH * len(LINES) + PAD
CYCLE = 18.0  # seconds per loop


def main():
    rows, css = [], []
    t = 0.6
    for i, (kind, text) in enumerate(LINES):
        if kind != "gap":
            t += 0.9 if kind == "in" else 0.35
        start, end = t / CYCLE * 100, 92.0
        css.append(f"@keyframes l{i}{{0%,{start:.2f}%{{opacity:0}}{start + 0.8:.2f}%,{end}%{{opacity:1}}100%{{opacity:0}}}}"
                   f".l{i}{{animation:l{i} {CYCLE}s linear infinite;opacity:0}}")
        y = TOP + LH * i
        weight = ' font-weight="700"' if kind in ("bad", "ok") else ""
        rows.append(f'<text class="l{i}" x="{PAD}" y="{y}" fill="{COL.get(kind, "#e6edf3")}"{weight}>{escape(text)}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"
 aria-label="TokIO catches a strategy that uses tomorrow's price, then shows a 9-variant moving-average sweep on SPY is not significant against holding SPY">
<style>text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:14px;white-space:pre}}{''.join(css)}
@media (prefers-reduced-motion: reduce){{text{{animation:none!important;opacity:1!important}}}}</style>
<rect width="{W}" height="{H}" rx="10" fill="#0d1117" stroke="#30363d"/>
<circle cx="22" cy="20" r="6" fill="#ff5f57"/><circle cx="42" cy="20" r="6" fill="#febc2e"/><circle cx="62" cy="20" r="6" fill="#28c840"/>
<text x="{W // 2}" y="24" fill="#6e7681" text-anchor="middle" style="font-size:12px">tokio-ai 0.7.1 &#183; SPY daily since 1993, vs holding SPY</text>
{chr(10).join(rows)}
</svg>
"""
    out = Path(__file__).with_name("demo.svg")
    out.write_text(svg, encoding="utf-8")
    print("wrote", out, f"{W}x{H}")


if __name__ == "__main__":
    main()
