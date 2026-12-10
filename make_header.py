"""Draw assets/header.svg, the README's animated header, from a real generation.

Reads the `generate.py --guesses` capture that export_web.py stores in docs/data/site.json, so
the text, the token boundaries and the guess percentages are the model's own.

  python export_web.py && python make_header.py
"""

from __future__ import annotations

import json
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
INK, HOT, SOFT, RULE = "#0d0d0d", "#ff6a13", "#5c5c5c", "#e6e6e6"
MONO = "ui-monospace, 'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace"
SANS = "'Helvetica Neue', 'Segoe UI', Arial, sans-serif"
W, H, X0, FS = 900, 300, 40, 19
CW = FS * 0.6                   # width of one monospace character
STEP, START, CYCLE = 0.32, 1.4, 14.0   # seconds per token, first token, whole loop


def main():
    cli = json.load(open(os.path.join(HERE, "docs", "data", "site.json"), encoding="utf-8"))["cli"]
    steps, k = cli["steps"], cli["focus"]
    prompt, y = cli["prompt"], 168
    pct = lambda t: f"{t / CYCLE * 100:.2f}%"
    x = X0 + len(prompt) * CW
    toks, cover = [], [f"0%{{transform:translateX({x - X0:.1f}px)}}"]
    for i, s in enumerate(steps):
        w = len(s["t"]) * CW
        under = HOT if i % 2 == 0 else INK
        op = ".55" if i % 2 == 0 else ".18"
        toks.append(f'<rect x="{x:.1f}" y="{y + 6}" width="{w:.1f}" height="3" fill="{under}" opacity="{op}"/>'
                    f'<text x="{x:.1f}" y="{y}" class="m"{" style=" + chr(34) + "fill:" + HOT + chr(34) if i == k else ""}>{escape(s["t"])}</text>')
        x += w
        cover.append(f"{pct(START + i * STEP)}{{transform:translateX({x - X0:.1f}px)}}")
    end = START + len(steps) * STEP
    cover.append(f"{pct(CYCLE - 1.2)}{{transform:translateX({x - X0:.1f}px);opacity:1}}")
    cover.append(f"{pct(CYCLE - .6)}{{transform:translateX({x - X0:.1f}px);opacity:0}}")
    cover.append(f"100%{{transform:translateX({len(prompt) * CW:.1f}px);opacity:0}}")

    # the guess list for the least certain pick, shown once it is written
    gx, gy, show = min(X0 + (len(prompt) + sum(len(s["t"]) for s in steps[:k])) * CW, W - 400), y + 34, START + k * STEP
    rows = []
    for j, (w, p) in enumerate(steps[k]["top"]):
        hot = w == steps[k]["t"]
        ry = gy + j * 19
        rows.append(f'<rect x="{gx + 100}" y="{ry - 10}" width="{p * 260:.1f}" height="11" rx="1.5" fill="{HOT if hot else INK}" opacity="{1 if hot else .14}"/>'
                    f'<text x="{gx}" y="{ry}" class="g"{" style=" + chr(34) + "fill:" + HOT + chr(34) if hot else ""}>{escape(w.replace(" ", "␣"))}</text>'
                    f'<text x="{gx + 92}" y="{ry}" class="g" text-anchor="end">{p:.0%}</text>')
    gk = (f"0%,{pct(show)}{{opacity:0;transform:translateY(-6px)}}{pct(show + .35)},{pct(CYCLE - 1.2)}{{opacity:1;transform:none}}"
          f"{pct(CYCLE - .6)},100%{{opacity:0;transform:none}}")

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H + 50}" width="{W}" height="{H + 50}" role="img" aria-label="Every word is a guess: the model writing “{escape(prompt + "".join(s["t"] for s in steps))}” one token at a time">
<style>
.k{{font:500 12px {MONO};letter-spacing:1.6px;fill:{SOFT}}}
.h{{font:900 54px {SANS};letter-spacing:-2px;fill:{INK}}}
.m{{font:500 {FS}px {MONO};fill:{INK};white-space:pre}}
.p{{fill:#9a9a9a}}
.g{{font:500 12.5px {MONO};fill:{SOFT};white-space:pre}}
.cover{{animation:cover {CYCLE}s linear infinite;animation-timing-function:steps(1,end)}}
@keyframes cover{{{"".join(cover)}}}
.guess{{animation:guess {CYCLE}s infinite;opacity:0}}
@keyframes guess{{{gk}}}
.caret{{animation:cover {CYCLE}s linear infinite,blink 1s steps(1) infinite;animation-timing-function:steps(1,end)}}
@keyframes blink{{50%{{opacity:0}}}}
@media (prefers-reduced-motion:reduce){{.cover{{animation:none;transform:translateX({x - X0:.1f}px)}}.caret,.guess{{animation:none;opacity:1}}.caret{{transform:translateX({x - X0:.1f}px)}}}}
</style>
<rect width="{W}" height="{H + 50}" fill="#fff"/>
<rect x="{X0}" y="32" width="{W - 2 * X0}" height="2" fill="{INK}"/>
<text x="{X0}" y="62" class="k">LLM-FROM-SCRATCH · A GPT BUILT BY HAND · TRAINED ON A 2 GB LAPTOP GPU</text>
<text x="{X0}" y="122" class="h">Every word is a <tspan fill="{HOT}">guess.</tspan></text>
<text x="{X0}" y="{y}" class="m p">{escape(prompt)}</text>
{"".join(toks)}
<rect class="cover" x="{X0}" y="{y - 24}" width="{W}" height="40" fill="#fff"/>
<rect class="caret" x="{X0}" y="{y - 18}" width="2.5" height="23" fill="{HOT}" transform-origin="0 0"/>
<g class="guess">{"".join(rows)}</g>
<text x="{X0}" y="{H + 30}" class="g">{escape(cli["command"])}  ·  real output</text>
</svg>
'''
    out = os.path.join(HERE, "assets", "header.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"wrote {out} ({len(steps)} tokens, guess list at token {k + 1}, ends at {end:.1f}s of {CYCLE:.0f}s)")


if __name__ == "__main__":
    main()
