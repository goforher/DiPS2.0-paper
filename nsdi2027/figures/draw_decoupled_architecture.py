#!/usr/bin/env python3
"""Rebuild the paper's editable SVG and vector PDF architecture figure.

Requires reportlab. Run from any directory; outputs are adjacent to this file.
This is a responsibility/dependency diagram, not a complete runtime call graph.
Source evidence: ../../dips-overnight/{C500-PROVIDER,PLATFORM-AUDIT,
QWEN25-LAYOUT,QWEN25-PAIR,REGRESSION}.md and ../main.tex, Section 2.
"""

from pathlib import Path
from html import escape
from math import atan2, cos, sin, pi
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth, registerFont
from reportlab.pdfbase.ttfonts import TTFont
import reportlab


OUT = Path(__file__).resolve().parent
W, H = 1240, 372
INK = "#202020"
MUTED = "#555555"
LINE = "#555555"
ADAPTER_FILL = "#edf2f6"
# Embed fonts so publication and rasterization do not depend on PDF substitutions.
arial = Path("/System/Library/Fonts/Supplemental")
fallback = Path(reportlab.__file__).resolve().parent / "fonts"
regular = arial / "Arial.ttf" if (arial / "Arial.ttf").exists() else fallback / "Vera.ttf"
bold_font = arial / "Arial Bold.ttf" if (arial / "Arial Bold.ttf").exists() else fallback / "VeraBd.ttf"
registerFont(TTFont("DiagramSans", str(regular)))
registerFont(TTFont("DiagramSans-Bold", str(bold_font)))
c = canvas.Canvas(str(OUT / "decoupled-architecture.pdf"), pagesize=(W, H),
                  initialFontName="DiagramSans", initialFontSize=17)
c.setTitle("Di-PS integration before and after decoupling")
c.setAuthor("Di-PS")
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
       f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
       '<title id="title">Legacy and refactored Di-PS integration</title>',
       '<desc id="desc">The legacy MetaX integration repeats model geometry in '
       'Worker settings and PS configuration and uses backend-specific training '
       'patches and model specifications. The refactored integration concentrates '
       'model descriptions, explicit parameter handoff, and platform services in '
       'three interfaces. Both retain Worker-PS coordination and vendor libraries. '
       'Shading marks integration-specific responsibilities.</desc>']


def rect(x, y, w, h, fill="#ffffff", stroke=LINE, radius=0, width=1.3):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(stroke))
    c.setLineWidth(width)
    c.roundRect(x, H-y-h, w, h, radius, fill=1, stroke=1)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
               f'rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def text(x, y, value, size=17, bold=False, color=INK, align="left"):
    font = "DiagramSans-Bold" if bold else "DiagramSans"
    tw = stringWidth(value, font, size)
    tx = x - (tw/2 if align == "center" else tw if align == "right" else 0)
    assert tx >= 0 and tx + tw <= W, (value, tx, tw)
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(tx, H-y, value)
    anchor = {"left": "start", "center": "middle", "right": "end"}[align]
    weight = "bold" if bold else "normal"
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Helvetica,Arial,sans-serif" '
               f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')


def line(points, dashed=False, color=LINE, width=1.5, arrow=False):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash([5, 4] if dashed else [])
    p = c.beginPath()
    p.moveTo(points[0][0], H-points[0][1])
    for x, y in points[1:]:
        p.lineTo(x, H-y)
    c.drawPath(p)
    c.setDash([])
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    svg.append('<polyline points="' + ' '.join(f'{x},{y}' for x, y in points) +
               f'" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
    if arrow:
        x, y = points[-1]
        angle = atan2(y-points[-2][1], x-points[-2][0])
        pts = [(x, y)] + [(x-8*cos(angle+a), y-8*sin(angle+a)) for a in (-pi/7, pi/7)]
        c.setFillColor(HexColor(color))
        q = c.beginPath()
        q.moveTo(pts[0][0], H-pts[0][1])
        for px, py in pts[1:]:
            q.lineTo(px, H-py)
        q.close()
        c.drawPath(q, fill=1, stroke=0)
        svg.append('<polygon points="' + ' '.join(f'{px},{py}' for px, py in pts) +
                   f'" fill="{color}"/>')



# Compare responsibility placement, not all processes or all vendor execution.
text(297, 29, "(a) Legacy integration", 24, True, align="center")
text(935, 29, "(b) Refactored integration", 24, True, align="center")
line([(610, 12), (610, 363)], color="#c7c7c7", width=.8)


def exchange(points):
    line(points, color=INK, width=1.7, arrow=True)
    line(list(reversed(points)), color=INK, width=1.7, arrow=True)


# Legacy: the same model geometry is maintained on both sides of the exchange.
rect(20, 60, 200, 116, stroke=INK)
rect(21, 118, 198, 57, ADAPTER_FILL, ADAPTER_FILL, width=0)
text(120, 88, "Worker", 22, True, align="center")
text(120, 111, "Coordination", 17, align="center")
text(120, 141, "Model geometry", 19, align="center")
text(120, 167, "Platform flags", 19, align="center")
rect(374, 60, 200, 116, stroke=INK)
rect(375, 118, 198, 57, ADAPTER_FILL, ADAPTER_FILL, width=0)
text(474, 88, "PS", 22, True, align="center")
text(474, 111, "Global update", 17, align="center")
text(474, 152, "Model geometry", 19, align="center")
exchange([(220, 123), (374, 123)])
text(297, 110, "Native tensors", 18, align="center")

rect(20, 198, 554, 96, ADAPTER_FILL, INK)
text(297, 226, "Patched training backend", 21, True, align="center")
text(297, 255, "Tensor mapping / PS hooks", 19, align="center")
text(297, 281, "Model spec / operator dispatch", 19, align="center")
exchange([(120, 176), (120, 198)])

# Refactored: Worker/PS coordination consumes a common parameter representation.
rect(650, 60, 200, 116, stroke=INK)
text(750, 88, "Worker", 22, True, align="center")
text(750, 111, "Coordination", 17, align="center")
rect(1020, 60, 200, 116, stroke=INK)
text(1120, 88, "PS", 22, True, align="center")
text(1120, 111, "Global update", 17, align="center")
exchange([(850, 123), (1020, 123)])
text(935, 110, "Canonical tensors", 18, align="center")

# The interface names and their design gains are the key comparison.
for x, title, responsibility in [
    (650, "Model adapter", "Shared description"),
    (845, "Backend interface", "Explicit handoff"),
    (1040, "Hardware provider", "Replaceable services"),
]:
    rect(x, 198, 180, 96, ADAPTER_FILL, INK)
    text(x+90, 232, title, 19, True, align="center")
    text(x+90, 267, responsibility, 18, align="center")

exchange([(935, 198), (935, 188), (750, 188), (750, 176)])
# Dependency links are undirected so metadata and service use are not confused
# with the bidirectional parameter handoff drawn above.
line([(830, 246), (845, 246)], dashed=True)
line([(1025, 246), (1040, 246)], dashed=True)
# Provider hooks serve Worker initialization as well as the training backend.
line([(1033, 246), (1033, 181), (830, 181), (830, 176)], dashed=True)

# Reused execution dependencies stay explicit on both sides of the comparison.
for x, width in [(20, 554), (650, 570)]:
    rect(x, 320, width, 40, fill="#f5f5f5", stroke=LINE, width=1)
    text(x+width/2, 346, "Training framework / vendor libraries", 19, align="center")
line([(297, 294), (297, 320)], dashed=True)
line([(935, 294), (935, 320)], dashed=True)
line([(1130, 294), (1130, 320)], dashed=True)

c.showPage()
c.save()
svg.append("</svg>")
(OUT / "decoupled-architecture.svg").write_text("\n".join(svg), encoding="utf-8")
print(OUT / "decoupled-architecture.pdf")
print(OUT / "decoupled-architecture.svg")
