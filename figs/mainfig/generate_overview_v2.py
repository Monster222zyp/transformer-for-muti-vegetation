#!/usr/bin/env python3
"""
Top-journal overview schematic (v2 — tailored from 参考图定稿).

Retains from the top-journal redesign:
  1. Refined panel surfaces, card framing/shadows, left-accent section headers,
     aligned typography, and STIX math rendering.
  2. Multi-layer stacked card silhouette on the Spatial Transformer module.
  3. Crisp outer regular hexagonal borders around all hexagonal lattices.
Plus new adjustment:
  4. Left column's three photo+caption blocks are evenly expanded & distributed
     to fill the full vertical height of the left panel with uniform 18px margins.
All internal scientific visuals (black/gray/yellow lattice dots, uniform Spatial
Transformer links/dots, uniform Spatial coefficients rings/dots, 6 inflow
directions, and inflow_speed.png) stay faithful to 参考图定稿.
"""

from __future__ import annotations

import base64
import io
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"

W, H = 1680, 820

FONT_SANS = "'Helvetica Neue', 'Arial', 'DejaVu Sans', sans-serif"
FONT_MATH = "'Times New Roman', 'STIXGeneral', 'DejaVu Serif', Georgia, serif"

PALETTE = {
    # Ink
    "ink_primary": "#0F2133",
    "ink_secondary": "#43596E",
    "ink_muted": "#6C8196",
    # Structural panel surfaces
    "bg_canvas": "#FFFFFF",
    "panel_left_bg": "#F8F9FB",
    "panel_left_bd": "#D5DEE8",
    "panel_r1_bg": "#F7FAFD",
    "panel_r1_bd": "#CEE0EE",
    "panel_r2_bg": "#F9F8FD",
    "panel_r2_bd": "#DBD5EC",
    "panel_r3_bg": "#F6FBF9",
    "panel_r3_bd": "#C7E0D7",
    # Card & section accents
    "phys_dark": "#1B5280",
    "phys_mid": "#2A6DA3",
    "phys_soft": "#EDF4FA",
    "phys_bd": "#BDD4E8",
    "trans_dark": "#473D8C",
    "trans_mid": "#6256AD",
    "trans_soft": "#F1EEF9",
    "trans_bd": "#C8BFE3",
    "coeff_dark": "#C2651A",
    "coeff_mid": "#D98238",
    "coeff_soft": "#FFF4E8",
    "coeff_bd": "#E1A16B",
    "exp_dark": "#177057",
    "exp_soft": "#E5F3EB",
    "loss_dark": "#6B470D",
    "loss_soft": "#FBF3E0",
    "loss_bg": "#FFFDF8",
    "loss_bd": "#DAC496",
    # Connectors
    "arrow_main": "#3A556E",
    "arrow_exp": "#1B7A5E",
}


# =============================================================================
# 1. Exact 37-Site Hexagonal Lattice Geometry & Original Occupancy
# =============================================================================
def hex_lattice_37(cx: float, cy: float, pitch: float) -> list[tuple[float, float]]:
    """Return 37 (x, y) coordinates of a regular 37-site hexagonal grid (rows 4-5-6-7-6-5-4)."""
    row_counts = [4, 5, 6, 7, 6, 5, 4]
    dy = pitch * math.sqrt(3) / 2.0
    pts: list[tuple[float, float]] = []
    for r, n in enumerate(row_counts):
        y = cy + (r - 3) * dy
        x0 = cx - (n - 1) * pitch / 2.0
        for j in range(n):
            pts.append((x0 + j * pitch, y))
    return pts


def hex_edges(pts: list[tuple[float, float]], pitch: float) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    tol = pitch * 1.08
    for i in range(len(pts)):
        x1, y1 = pts[i]
        for j in range(i + 1, len(pts)):
            x2, y2 = pts[j]
            if math.hypot(x2 - x1, y2 - y1) <= tol:
                edges.append((i, j))
    return edges


def hex_boundary_polygon(cx: float, cy: float, radius: float) -> str:
    """Flat-top regular hexagon around the 37-site lattice."""
    coords = []
    for k in range(6):
        ang = math.radians(60 * k)
        coords.append(f"{cx + radius * math.cos(ang):.2f},{cy + radius * math.sin(ang):.2f}")
    return " ".join(coords)


# Exact original colors from 参考图定稿/overview_linked.svg
MAIN_CONFIG = {
    0: "#808080",
    7: "#ffff00",
    15: "#000000",
    20: "#ffff00",
    22: "#000000",
    29: "#808080",
    34: "#808080",
    36: "#808080",
}
ACTIVE_8_INDICES = [0, 7, 15, 20, 22, 29, 34, 36]
TARGET_PLANT_IDX = 15  # 3rd plant (c_3)

MINI_CONFIG_1 = {0: "#000000", 6: "#808080", 25: "#808080", 36: "#000000"}
MINI_CONFIG_2 = {0: "#000000", 4: "#808080", 21: "#000000", 36: "#ffff00"}
MINI_CONFIG_17 = {
    0: "#ffff00", 1: "#000000", 2: "#000000", 3: "#808080", 4: "#808080", 5: "#808080", 6: "#ffff00",
    7: "#000000", 8: "#000000", 9: "#000000", 11: "#808080", 12: "#808080", 14: "#808080", 15: "#000000",
    18: "#ffff00", 22: "#808080", 25: "#000000", 27: "#ffff00", 31: "#808080", 32: "#808080", 33: "#000000",
    36: "#ffff00",
}


# =============================================================================
# 2. Crisp STIX Math SVG Renderer
# =============================================================================
_MATH_COUNTER = 0


def render_math_svg(
    expr: str,
    x: float,
    y: float,
    target_w: float,
    target_h: float,
    fontsize: float = 18,
    color: str = PALETTE["ink_primary"],
    fontset: str = "stix",
    align: str = "center",
) -> str:
    global _MATH_COUNTER
    _MATH_COUNTER += 1
    prefix = f"m{_MATH_COUNTER}_"

    with plt.rc_context(
        {
            "mathtext.fontset": fontset,
            "font.family": "STIXGeneral" if fontset == "stix" else "DejaVu Sans",
            "svg.fonttype": "path",
        }
    ):
        fig = plt.figure(figsize=(4.5, 1.2), dpi=100)
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, expr, fontsize=fontsize, color=color, ha="center", va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="svg", transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    raw = buf.getvalue().decode("utf-8")
    raw = re.sub(r"<\?xml.*?\?>", "", raw, flags=re.S)
    raw = re.sub(r"<!DOCTYPE.*?>", "", raw, flags=re.S)
    raw = re.sub(r"<metadata>.*?</metadata>", "", raw, flags=re.S)
    raw = re.sub(r'<g id="patch_1">.*?</g>', "", raw, flags=re.S)

    ids = set(re.findall(r'id="([^"]+)"', raw))
    for old_id in sorted(ids, key=len, reverse=True):
        new_id = prefix + old_id
        raw = raw.replace(f'id="{old_id}"', f'id="{new_id}"')
        raw = raw.replace(f'"#{old_id}"', f'"#{new_id}"')
        raw = raw.replace(f"url(#{old_id})", f"url(#{new_id})")

    m_vb = re.search(r'viewBox="([^"]+)"', raw)
    vb = m_vb.group(1) if m_vb else "0 0 100 30"

    inner = re.sub(r"^.*?<svg[^>]*>", "", raw, count=1, flags=re.S)
    inner = re.sub(r"</svg>\s*$", "", inner, count=1, flags=re.S)

    preserve = "xMidYMid meet"
    if align == "left":
        preserve = "xMinYMid meet"
    elif align == "right":
        preserve = "xMaxYMid meet"

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'x="{x:.1f}" y="{y:.1f}" width="{target_w:.1f}" height="{target_h:.1f}" '
        f'viewBox="{vb}" preserveAspectRatio="{preserve}">{inner}</svg>'
    )


# =============================================================================
# 3. SVG Definitions & Drawing Helpers
# =============================================================================
def draw_defs() -> str:
    return f"""<defs>
  <filter id="cardShadow" x="-8%" y="-8%" width="118%" height="124%">
    <feDropShadow dx="0" dy="2" stdDeviation="3.2" flood-color="#0F2133" flood-opacity="0.065"/>
  </filter>
  <filter id="photoShadow" x="-6%" y="-6%" width="114%" height="118%">
    <feDropShadow dx="0" dy="2" stdDeviation="2.8" flood-color="#0F2133" flood-opacity="0.11"/>
  </filter>

  <linearGradient id="bgPhys" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#F6FAFE"/>
    <stop offset="100%" stop-color="#FCFDFE"/>
  </linearGradient>
  <linearGradient id="bgTrans" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#F8F7FD"/>
    <stop offset="100%" stop-color="#FDFCFE"/>
  </linearGradient>
  <linearGradient id="bgExp" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#F4FBF8"/>
    <stop offset="100%" stop-color="#FCFDFC"/>
  </linearGradient>
  <linearGradient id="bgLeft" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#F7F9FB"/>
    <stop offset="100%" stop-color="#FAFBFC"/>
  </linearGradient>

  <!-- Connectors -->
  <marker id="arrMain" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto">
    <path d="M 0.8 1.4 L 9.0 5.0 L 0.8 8.6 L 2.7 5.0 Z" fill="{PALETTE['arrow_main']}"/>
  </marker>
  <marker id="arrExp" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto">
    <path d="M 0.8 1.4 L 9.0 5.0 L 0.8 8.6 L 2.7 5.0 Z" fill="{PALETTE['arrow_exp']}"/>
  </marker>
  <!-- Original uniform attention & inflow tips -->
  <marker id="attention" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
    <path d="M0 0L6 3L0 6Z" fill="#658DAC"/>
  </marker>
  <marker id="inflowTip" markerWidth="4.8" markerHeight="4.8" refX="4.7" refY="2.4" orient="auto">
    <path d="M0 0L4.8 2.4L0 4.8Z" fill="#157AC0"/>
  </marker>

  <!-- Left column evenly expanded 3 photos (y=34..228, 295..489, 556..750) -->
  <clipPath id="clip-natural"><rect x="34" y="34" width="236" height="194" rx="8"/></clipPath>
  <clipPath id="clip-group"><rect x="34" y="295" width="236" height="194" rx="8"/></clipPath>
  <clipPath id="clip-experiment"><rect x="34" y="556" width="236" height="194" rx="8"/></clipPath>
  <clipPath id="clip-single_plant"><rect x="352" y="70" width="310" height="126" rx="7"/></clipPath>

  <clipPath id="clip-hdr-mech"><rect x="720" y="66" width="386" height="142" rx="10"/></clipPath>
  <clipPath id="clip-hdr-ref"><rect x="1156" y="66" width="322" height="142" rx="10"/></clipPath>
  <clipPath id="clip-hdr-trans"><rect x="660" y="306" width="278" height="184" rx="10"/></clipPath>
  <clipPath id="clip-hdr-loss"><rect x="1416" y="626" width="234" height="148" rx="10"/></clipPath>
  <clipPath id="clip-left-panel"><rect x="16" y="16" width="272" height="788" rx="12"/></clipPath>
  <clipPath id="clip-step1"><rect x="1064" y="614" width="312" height="40" rx="7"/></clipPath>
  <clipPath id="clip-step2"><rect x="1064" y="675" width="312" height="40" rx="7"/></clipPath>
  <clipPath id="clip-step3"><rect x="1064" y="736" width="312" height="40" rx="7"/></clipPath>
</defs>"""


def draw_section_header(x: float, y: float, title: str, accent: str, rule_x_start: float, rule_x_end: float, rule_color: str) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="4.5" height="20" rx="2.2" fill="{accent}"/>'
        f'<text x="{x + 13}" y="{y + 16.5}" font-size="18.5" font-weight="700" '
        f'letter-spacing="-0.15" fill="{PALETTE["ink_primary"]}">{title}</text>'
        f'<line x1="{rule_x_start}" y1="{y + 10.5}" x2="{rule_x_end}" y2="{y + 10.5}" '
        f'stroke="{rule_color}" stroke-width="1"/>'
    )


def draw_hex_configuration_orig_with_border(
    cx: float,
    cy: float,
    pitch: float,
    config: dict[int, str],
    node_r: float = 5.0,
    line_w: float = 0.85,
    mat_stroke: str = "#D0DBE6",
) -> str:
    """Original black/gray/yellow/white lattice + crisp outer regular hexagon border."""
    pts = hex_lattice_37(cx, cy, pitch)
    edges = hex_edges(pts, pitch)
    parts: list[str] = []

    # Outer regular hexagon border (kept per user request #3)
    poly = hex_boundary_polygon(cx, cy, pitch * 3.72)
    parts.append(
        f'<polygon points="{poly}" fill="#FFFFFF" fill-opacity="0.86" '
        f'stroke="{mat_stroke}" stroke-width="1.05" stroke-linejoin="round"/>'
    )

    for i, j in edges:
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#D0D0D0" stroke-width="{line_w:.2f}"/>'
        )

    for idx, (px, py) in enumerate(pts):
        fill = config.get(idx, "#ffffff")
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{node_r:.2f}" '
            f'fill="{fill}" stroke="#2f2f2f" stroke-width="{max(0.55, node_r * 0.14):.2f}"/>'
        )
    return "\n".join(parts)


def draw_token_column(cx: float, y_top: float, symbol: str, kind: str) -> str:
    """Uniform clean vertical token column (x_1..x_n or c_1..c_n), matching original semantics."""
    if kind == "input":
        fill, stroke = "#F1F7FC", "#3379B7"
    else:
        fill, stroke = "#FFF4E8", "#D98238"

    box_w, box_h = 26.0, 24.0
    slots = [
        ("1", y_top),
        ("2", y_top + 28.0),
        ("3", y_top + 56.0),
        ("dots", y_top + 87.5),
        ("i", y_top + 104.5),
        ("dots", y_top + 136.0),
        ("n", y_top + 153.0),
    ]
    parts: list[str] = []
    for sub, y0 in slots:
        if sub == "dots":
            for dy in (0.0, 5.0, 10.0):
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{y0 + dy:.1f}" r="1.4" fill="{PALETTE["ink_muted"]}"/>'
                )
            continue
        rx = cx - box_w / 2.0
        parts.append(
            f'<rect x="{rx:.1f}" y="{y0:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" rx="4.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.35"/>'
        )
        sub_style = 'font-style="italic"' if sub in ("i", "n") else 'font-style="normal"'
        parts.append(
            f'<text x="{cx:.1f}" y="{y0 + 15.6:.1f}" text-anchor="middle" fill="{PALETTE["ink_primary"]}" '
            f'font-family="{FONT_MATH}" font-size="15.8">'
            f'<tspan font-style="italic">{symbol}</tspan>'
            f'<tspan dy="3.0" dx="0.4" font-size="10.5" {sub_style}>{sub}</tspan></text>'
        )
    return "\n".join(parts)


def draw_spatial_transformer_v2(card_x: float, card_y: float, card_w: float, card_h: float) -> str:
    """
    Stacked card silhouette (request #2) + crisp card/header styling (request #1)
    + outer regular hexagon border (request #3), with original internal dots & uniform arrows.
    """
    parts: list[str] = []

    # Stacked multi-layer card effect (kept per user request #2)
    parts.append(
        f'<rect x="{card_x + 7}" y="{card_y + 7}" width="{card_w}" height="{card_h}" rx="10" '
        f'fill="#ECE8F8" stroke="#CFC7E6" stroke-width="0.9"/>'
    )
    parts.append(
        f'<rect x="{card_x + 3.5}" y="{card_y + 3.5}" width="{card_w}" height="{card_h}" rx="10" '
        f'fill="#F4F2FB" stroke="#C8BFE3" stroke-width="0.95"/>'
    )

    # Main elevated white card with clean header strip
    parts.append(
        f'<rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" '
        f'fill="#FFFFFF" stroke="{PALETTE["trans_bd"]}" stroke-width="1.25" filter="url(#cardShadow)"/>'
    )
    parts.append(
        f'<g clip-path="url(#clip-hdr-trans)">'
        f'<rect x="{card_x}" y="{card_y}" width="{card_w}" height="32" fill="{PALETTE["trans_soft"]}"/>'
        f'<line x1="{card_x}" y1="{card_y + 32}" x2="{card_x + card_w}" y2="{card_y + 32}" '
        f'stroke="#DDD6EE" stroke-width="1"/>'
        f'</g>'
    )
    parts.append(
        f'<text x="{card_x + card_w / 2:.1f}" y="{card_y + 21.5:.1f}" text-anchor="middle" '
        f'font-size="16" font-weight="700" fill="{PALETTE["trans_dark"]}">Spatial Transformer</text>'
    )

    # Internal 37-site hexagonal lattice: 100% verbatim from 参考图定稿/overview_linked.svg
    g_cx = card_x + card_w / 2.0
    g_cy = card_y + 109.0
    orig_cx, orig_cy = 812.0, 415.2205
    orig_pitch = 22.576271186440675

    # Outer regular hexagon border (kept per user request #3)
    poly = hex_boundary_polygon(g_cx, g_cy, orig_pitch * 3.52)
    parts.append(
        f'<polygon points="{poly}" fill="#FAF9FE" stroke="#DFDAEE" stroke-width="0.95" stroke-linejoin="round"/>'
    )

    dx, dy = g_cx - orig_cx, g_cy - orig_cy
    verbatim_interior = """<circle cx="800.7118644067797" cy="356.56610169491523" r="1.8" fill="#000000"/><circle cx="823.2881355932203" cy="356.56610169491523" r="1.8" fill="#000000"/><circle cx="845.8644067796611" cy="356.56610169491523" r="1.8" fill="#000000"/><circle cx="766.8474576271186" cy="376.1171525423729" r="1.8" fill="#000000"/><circle cx="789.4237288135594" cy="376.1171525423729" r="1.8" fill="#000000"/><circle cx="812.0" cy="376.1171525423729" r="1.8" fill="#000000"/><circle cx="857.1525423728814" cy="376.1171525423729" r="1.8" fill="#000000"/><circle cx="755.5593220338983" cy="395.6682033898305" r="1.8" fill="#000000"/><circle cx="778.1355932203389" cy="395.6682033898305" r="1.8" fill="#000000"/><circle cx="800.7118644067797" cy="395.6682033898305" r="1.8" fill="#000000"/><circle cx="823.2881355932203" cy="395.6682033898305" r="1.8" fill="#000000"/><circle cx="845.8644067796611" cy="395.6682033898305" r="1.8" fill="#000000"/><circle cx="868.4406779661017" cy="395.6682033898305" r="1.8" fill="#000000"/><circle cx="766.8474576271186" cy="415.2217627118644" r="1.8" fill="#000000"/><circle cx="789.4237288135594" cy="415.2217627118644" r="1.8" fill="#000000"/><circle cx="812.0" cy="415.2217627118644" r="1.8" fill="#000000"/><circle cx="834.5762711864406" cy="415.2217627118644" r="1.8" fill="#000000"/><circle cx="879.728813559322" cy="415.2217627118644" r="1.8" fill="#000000"/><circle cx="778.1355932203389" cy="434.772813559322" r="1.8" fill="#000000"/><circle cx="800.7118644067797" cy="434.772813559322" r="1.8" fill="#000000"/><circle cx="823.2881355932203" cy="434.772813559322" r="1.8" fill="#000000"/><circle cx="845.8644067796611" cy="434.772813559322" r="1.8" fill="#000000"/><circle cx="868.4406779661017" cy="434.772813559322" r="1.8" fill="#000000"/><circle cx="766.8474576271186" cy="454.32386440677965" r="1.8" fill="#000000"/><circle cx="812.0" cy="454.32386440677965" r="1.8" fill="#000000"/><circle cx="834.5762711864406" cy="454.32386440677965" r="1.8" fill="#000000"/><circle cx="857.1525423728814" cy="454.32386440677965" r="1.8" fill="#000000"/><circle cx="778.1355932203389" cy="473.8749152542373" r="1.8" fill="#000000"/><circle cx="823.2881355932203" cy="473.8749152542373" r="1.8" fill="#000000"/><path d="M774.0258167128014 361.9836414555197 Q758.4277041629357 383.1432490930411 747.7162825678123 407.1241511704984" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><path d="M828.0391716270586 377.9896720617115 Q787.9948934267504 389.8704723611897 751.8390977645347 410.73102577961964" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><path d="M850.410705105714 414.3342773524231 Q801.70468883189 408.3299455769316 752.9986725580661 414.0943825315645" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><path d="M752.7500181017601 428.58025258531563 Q751.1608168564674 425.43305613068713 749.3054234859335 422.43955027954655" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><path d="M784.871127313762 449.2727437802136 Q769.7174591589776 432.97836662060195 751.5601045203612 420.1524496039832" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><path d="M796.6592506617753 468.4144828689924 Q776.5786261498713 441.99448757887257 751.1122641215782 420.75707265479275" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><path d="M840.4707801726499 469.73380525514426 Q799.5269749365698 438.81010313882456 752.3945064307261 418.6057946768296" fill="none" stroke="#7AA1C4" stroke-width="1.1" marker-end="url(#attention)"/><circle cx="778.1355932203389" cy="356.56610169491523" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/><circle cx="834.5762711864406" cy="376.1171525423729" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/><circle cx="744.271186440678" cy="415.2217627118644" r="7" fill="#D98238" stroke="white" stroke-width="1"/><circle cx="857.1525423728814" cy="415.2217627118644" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/><circle cx="755.5593220338983" cy="434.772813559322" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/><circle cx="789.4237288135594" cy="454.32386440677965" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/><circle cx="800.7118644067797" cy="473.8749152542373" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/><circle cx="845.8644067796611" cy="473.8749152542373" r="5.8" fill="#3379B7" stroke="white" stroke-width="1"/>"""
    parts.append(f'<g transform="translate({dx:.3f}, {dy:.3f})">{verbatim_interior}</g>')

    return "\n".join(parts)


def draw_spatial_coefficients_v2(cx: float, cy: float, pitch: float = 23.8) -> str:
    """Original black dots + uniform orange-ringed c_1..c_8 circles + outer regular hexagon border."""
    pts = hex_lattice_37(cx, cy, pitch)
    parts: list[str] = []

    # Outer regular hexagon border (kept per user request #3)
    poly = hex_boundary_polygon(cx, cy, pitch * 3.76)
    parts.append(
        f'<polygon points="{poly}" fill="#FFFFFF" fill-opacity="0.86" '
        f'stroke="#E2D7CE" stroke-width="1.05" stroke-linejoin="round"/>'
    )

    active_map = {site: k + 1 for k, site in enumerate(ACTIVE_8_INDICES)}
    for idx, (px, py) in enumerate(pts):
        if idx not in active_map:
            parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.8" fill="#000000"/>')

    for site, num in active_map.items():
        px, py = pts[site]
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="11.2" fill="#FFF4E8" stroke="#D98238" stroke-width="1.45"/>'
        )
        parts.append(
            f'<text x="{px:.2f}" y="{py + 4.1:.2f}" text-anchor="middle" fill="{PALETTE["ink_primary"]}" '
            f'font-family="{FONT_MATH}" font-size="15.2">'
            f'<tspan font-style="italic">c</tspan>'
            f'<tspan dy="2.7" dx="0.4" font-size="10.0" font-style="normal">{num}</tspan></text>'
        )

    return "\n".join(parts)


def draw_inflow_directions_orig(cx: float, cy: float) -> str:
    """Exact original 6-inflow-directions graphic (clean central green hex + 6x3 blue arrows)."""
    parts: list[str] = []
    for deg in (30, 90, 150, 210, 270, 330):
        rad = math.radians(deg)
        dx, dy = -math.cos(rad), -math.sin(rad)
        px, py = -dy, dx
        r_start = 50.0
        r_end = 24.5
        for off in (-6.0, 0.0, 6.0):
            x1 = cx + math.cos(rad) * r_start + px * off
            y1 = cy + math.sin(rad) * r_start + py * off
            x2 = cx + math.cos(rad) * r_end + px * off
            y2 = cy + math.sin(rad) * r_end + py * off
            parts.append(
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                f'stroke="#157AC0" stroke-width="1.28" marker-end="url(#inflowTip)"/>'
            )

    poly = hex_boundary_polygon(cx, cy, 20.0)
    parts.append(
        f'<polygon points="{poly}" fill="#E5F3EB" stroke="#14784C" stroke-width="1.6" stroke-linejoin="round"/>'
    )
    return "\n".join(parts)


def draw_multiply_glyph(cx: float, cy: float, half: float, color: str, sw: float = 2.4) -> str:
    return (
        f'<line x1="{cx - half:.2f}" y1="{cy - half:.2f}" x2="{cx + half:.2f}" y2="{cy + half:.2f}" '
        f'stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"/>'
        f'<line x1="{cx + half:.2f}" y1="{cy - half:.2f}" x2="{cx - half:.2f}" y2="{cy + half:.2f}" '
        f'stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"/>'
    )


# =============================================================================
# 4. Assemble Full SVG (v2)
# =============================================================================
def build_svg(embed_images: bool = False) -> str:
    def img_href(filename: str) -> str:
        if not embed_images:
            return f"assets/{filename}"
        p = ASSETS_DIR / filename
        ext = p.suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    # STIX math equations
    eq_mech = render_math_svg(
        r"$F_i^{\mathrm{iso}} = F_{\mathrm{stem}} + F_{\mathrm{blades}}$",
        x=766, y=111, target_w=294, target_h=34, fontsize=19, color=PALETTE["ink_primary"],
    )
    eq_ref = render_math_svg(
        r"$\left[F_1^{\mathrm{iso}},\, F_2^{\mathrm{iso}},\, \ldots,\, F_n^{\mathrm{iso}}\right]$",
        x=1182, y=111, target_w=270, target_h=34, fontsize=19, color=PALETTE["ink_primary"],
    )
    eq_fhat = render_math_svg(
        r"$\hat{F} = \sum_{i} c_i F_i^{\mathrm{iso}}$",
        x=1456, y=449, target_w=154, target_h=38, fontsize=18.5, color=PALETTE["ink_primary"],
    )
    eq_fhat_sym = render_math_svg(
        r"$\hat{F}$",
        x=1533, y=628.2, target_w=19, target_h=24, fontsize=16.5, color="#6B470D",
    )
    eq_f_sym = render_math_svg(
        r"$F$",
        x=1588, y=633.2, target_w=17, target_h=17.5, fontsize=16.5, color="#6B470D",
    )
    eq_loss = render_math_svg(
        r"$L = \frac{1}{B}\sum_{b=1}^{B}\left[\frac{\hat{F}_b - F_b}{\max(|F_b|,\,\varepsilon_{\mathrm{tr}})}\right]^2$",
        x=1427, y=674, target_w=212, target_h=82, fontsize=18, color=PALETTE["ink_primary"],
    )

    AXIS_X = 1533.0
    ROW2_CY = 404.0
    ROW3_CY = 674.0

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        draw_defs(),
        f'<g font-family="{FONT_SANS}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{PALETTE["bg_canvas"]}"/>',

        # =====================================================================
        # 4 MAIN PANEL CONTAINERS (kept from top-journal style)
        # =====================================================================
        f'<rect x="16" y="16" width="272" height="788" rx="12" fill="url(#bgLeft)" '
        f'stroke="{PALETTE["panel_left_bd"]}" stroke-width="1.15"/>',
        f'<g clip-path="url(#clip-left-panel)">'
        f'<rect x="16" y="16" width="272" height="3.5" fill="{PALETTE["exp_dark"]}"/>'
        f'</g>',

        f'<rect x="320" y="16" width="1344" height="222" rx="12" fill="url(#bgPhys)" '
        f'stroke="{PALETTE["panel_r1_bd"]}" stroke-width="1.15"/>',

        f'<rect x="320" y="254" width="1344" height="284" rx="12" fill="url(#bgTrans)" '
        f'stroke="{PALETTE["panel_r2_bd"]}" stroke-width="1.15"/>',

        f'<rect x="320" y="554" width="1344" height="250" rx="12" fill="url(#bgExp)" '
        f'stroke="{PALETTE["panel_r3_bd"]}" stroke-width="1.15"/>',

        # =====================================================================
        # SECTION HEADERS (kept from top-journal style)
        # =====================================================================
        draw_section_header(338, 30, "Single-plant physical reference", PALETTE["phys_dark"], 636, 1646, "#D8E5F0"),
        draw_section_header(338, 268, "Spatial correction from plant interactions", PALETTE["trans_dark"], 726, 1646, "#E2DCEF"),
        draw_section_header(338, 568, "Experimental data &amp; supervision", PALETTE["exp_dark"], 658, 1646, "#D1E6DD"),

        # =====================================================================
        # LEFT COLUMN: 3 Photo Blocks Evenly Spread to Fill Entire Panel
        # Top margin = 18px (y=34), Bottom margin = 18px (y=786), Gap = 31px
        # =====================================================================
        # Block 1: Aquatic vegetation (Photo y=34..228, Caption y=234..264)
        f'<rect x="34" y="34" width="236" height="194" rx="8" fill="#FFFFFF" filter="url(#photoShadow)"/>',
        f'<image id="natural" data-replaceable="true" x="34" y="34" width="236" height="194" '
        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-natural)" href="{img_href("natural.jpg")}"/>',
        f'<rect x="34" y="34" width="236" height="194" rx="8" fill="none" stroke="#0F2133" stroke-opacity="0.14" stroke-width="1"/>',
        f'<rect x="34" y="234" width="236" height="30" rx="7" fill="#FFFFFF" stroke="#DCE4EC" stroke-width="0.95"/>',
        f'<text x="152" y="254" text-anchor="middle" font-size="15" font-weight="600" fill="{PALETTE["ink_primary"]}">Aquatic vegetation</text>',

        # Arrow 1 -> 2 (centered in 264..295)
        f'<path d="M 152 269 V 289" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.5" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # Block 2: Biomimetic plant group (Photo y=295..489, Caption y=495..525)
        f'<rect x="34" y="295" width="236" height="194" rx="8" fill="#FFFFFF" filter="url(#photoShadow)"/>',
        f'<image id="group" data-replaceable="true" x="34" y="295" width="236" height="194" '
        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-group)" href="{img_href("group.jpeg")}"/>',
        f'<rect x="34" y="295" width="236" height="194" rx="8" fill="none" stroke="#0F2133" stroke-opacity="0.14" stroke-width="1"/>',
        f'<rect x="34" y="495" width="236" height="30" rx="7" fill="#FFFFFF" stroke="#DCE4EC" stroke-width="0.95"/>',
        f'<text x="152" y="515" text-anchor="middle" font-size="15" font-weight="600" fill="{PALETTE["ink_primary"]}">Biomimetic plant group</text>',

        # Arrow 2 -> 3 (centered in 525..556)
        f'<path d="M 152 530 V 550" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.5" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # Block 3: Experiment and data acquisition (Photo y=556..750, Caption y=756..786)
        f'<rect x="34" y="556" width="236" height="194" rx="8" fill="#FFFFFF" filter="url(#photoShadow)"/>',
        f'<image id="experiment" data-replaceable="true" x="34" y="556" width="236" height="194" '
        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-experiment)" href="{img_href("experiment.jpeg")}"/>',
        f'<rect x="34" y="556" width="236" height="194" rx="8" fill="none" stroke="#0F2133" stroke-opacity="0.14" stroke-width="1"/>',
        f'<rect x="34" y="756" width="236" height="30" rx="7" fill="#FFFFFF" stroke="#DCE4EC" stroke-width="0.95"/>',
        f'<text x="152" y="776" text-anchor="middle" font-size="14.2" font-weight="600" fill="{PALETTE["ink_primary"]}">Experiment and data acquisition</text>',

        # =====================================================================
        # BRANCHING CONNECTORS: Left Column -> Right 3 Bands
        # =====================================================================
        # From middle photo center (y=392) -> splits UP to Row 1 and RIGHT to Row 2
        f'<path d="M 288 392 H 303" fill="none" stroke="{PALETTE["arrow_exp"]}" stroke-width="1.6" stroke-linecap="round"/>',
        f'<circle cx="303" cy="392" r="2.6" fill="{PALETTE["arrow_exp"]}"/>',
        f'<path d="M 303 392 V 143 Q 303 135 311 135 H 336" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#arrExp)"/>',
        f'<path d="M 303 392 V 396 Q 303 404 311 404 H 336" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#arrExp)"/>',
        # From bottom photo -> Row 3
        f'<path d="M 288 {ROW3_CY:.0f} H 336" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.6" stroke-linecap="round" marker-end="url(#arrExp)"/>',

        # =====================================================================
        # ROW 1: Single-plant physical reference
        # =====================================================================
        f'<rect x="346" y="66" width="322" height="134" rx="10" fill="#FFFFFF" '
        f'stroke="#D2E0EC" stroke-width="1.05" filter="url(#cardShadow)"/>',
        f'<image id="single_plant" data-replaceable="true" x="352" y="70" width="310" height="126" '
        f'preserveAspectRatio="xMidYMid meet" clip-path="url(#clip-single_plant)" href="{img_href("single_plant.jpg")}"/>',
        f'<text x="507" y="222" text-anchor="middle" font-size="14.8" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Rigid stem + flexible blades</text>',

        f'<path d="M 674 135 H 712" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # Fixed mechanical model
        f'<rect x="720" y="66" width="386" height="142" rx="10" fill="#FFFFFF" '
        f'stroke="{PALETTE["phys_bd"]}" stroke-width="1.15" filter="url(#cardShadow)"/>',
        f'<g clip-path="url(#clip-hdr-mech)">'
        f'<rect x="720" y="66" width="386" height="34" fill="{PALETTE["phys_soft"]}"/>'
        f'<line x1="720" y1="100" x2="1106" y2="100" stroke="#D2E2F0" stroke-width="1"/>'
        f'</g>',
        f'<text x="740" y="88.5" font-size="16.5" font-weight="700" fill="{PALETTE["phys_dark"]}">Fixed mechanical model</text>',
        eq_mech,
        f'<line x1="740" y1="154" x2="1086" y2="154" stroke="#E8EFF6" stroke-width="0.9"/>',
        f'<text x="913" y="175" text-anchor="middle" font-size="14.2" font-weight="500" fill="{PALETTE["ink_secondary"]}">Blade reconfiguration + leaf sheltering</text>',
        f'<text x="913" y="196" text-anchor="middle" font-size="13.5" font-weight="400" fill="{PALETTE["ink_muted"]}">Zhu et al. (2026)</text>',

        f'<path d="M 1112 135 H 1148" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # Reference forces
        f'<rect x="1156" y="66" width="322" height="142" rx="10" fill="#FFFFFF" '
        f'stroke="{PALETTE["phys_bd"]}" stroke-width="1.15" filter="url(#cardShadow)"/>',
        f'<g clip-path="url(#clip-hdr-ref)">'
        f'<rect x="1156" y="66" width="322" height="34" fill="{PALETTE["phys_soft"]}"/>'
        f'<line x1="1156" y1="100" x2="1478" y2="100" stroke="#D2E2F0" stroke-width="1"/>'
        f'</g>',
        f'<text x="1176" y="88.5" font-size="16.5" font-weight="700" fill="{PALETTE["phys_dark"]}">Reference forces</text>',
        eq_ref,
        f'<line x1="1176" y1="154" x2="1458" y2="154" stroke="#E8EFF6" stroke-width="0.9"/>',
        f'<text x="1317" y="184" text-anchor="middle" font-size="14.5" font-weight="500" fill="{PALETTE["ink_secondary"]}">'
        f'<tspan font-family="{FONT_MATH}" font-style="italic" font-size="16" fill="{PALETTE["ink_primary"]}">U</tspan>'
        f'  ·  orientation  ·  flexural rigidity</text>',

        # Output arrow: Reference forces -> Multiply node
        f'<path d="M 1480 135 H {AXIS_X - 12:.0f} Q {AXIS_X:.0f} 135 {AXIS_X:.0f} 147 V {ROW2_CY - 34:.0f}" '
        f'fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.6" '
        f'stroke-linecap="round" stroke-linejoin="round" marker-end="url(#arrMain)"/>',

        # =====================================================================
        # ROW 2: Spatial correction from plant interactions
        # =====================================================================
        # 2A. Configuration (original dot colors + outer hex border)
        draw_hex_configuration_orig_with_border(430, ROW2_CY, 23.8, MAIN_CONFIG, node_r=5.0, line_w=0.88),
        f'<text x="430" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Configuration</text>',

        f'<path d="M 526 {ROW2_CY:.0f} H 562" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2B. Inputs
        draw_token_column(585, 311, "x", "input"),
        f'<text x="585" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Inputs</text>',

        f'<path d="M 608 {ROW2_CY:.0f} H 650" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2C. Spatial Transformer (stacked layers + outer hex border + original internal arrows/dots)
        draw_spatial_transformer_v2(660, 306, 278, 184),
        f'<text x="799" y="518" text-anchor="middle" font-size="14.8" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Aggregate spatial information</text>',

        f'<path d="M 951 {ROW2_CY:.0f} H 991" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2D. Spatial coefficients (original uniform orange rings & black dots + outer hex border)
        draw_spatial_coefficients_v2(1090, ROW2_CY, 23.8),
        f'<text x="1090" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Spatial coefficients</text>',

        f'<path d="M 1188 {ROW2_CY:.0f} H 1232" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2E. Outputs
        draw_token_column(1256, 311, "c", "output"),
        f'<text x="1256" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Outputs</text>',

        # Arrow 2E -> Multiply node with crisp c_i > 0
        f'<path d="M 1282 {ROW2_CY:.0f} H {AXIS_X - 35:.0f}" fill="none" stroke="{PALETTE["arrow_main"]}" '
        f'stroke-width="1.6" stroke-linecap="round" marker-end="url(#arrMain)"/>',
        f'<rect x="1352" y="366" width="76" height="27" rx="13.5" fill="{PALETTE["coeff_soft"]}" '
        f'stroke="{PALETTE["coeff_bd"]}" stroke-width="1.05"/>',
        f'<text x="1390" y="384.5" text-anchor="middle" font-family="{FONT_MATH}" font-size="17" '
        f'fill="{PALETTE["coeff_dark"]}">'
        f'<tspan font-style="italic">c</tspan><tspan dy="3" font-size="11.5" font-style="italic">i</tspan>'
        f'<tspan dy="-3" font-family="{FONT_SANS}" font-size="15" font-weight="600"> &gt; 0</tspan></text>',

        # 2F. Multiply operator node (clean crisp circle without extra halo)
        f'<circle cx="{AXIS_X:.0f}" cy="{ROW2_CY:.0f}" r="28" fill="#FFFFFF" stroke="#29485C" '
        f'stroke-width="2.1" filter="url(#cardShadow)"/>',
        draw_multiply_glyph(AXIS_X, ROW2_CY, 9.8, "#29485C", sw=2.6),
        eq_fhat,
        f'<text x="{AXIS_X:.0f}" y="518" text-anchor="middle" font-size="14.8" font-weight="600" '
        f'fill="{PALETTE["ink_secondary"]}">Predicted total drag</text>',

        f'<path d="M {AXIS_X:.0f} 528 V 618" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.6" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # =====================================================================
        # ROW 3: Experimental data & supervision
        # =====================================================================
        # 3A. 17 configurations (original black/gray/yellow dot colors + outer hex border)
        draw_hex_configuration_orig_with_border(390, ROW3_CY, 11.4, MINI_CONFIG_1, node_r=2.45, line_w=0.52, mat_stroke="#CFE0DA"),
        draw_hex_configuration_orig_with_border(482, ROW3_CY, 11.4, MINI_CONFIG_2, node_r=2.45, line_w=0.52, mat_stroke="#CFE0DA"),
        f'<circle cx="534" cy="{ROW3_CY:.0f}" r="2.0" fill="{PALETTE["exp_dark"]}"/>',
        f'<circle cx="543" cy="{ROW3_CY:.0f}" r="2.0" fill="{PALETTE["exp_dark"]}"/>',
        f'<circle cx="552" cy="{ROW3_CY:.0f}" r="2.0" fill="{PALETTE["exp_dark"]}"/>',
        draw_hex_configuration_orig_with_border(604, ROW3_CY, 11.4, MINI_CONFIG_17, node_r=2.45, line_w=0.52, mat_stroke="#CFE0DA"),
        f'<text x="497" y="754" text-anchor="middle" font-size="15.5" font-weight="700" '
        f'fill="{PALETTE["ink_primary"]}">17 configurations</text>',

        draw_multiply_glyph(670, ROW3_CY, 7.2, PALETTE["exp_dark"], sw=2.1),

        # 3B. 6 inflow directions (original clean graphic)
        draw_inflow_directions_orig(758, ROW3_CY),
        f'<text x="758" y="754" text-anchor="middle" font-size="15.5" font-weight="700" '
        f'fill="{PALETTE["ink_primary"]}">6 inflow directions</text>',

        draw_multiply_glyph(846, ROW3_CY, 7.2, PALETTE["exp_dark"], sw=2.1),

        # 3C. 3 inflow speeds (original inflow_speed.png blended cleanly onto panel)
        f'<svg x="888" y="628" width="112" height="90" viewBox="154 277 911 725">'
        f'<image href="{img_href("inflow_speed.png")}" width="1254" height="1254" style="mix-blend-mode:multiply"/>'
        f'</svg>',
        f'<text x="944" y="754" text-anchor="middle" font-size="15.5" font-weight="700" '
        f'fill="{PALETTE["ink_primary"]}">3 inflow speeds</text>',
        f'<text x="944" y="777" text-anchor="middle" font-size="14" font-weight="500" fill="{PALETTE["ink_secondary"]}">'
        f'<tspan font-family="{FONT_MATH}" font-style="italic" font-size="15.5" fill="{PALETTE["ink_primary"]}">U</tspan>'
        f' = 0.2, 0.3, 0.4 m/s</text>',

        # Arrow: 3 inflow speeds -> Pipeline step 1
        f'<path d="M 1011 {ROW3_CY:.0f} H 1028 Q 1036 {ROW3_CY:.0f} 1036 {ROW3_CY - 8:.0f} '
        f'V 642 Q 1036 634 1044 634 H 1057" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#arrExp)"/>',

        # 3D. Data processing pipeline
        f'<rect x="1064" y="614" width="312" height="40" rx="7" fill="#FFFFFF" '
        f'stroke="#C3DDD3" stroke-width="1.1" filter="url(#cardShadow)"/>',
        f'<g clip-path="url(#clip-step1)"><rect x="1064" y="614" width="5" height="40" fill="{PALETTE["exp_dark"]}"/></g>',
        f'<text x="1222" y="639" text-anchor="middle" font-size="14" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Process data and average paired runs</text>',

        f'<path d="M 1220 656 V 670" fill="none" stroke="{PALETTE["arrow_exp"]}" stroke-width="1.5" '
        f'stroke-linecap="round" marker-end="url(#arrExp)"/>',

        f'<rect x="1064" y="675" width="312" height="40" rx="7" fill="#FFFFFF" '
        f'stroke="#C4D7E8" stroke-width="1.1" filter="url(#cardShadow)"/>',
        f'<g clip-path="url(#clip-step2)"><rect x="1064" y="675" width="5" height="40" fill="{PALETTE["phys_mid"]}"/></g>',
        f'<text x="1222" y="700" text-anchor="middle" font-size="14" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Build dataset (287 conditions)</text>',

        f'<path d="M 1220 717 V 731" fill="none" stroke="{PALETTE["arrow_exp"]}" stroke-width="1.5" '
        f'stroke-linecap="round" marker-end="url(#arrExp)"/>',

        f'<rect x="1064" y="736" width="312" height="40" rx="7" fill="#FFFFFF" '
        f'stroke="#D2CBE6" stroke-width="1.1" filter="url(#cardShadow)"/>',
        f'<g clip-path="url(#clip-step3)"><rect x="1064" y="736" width="5" height="40" fill="{PALETTE["trans_mid"]}"/></g>',
        f'<text x="1222" y="761" text-anchor="middle" font-size="14" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Split into training, validation and test sets</text>',

        f'<path d="M 1378 756 H 1390 Q 1397 756 1397 749 V 710 Q 1397 703 1404 703 H 1412" '
        f'fill="none" stroke="{PALETTE["arrow_exp"]}" stroke-width="1.55" '
        f'stroke-linecap="round" stroke-linejoin="round" marker-end="url(#arrExp)"/>',

        # 3E. Compare F_hat and F (Loss card)
        f'<rect x="1416" y="626" width="234" height="148" rx="10" fill="{PALETTE["loss_bg"]}" '
        f'stroke="{PALETTE["loss_bd"]}" stroke-width="1.2" filter="url(#cardShadow)"/>',
        f'<g clip-path="url(#clip-hdr-loss)">'
        f'<rect x="1416" y="626" width="234" height="34" fill="{PALETTE["loss_soft"]}"/>'
        f'<line x1="1416" y1="660" x2="1650" y2="660" stroke="#E7D7B2" stroke-width="1"/>'
        f'</g>',
        f'<text x="1463" y="648.5" font-size="15.8" font-weight="700" fill="{PALETTE["loss_dark"]}">Compare</text>',
        eq_fhat_sym,
        f'<text x="1557" y="648.5" font-size="15.8" font-weight="700" fill="{PALETTE["loss_dark"]}">and</text>',
        eq_f_sym,
        eq_loss,

        '</g>',
        '</svg>',
    ]
    return "\n".join(svg_parts)


def build_editor_html(standalone_svg: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>主图定稿风格升级版 v2 — 预览与换图工具</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #eef2f6; font-family: 'Helvetica Neue', Arial, 'Microsoft YaHei', sans-serif; color: #0f2133; }}
  header {{ padding: 14px 24px; background: #ffffff; border-bottom: 1px solid #d5dee8; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
  header b {{ font-size: 16px; margin-right: 8px; }}
  select, input, button {{ font-size: 14px; padding: 6px 10px; border-radius: 6px; border: 1px solid #c5d2e0; background: #fff; color: #0f2133; }}
  button {{ background: #1b5280; color: #fff; border-color: #1b5280; cursor: pointer; font-weight: 600; }}
  button:hover {{ background: #154066; }}
  main {{ max-width: 1720px; margin: 20px auto; padding: 16px; background: #ffffff; border-radius: 10px; box-shadow: 0 2px 12px rgba(15,33,51,0.08); }}
  svg {{ width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<header>
  <b>主图 v2 · 图片替换与导出</b>
  <label>替换槽位：
    <select id="slot">
      <option value="natural">Aquatic vegetation（自然植被）</option>
      <option value="group">Biomimetic plant group（仿生群体）</option>
      <option value="experiment">Experiment and data acquisition（实验装置）</option>
      <option value="single_plant">Single-plant schematic（单株示意）</option>
    </select>
  </label>
  <input type="file" id="file" accept="image/*">
  <button id="export">导出独立 SVG</button>
</header>
<main>{standalone_svg}</main>
<script>
document.getElementById('file').onchange = function() {{
  const f = this.files[0];
  if (!f) return;
  const target = document.getElementById(document.getElementById('slot').value);
  const r = new FileReader();
  r.onload = () => target.setAttribute('href', r.result);
  r.readAsDataURL(f);
}};
document.getElementById('export').onclick = function() {{
  const s = new XMLSerializer().serializeToString(document.querySelector('main svg'));
  const u = URL.createObjectURL(new Blob([s], {{ type: 'image/svg+xml' }}));
  const a = document.createElement('a');
  a.href = u;
  a.download = 'overview_v2_updated.svg';
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}};
</script>
</body>
</html>
"""


def main() -> None:
    linked_svg = build_svg(embed_images=False)
    standalone_svg = build_svg(embed_images=True)

    linked_path = BASE_DIR / "overview_v2_linked.svg"
    standalone_path = BASE_DIR / "overview_v2.svg"
    editor_path = BASE_DIR / "编辑与换图.html"
    preview_path = BASE_DIR / "_render_preview.html"

    linked_path.write_text(linked_svg, encoding="utf-8")
    standalone_path.write_text(standalone_svg, encoding="utf-8")
    editor_path.write_text(build_editor_html(standalone_svg), encoding="utf-8")

    preview_html = (
        f'<!doctype html><meta charset="utf-8">'
        f'<style>@page{{size:{W}px {H}px;margin:0}}html,body{{margin:0;padding:0;width:{W}px;height:{H}px;overflow:hidden;background:#fff}}svg{{display:block}}</style>'
        f'{standalone_svg}'
    )
    preview_path.write_text(preview_html, encoding="utf-8")
    print("Generated:")
    print(" -", linked_path)
    print(" -", standalone_path)
    print(" -", editor_path)


if __name__ == "__main__":
    main()
