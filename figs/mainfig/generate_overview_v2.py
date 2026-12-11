#!/usr/bin/env python3
"""
Top-journal overview schematic (v2 — tailored from 参考图定稿).

Retains from the top-journal redesign:
  1. Refined panel surfaces, card framing/shadows, left-accent section headers,
     aligned typography, and STIX math rendering.
  2. Multi-layer stacked card silhouette on the Spatial Transformer module.
  3. Crisp outer regular hexagonal borders around the Row 3 lattices.
Plus new adjustments:
  4. Left column's three photo+caption blocks are evenly expanded & distributed
     to fill the full vertical height of the left panel with uniform 18px margins.
  5. Row 2 shows the same eight scattered plants in three Cartesian plots.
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


# Normalized Cartesian coordinates and rigidity colors in coefficient order.
SCATTER_PLANTS_8 = [
    (-0.74, 0.72, "#ffff00"),  # c_1
    (0.28, 0.80, "#000000"),  # c_2
    (-0.78, -0.15, "#808080"),  # c_3
    (-0.22, 0.34, "#808080"),  # c_4
    (0.80, 0.46, "#808080"),  # c_5
    (-0.36, -0.74, "#000000"),  # c_6
    (0.34, -0.34, "#ffff00"),  # c_7
    (0.84, -0.68, "#808080"),  # c_8
]
TARGET_PLANT_IDX = 2  # c_3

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
  <marker id="axisArrow" markerWidth="5.5" markerHeight="5.5" refX="4.8" refY="2.75" orient="auto">
    <path d="M0 0L5.5 2.75L0 5.5Z" fill="#5B7287"/>
  </marker>
  <!-- Attention and inflow tips -->
  <marker id="attention" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
    <path d="M0 1.2L6 3L0 4.8Z" fill="#658DAC"/>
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
  <clipPath id="clip-hdr-trans"><rect x="668" y="305" width="250" height="186" rx="10"/></clipPath>
  <clipPath id="clip-hdr-loss"><rect x="1416" y="626" width="234" height="148" rx="10"/></clipPath>
  <clipPath id="clip-left-panel"><rect x="16" y="16" width="272" height="788" rx="12"/></clipPath>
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


def draw_xy_axes(
    box_cx: float,
    box_cy: float,
    *,
    fill: str,
    stroke: str,
    fill_opacity: float = 1.0,
) -> str:
    ox, oy = box_cx, box_cy
    x_half, y_half = 88, 58
    right, top = ox + x_half, oy - y_half
    return "\n".join([
        f'<rect x="{ox - 100:g}" y="{oy - 67:g}" width="200" height="134" rx="8.5" '
        f'fill="{fill}" fill-opacity="{fill_opacity:g}" stroke="{stroke}" stroke-width="1.05"/>',
        '<g stroke="#5B7287" stroke-width="1.35" stroke-linecap="round" marker-end="url(#axisArrow)">'
        f'<line x1="{ox - x_half:g}" y1="{oy:g}" x2="{right:g}" y2="{oy:g}"/>'
        f'<line x1="{ox:g}" y1="{oy + y_half:g}" x2="{ox:g}" y2="{top:g}"/>'
        '</g>',
        f'<g font-family="{FONT_MATH}" font-style="italic" font-size="13" fill="#5B7287">'
        f'<text x="{right - 2:g}" y="{oy + 14:g}" text-anchor="middle">x</text>'
        f'<text x="{ox - 10:g}" y="{top + 5:g}" text-anchor="middle">y</text>'
        f'<text x="{ox - 7:g}" y="{oy + 11:g}" text-anchor="end" opacity="0.75">O</text>'
        '</g>',
    ])


def draw_plant_axes(
    cx: float,
    cy: float,
    stroke: str,
    *,
    fill: str = "#FFFFFF",
    fill_opacity: float = 0.88,
) -> tuple[str, list[tuple[float, float, str]]]:
    axes = draw_xy_axes(cx, cy, fill=fill, stroke=stroke, fill_opacity=fill_opacity)
    plot_rx, plot_ry = 76, 48
    plants = [(cx + u * plot_rx, cy - v * plot_ry, color) for u, v, color in SCATTER_PLANTS_8]
    return axes, plants


def draw_scatter_configuration(cx: float, cy: float) -> str:
    axes, plants = draw_plant_axes(cx, cy, "#D0DBE6")
    parts = [axes]
    for px, py, color in plants:
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5.6" '
            f'fill="{color}" stroke="#2f2f2f" stroke-width="0.8"/>'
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
        ("N", y_top + 153.0),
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
        sub_style = 'font-style="italic"' if sub in ("i", "N") else 'font-style="normal"'
        parts.append(
            f'<text x="{cx:.1f}" y="{y0 + 15.6:.1f}" text-anchor="middle" fill="{PALETTE["ink_primary"]}" '
            f'font-family="{FONT_MATH}" font-size="15.8">'
            f'<tspan font-style="italic">{symbol}</tspan>'
            f'<tspan dy="3.0" dx="0.4" font-size="10.5" {sub_style}>{sub}</tspan></text>'
        )
    return "\n".join(parts)


def draw_spatial_transformer_v2(card_x: float, card_y: float, card_w: float, card_h: float) -> str:
    """Stacked transformer card with attention on scattered plant coordinates."""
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

    g_cx = card_x + card_w / 2
    g_cy = card_y + (32 + card_h) / 2
    axes, plants = draw_plant_axes(g_cx, g_cy, "#E4DFF2", fill="#FAF9FE", fill_opacity=1.0)
    parts.append(axes)
    tx, ty, _ = plants[TARGET_PLANT_IDX]
    source_r, target_r = 5.6, 7.0

    # Fan the arrivals around c_3, routing c_5 below c_4 and c_8 between c_6 and c_7.
    control_offsets = {
        0: (-14, 0),
        1: (-13, -37),
        3: (7, -8),
        4: (15, -1),
        5: (-14, 21),
        6: (-4, 0),
        7: (45, 32),
    }
    for idx, (sx, sy, _) in enumerate(plants):
        if idx == TARGET_PLANT_IDX:
            continue
        dx, dy = control_offsets[idx]
        qx, qy = (sx + tx) / 2 + dx, (sy + ty) / 2 + dy

        # Trim along the endpoint tangents to keep both ends clear of the nodes.
        start_scale = (source_r + 1.5) / math.hypot(qx - sx, qy - sy)
        end_scale = (target_r + 2.5) / math.hypot(qx - tx, qy - ty)
        x1, y1 = sx + (qx - sx) * start_scale, sy + (qy - sy) * start_scale
        x2, y2 = tx + (qx - tx) * end_scale, ty + (qy - ty) * end_scale
        parts.append(
            f'<path d="M{x1:.2f} {y1:.2f} Q{qx:.2f} {qy:.2f} {x2:.2f} {y2:.2f}" '
            f'fill="none" stroke="#7AA1C4" stroke-width="1.2" marker-end="url(#attention)"/>'
        )

    for idx, (px, py, _) in enumerate(plants):
        is_target = idx == TARGET_PLANT_IDX
        radius, fill, stroke_width = (target_r, "#D98238", 1.2) if is_target else (source_r, "#3379B7", 1.0)
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{radius:.1f}" '
            f'fill="{fill}" stroke="#FFFFFF" stroke-width="{stroke_width:.1f}"/>'
        )

    return "\n".join(parts)


def draw_spatial_coefficients_v2(cx: float, cy: float) -> str:
    """Draw the spatial coefficients at their corresponding plant positions."""
    axes, plants = draw_plant_axes(cx, cy, "#E2D7CE")
    parts = [axes]
    for num, (px, py, _) in enumerate(plants, start=1):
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


def draw_signal_processing_card(x=1052, y=626, w=140, h=96) -> str:
    return f"""<g>
<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="#FFFFFF"
      stroke="#C3DDD3" stroke-width="1.1" filter="url(#cardShadow)"/>
<g transform="translate({x} {y}) scale({w / 140:g} {h / 96:g})">
  <rect x="46" y="14" width="48" height="69" fill="#E3F4EC"/>
  <path d="M 46 14 V 83 M 94 14 V 83" fill="none" stroke="#7CC0A3"
        stroke-width="0.9" stroke-dasharray="2.5 2.5"/>
  <path d="M 12 12 V 84 H 128" fill="none" stroke="#7C92A4" stroke-width="1.1"/>
  <path d="M 16 78 L 19 72 22 73 25 56 28 51 31 37 34 39 36 31
           39 26 42 35 45 29 48 37 51 24 54 32 57 27 60 36 63 29 66 25
           69 34 72 28 75 36 78 30 81 24 84 33 87 27 90 36 93 26 96 34 99 28
           102 36 104 30 107 38 110 40 113 57 116 61 119 73 122 72 124 78"
        fill="none" stroke="#B6C6D4" stroke-width="1.05"/>
  <path d="M 16 76 C 26 76 26 31 36 31 H 104 C 114 31 114 76 124 76"
        fill="none" stroke="#177057" stroke-width="1.9" stroke-linecap="round"/>
</g>
<text x="{x + w / 2:g}" y="{y + h + 32}" text-anchor="middle" font-size="15.5"
      font-weight="700" fill="{PALETTE["ink_primary"]}">Signal processing</text>
</g>"""


def draw_cross_validation_card(x=1236, y=626, w=140, h=96) -> str:
    train_color = "#2A6DA3"
    val_color = "#8FBCE0"
    test_color = "#D98238"
    parts = [
        '<g>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="#FFFFFF" '
        f'stroke="#C8D6E6" stroke-width="1.1" filter="url(#cardShadow)"/>',
        f'<g transform="translate({x} {y}) scale({w / 140:g} {h / 96:g})">',
    ]
    for row in range(5):
        colors = [train_color] * 5
        colors[row] = test_color
        colors[(row + 1) % 5] = val_color
        for column, color in enumerate(colors):
            parts.append(
                f'<rect x="{13 + column * 23.4:g}" y="{10 + row * 13.2:g}" '
                f'width="20.4" height="9" rx="2.2" fill="{color}"/>'
            )

    for legend_x, color, label in ((16, train_color, "Train"), (57, val_color, "Val"), (94, test_color, "Test")):
        parts.extend([
            f'<rect x="{legend_x}" y="82.75" width="6.5" height="6.5" rx="1.5" fill="{color}"/>',
            f'<text x="{legend_x + 9.5:g}" y="86" dominant-baseline="central" '
            f'font-size="9.5" font-weight="600" fill="{PALETTE["ink_secondary"]}">{label}</text>',
        ])
    parts.extend([
        '</g>',
        f'<text x="{x + w / 2:g}" y="{y + h + 32}" text-anchor="middle" font-size="15.5" font-weight="700" '
        f'fill="{PALETTE["ink_primary"]}">Cross-validation</text>',
        '</g>',
    ])
    return "\n".join(parts)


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
        r"$\left[F_1^{\mathrm{iso}},\, F_2^{\mathrm{iso}},\, \ldots,\, F_N^{\mathrm{iso}}\right]$",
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
        r"$\mathcal{L} = \frac{1}{B}\sum_{m=1}^{B}\left[\frac{\hat{F}_m - F_m}{\max(|F_m|,\,\varepsilon_{\mathrm{tr}})}\right]^2$",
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
        f'preserveAspectRatio="xMidYMid meet" clip-path="url(#clip-single_plant)" href="{img_href("single_plant.png")}"/>',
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
        # 2A. Configuration
        draw_scatter_configuration(446, ROW2_CY),
        f'<text x="446" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Configuration</text>',

        f'<path d="M 554 {ROW2_CY:.0f} H 586" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2B. Inputs
        draw_token_column(606, 311, "x", "input"),
        f'<text x="606" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Inputs</text>',

        f'<path d="M 627 {ROW2_CY:.0f} H 659" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2C. Spatial Transformer
        draw_spatial_transformer_v2(668, 305, 250, 186),
        f'<text x="793" y="518" text-anchor="middle" font-size="14.8" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Aggregate spatial information</text>',

        f'<path d="M 931 {ROW2_CY:.0f} H 963" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2D. Spatial coefficients
        draw_spatial_coefficients_v2(1072, ROW2_CY),
        f'<text x="1072" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Spatial coefficients</text>',

        f'<path d="M 1180 {ROW2_CY:.0f} H 1212" fill="none" stroke="{PALETTE["arrow_main"]}" stroke-width="1.55" '
        f'stroke-linecap="round" marker-end="url(#arrMain)"/>',

        # 2E. Outputs
        draw_token_column(1232, 311, "c", "output"),
        f'<text x="1232" y="518" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="{PALETTE["ink_primary"]}">Outputs</text>',

        # Arrow 2E -> Multiply node with crisp c_i > 0
        f'<path d="M 1254 {ROW2_CY:.0f} H {AXIS_X - 35:.0f}" fill="none" stroke="{PALETTE["arrow_main"]}" '
        f'stroke-width="1.6" stroke-linecap="round" marker-end="url(#arrMain)"/>',
        f'<rect x="1338" y="366" width="76" height="27" rx="13.5" fill="{PALETTE["coeff_soft"]}" '
        f'stroke="{PALETTE["coeff_bd"]}" stroke-width="1.05"/>',
        f'<text x="1376" y="384.5" text-anchor="middle" font-family="{FONT_MATH}" font-size="17" '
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

        # 3D. Signal processing and cross-validation
        f'<path d="M 1010 {ROW3_CY:.0f} H 1044" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.55" stroke-linecap="round" marker-end="url(#arrExp)"/>',
        draw_signal_processing_card(),
        f'<path d="M 1198 {ROW3_CY:.0f} H 1228" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.55" stroke-linecap="round" marker-end="url(#arrExp)"/>',
        draw_cross_validation_card(),
        f'<path d="M 1382 {ROW3_CY:.0f} H 1410" fill="none" stroke="{PALETTE["arrow_exp"]}" '
        f'stroke-width="1.55" stroke-linecap="round" marker-end="url(#arrExp)"/>',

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
