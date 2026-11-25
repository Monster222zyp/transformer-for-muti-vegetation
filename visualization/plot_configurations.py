"""Generate publication-ready top-view schematic of all 17 plant configurations.

Reads the 17 hexagonal-lattice configurations from ``Experiment/input.csv`` and
stiffness values from ``Experiment/stiffness_config.yaml``, then renders a
compact IEEE double-column figure with:
  - Small, crisp hexagonal mounting plates for all 17 layouts (with plant counts),
  - Each occupied plant rendered as a rigid cylindrical stem plus three flexible
    blades arranged at equal 120-degree intervals (upper-left, upper-right, and
    straight down at the 0-degree reference orientation),
  - A large, prominent flexural-rigidity legend and a reference geometry inset
    indicating incoming flow direction, 0-degree blade orientation, and grid
    spacing (l_g = 0.075 m).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_CSV = REPO_ROOT / "Experiment" / "input.csv"
DEFAULT_STIFFNESS_YAML = REPO_ROOT / "Experiment" / "stiffness_config.yaml"
DEFAULT_OUTPUT_STEM = REPO_ROOT / "article" / "asserts" / "fig_configurations"

ROW_LENGTHS = (4, 5, 6, 7, 6, 5, 4)
TOTAL_POINTS = sum(ROW_LENGTHS)  # 37
GRID_SPACING_M = 0.075

# Blade directions in Cartesian coordinates (x right, y up):
# upper-left (150 deg), upper-right (30 deg), straight down (270 deg).
BLADE_ANGLES_DEG = (150.0, 30.0, 270.0)

# Original discrete color scheme matching Experiment/hex_lattice.svg:
#   0 (Empty site): White  (#ffffff)
#   1 (Low EI):     Gray   (#808080)
#   2 (Medium EI):  Yellow (#ffff00)
#   3 (High EI):    Black  (#000000)
STIFFNESS_STYLES: dict[int, dict[str, str]] = {
    1: {
        "name": "Low ($EI_1$)",
        "fill": "#808080",
        "edge": "#1A1A1A",
    },
    2: {
        "name": "Medium ($EI_2$)",
        "fill": "#ffff00",
        "edge": "#1A1A1A",
    },
    3: {
        "name": "High ($EI_3$)",
        "fill": "#000000",
        "edge": "#000000",
    },
}


def build_hex_coordinates() -> list[tuple[float, float]]:
    """Return 37 (x, y) plot coordinates centered at (0, 0), unit spacing = 1."""
    coords: list[tuple[float, float]] = []
    dy = math.sqrt(3.0) / 2.0
    for r, row_len in enumerate(ROW_LENGTHS):
        y = (3 - r) * dy
        x_start = -(row_len - 1) / 2.0
        for c in range(row_len):
            coords.append((x_start + c, y))
    return coords


def build_neighbor_pairs(coords: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """Return index pairs of adjacent lattice sites (distance == 1)."""
    pairs: list[tuple[int, int]] = []
    n = len(coords)
    for i in range(n):
        x1, y1 = coords[i]
        for j in range(i + 1, n):
            x2, y2 = coords[j]
            if math.hypot(x1 - x2, y1 - y2) <= 1.001:
                pairs.append((i, j))
    return pairs


def read_configurations(csv_path: Path) -> list[list[int]]:
    """Read the 17 37-site configuration rows from input.csv."""
    rows: list[list[int]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw_row in csv.reader(handle):
            cleaned = [cell.strip() for cell in raw_row if cell.strip() != ""]
            if not cleaned:
                continue
            values = [int(round(float(cell))) for cell in cleaned]
            if len(values) != TOTAL_POINTS:
                raise ValueError(
                    f"Expected {TOTAL_POINTS} columns per row, got {len(values)}."
                )
            rows.append(values)
    if not rows:
        raise ValueError(f"No valid configuration rows found in {csv_path}.")
    return rows


def read_stiffness_values(yaml_path: Path) -> dict[int, float]:
    """Load material code -> flexural rigidity EI (N*m^2) mapping without PyYAML."""
    mapping: dict[int, float] = {}
    in_section = False
    with yaml_path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if line.strip() == "stiffness_by_code:":
                in_section = True
                continue
            if in_section:
                if not raw_line[0].isspace():
                    break
                match = re.match(
                    r"^\s*(\d+)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
                    line,
                )
                if match:
                    mapping[int(match.group(1))] = float(match.group(2))
    if not mapping:
        raise ValueError(f"Could not parse stiffness_by_code from {yaml_path}.")
    return mapping


def format_ei_latex(value: float) -> str:
    """Format EI in clean scientific notation matching Table II (4 sig figs)."""
    exp = int(math.floor(math.log10(value)))
    mantissa = value / (10.0**exp)
    return rf"${mantissa:.3f}\!\times\!10^{{{exp}}}\ \mathrm{{N{{\cdot}}m^2}}$"


def build_unified_plant_outline(
    cx: float,
    cy: float,
    scale: float,
    stem_r_ratio: float = 0.145,
    blade_tip_ratio: float = 0.440,
    blade_width_ratio: float = 0.115,
    arc_steps: int = 16,
) -> list[tuple[float, float]]:
    """Build a single closed outer silhouette of cylinder stem + 3 blades.

    Traces the exact union boundary counterclockwise with zero interior lines:
    for each blade (30 deg, 150 deg, 270 deg), walks out along the right blade
    edge, across the tip, back to the stem circle, then follows the circular
    stem arc to the next blade.
    """
    r_stem = stem_r_ratio * scale
    r_tip = blade_tip_ratio * scale
    half_w = 0.5 * blade_width_ratio * scale
    if half_w >= r_stem:
        raise ValueError("Blade half-width must be strictly less than stem radius.")

    delta = math.asin(half_w / r_stem)
    # Traverse blades in counterclockwise order: 30 deg -> 150 deg -> 270 deg
    ordered_angles = (30.0, 150.0, 270.0)
    verts: list[tuple[float, float]] = []

    for idx, angle_deg in enumerate(ordered_angles):
        alpha = math.radians(angle_deg)
        ux, uy = math.cos(alpha), math.sin(alpha)
        nx, ny = -uy, ux  # left-hand perpendicular unit vector

        # Right-side root on stem circle (angle = alpha - delta)
        a_right = alpha - delta
        verts.append((cx + r_stem * math.cos(a_right), cy + r_stem * math.sin(a_right)))
        # Right-side blade tip
        verts.append((cx + ux * r_tip - nx * half_w, cy + uy * r_tip - ny * half_w))
        # Left-side blade tip
        verts.append((cx + ux * r_tip + nx * half_w, cy + uy * r_tip + ny * half_w))
        # Left-side root on stem circle (angle = alpha + delta)
        a_left = alpha + delta

        # Smooth circular stem arc from this blade's left root to the next blade's right root
        next_alpha = math.radians(ordered_angles[(idx + 1) % 3])
        if next_alpha <= alpha:
            next_alpha += 2.0 * math.pi
        a_next_right = next_alpha - delta
        for step in range(arc_steps):
            t = step / float(arc_steps)
            theta = a_left + t * (a_next_right - a_left)
            verts.append((cx + r_stem * math.cos(theta), cy + r_stem * math.sin(theta)))

    return verts


def draw_plant(
    ax: plt.Axes,
    cx: float,
    cy: float,
    scale: float,
    code: int,
    *,
    stem_r_ratio: float = 0.145,
    blade_tip_ratio: float = 0.440,
    blade_width_ratio: float = 0.115,
    outline_lw: float = 0.28,
    zorder_base: float = 3.0,
) -> None:
    """Draw a top-view plant with a single thin outer border and no inner border."""
    style = STIFFNESS_STYLES[code]
    verts = build_unified_plant_outline(
        cx,
        cy,
        scale,
        stem_r_ratio=stem_r_ratio,
        blade_tip_ratio=blade_tip_ratio,
        blade_width_ratio=blade_width_ratio,
    )
    plant_patch = Polygon(
        verts,
        closed=True,
        facecolor=style["fill"],
        edgecolor=style["edge"],
        linewidth=outline_lw,
        joinstyle="round",
        zorder=zorder_base,
    )
    ax.add_patch(plant_patch)


def draw_hex_plate(
    ax: plt.Axes,
    center_x: float,
    center_y: float,
    spacing: float,
    coords: list[tuple[float, float]],
    pairs: list[tuple[int, int]],
    values: list[int],
    title_num: int,
) -> None:
    """Draw one compact hexagonal configuration tile."""
    # Circumradius = 3.82 * spacing ensures all corner/edge blades sit strictly
    # inside the hexagonal plate with uniform margin on all 6 sides.
    plate_r = 3.82 * spacing
    hex_verts = [
        (
            center_x + plate_r * math.cos(math.radians(60.0 * k)),
            center_y + plate_r * math.sin(math.radians(60.0 * k)),
        )
        for k in range(6)
    ]
    plate = Polygon(
        hex_verts,
        closed=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=0.75,
        joinstyle="round",
        zorder=0.5,
    )
    ax.add_patch(plate)

    pts = [(center_x + x * spacing, center_y + y * spacing) for x, y in coords]

    # Faint triangular lattice mesh
    for a, b in pairs:
        x1, y1 = pts[a]
        x2, y2 = pts[b]
        ax.plot(
            [x1, x2],
            [y1, y2],
            color="#C8CFD6",
            linewidth=0.38,
            solid_capstyle="round",
            zorder=1.0,
        )

    # Draw empty grid sites with crisp black outlines, then occupied plants
    empty_r = 0.082 * spacing
    for (px, py), val in zip(pts, values):
        if val == 0:
            hole = Circle(
                (px, py),
                radius=empty_r,
                facecolor="#FFFFFF",
                edgecolor="#000000",
                linewidth=0.50,
                zorder=2.0,
            )
            ax.add_patch(hole)
        else:
            draw_plant(
                ax,
                px,
                py,
                spacing,
                val,
                stem_r_ratio=0.145,
                blade_tip_ratio=0.440,
                blade_width_ratio=0.115,
                outline_lw=0.28,
                zorder_base=3.0,
            )

    # Clean configuration label centered above the hexagonal plate
    plant_count = sum(1 for v in values if v != 0)
    top_hex_y = center_y + plate_r * math.sqrt(3.0) / 2.0
    label_y = top_hex_y + 0.050
    ax.text(
        center_x,
        label_y,
        f"Layout {title_num} ($N = {plant_count}$)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#1E293B",
        zorder=5.0,
    )


def draw_legend_and_reference_panel(
    ax: plt.Axes,
    x0: float,
    y0: float,
    width: float,
    height: float,
    stiffness_map: dict[int, float],
) -> None:
    """Draw a large, prominent legend + reference-orientation inset panel."""
    panel = FancyBboxPatch(
        (x0, y0),
        width,
        height,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linewidth=0.95,
        zorder=0.5,
    )
    ax.add_patch(panel)

    # Left 62.5% for LARGE stiffness legend; right 37.5% for Grid & Orientation key
    split_x = x0 + width * 0.625
    ax.plot(
        [split_x, split_x],
        [y0 + 0.09, y0 + height - 0.09],
        color="#CBD5E1",
        linewidth=0.85,
        zorder=1.0,
    )

    header_y = y0 + height - 0.115

    # -------------------------------------------------------------------------
    # LEFT: LARGE FLEXURAL RIGIDITY LEGEND
    # -------------------------------------------------------------------------
    left_w = split_x - x0
    left_cx = x0 + left_w / 2.0
    ax.text(
        left_cx,
        header_y,
        "Flexural Rigidity Legend",
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        zorder=5.0,
    )

    # Spacious 2x2 grid with LARGE plant-with-leaves icons (~3.3x larger than tiles)
    icon_scale = 0.45
    col_xs = [x0 + 0.27, x0 + left_w * 0.505 + 0.20]
    row_ys = [y0 + height * 0.545, y0 + height * 0.215]

    legend_items = [
        (1, col_xs[0], row_ys[0]),
        (2, col_xs[1], row_ys[0]),
        (3, col_xs[0], row_ys[1]),
        (0, col_xs[1], row_ys[1]),
    ]

    for code, ix, iy in legend_items:
        text_x = ix + 0.225
        if code in STIFFNESS_STYLES:
            draw_plant(
                ax,
                ix,
                iy,
                icon_scale,
                code,
                stem_r_ratio=0.155,
                blade_tip_ratio=0.455,
                blade_width_ratio=0.120,
                outline_lw=0.48,
                zorder_base=3.0,
            )
            title_txt = STIFFNESS_STYLES[code]["name"]
            sub_txt = format_ei_latex(stiffness_map[code])
            ax.text(
                text_x,
                iy + 0.072,
                title_txt,
                ha="left",
                va="center",
                fontsize=8.7,
                fontweight="bold",
                color="#0F172A",
                zorder=5.0,
            )
            ax.text(
                text_x,
                iy - 0.078,
                sub_txt,
                ha="left",
                va="center",
                fontsize=7.9,
                color="#334155",
                zorder=5.0,
            )
        else:
            r_cross = 0.145
            for deg in (0.0, 60.0, 120.0):
                rad = math.radians(deg)
                dx, dy = r_cross * math.cos(rad), r_cross * math.sin(rad)
                ax.plot(
                    [ix - dx, ix + dx],
                    [iy - dy, iy + dy],
                    color="#B8C0C8",
                    linewidth=0.70,
                    zorder=1.5,
                )
            hole = Circle(
                (ix, iy),
                radius=0.072,
                facecolor="#FFFFFF",
                edgecolor="#000000",
                linewidth=0.85,
                zorder=2.5,
            )
            ax.add_patch(hole)
            ax.text(
                text_x,
                iy + 0.072,
                "Empty site",
                ha="left",
                va="center",
                fontsize=8.7,
                fontweight="bold",
                color="#0F172A",
                zorder=5.0,
            )
            ax.text(
                text_x,
                iy - 0.078,
                "Unoccupied slot",
                ha="left",
                va="center",
                fontsize=7.9,
                color="#475569",
                zorder=5.0,
            )

    # -------------------------------------------------------------------------
    # RIGHT: GRID SPACING (7-NODE HEX UNIT) & BLADE ORIENTATION (0 DEG)
    # -------------------------------------------------------------------------
    right_w = x0 + width - split_x
    right_cx = split_x + right_w / 2.0
    ax.text(
        right_cx,
        header_y,
        r"Grid & Orientation ($\theta = 0^\circ$)",
        ha="center",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        color="#0F172A",
        zorder=5.0,
    )

    # --- Left sub-area: Enlarged single plant showing 120 deg & 0 deg ref ---
    p_x = split_x + right_w * 0.255
    p_y = y0 + height * 0.445
    ref_scale = 0.47

    # Dashed 0-degree reference line extending straight downward
    ref_bot = p_y - 0.315
    ax.plot(
        [p_x, p_x],
        [p_y, ref_bot],
        color="#64748B",
        linewidth=0.85,
        linestyle=(0, (3, 2)),
        zorder=2.0,
    )
    ax.text(
        p_x + 0.04,
        ref_bot + 0.015,
        r"$0^\circ$",
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#475569",
        zorder=5.0,
    )

    # 120-degree arc between upper-right (30 deg) and upper-left (150 deg) blades
    arc = Arc(
        (p_x, p_y),
        width=0.26,
        height=0.26,
        angle=0.0,
        theta1=30.0,
        theta2=150.0,
        color="#475569",
        linewidth=0.75,
        zorder=2.5,
    )
    ax.add_patch(arc)
    ax.text(
        p_x,
        p_y + 0.165,
        r"$120^\circ$",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#334155",
        zorder=5.0,
    )

    draw_plant(
        ax,
        p_x,
        p_y,
        ref_scale,
        1,
        stem_r_ratio=0.155,
        blade_tip_ratio=0.455,
        blade_width_ratio=0.115,
        outline_lw=0.48,
        zorder_base=3.0,
    )

    # --- Right sub-area: 7-node local hexagonal grid showing l_g = 0.075 m ---
    g_cx = split_x + right_w * 0.725
    g_cy = y0 + height * 0.515
    g_step = 0.285  # edge length of the mini hexagonal lattice unit

    # 7-node local hexagonal unit: center + 6 surrounding neighbors
    ring_pts = [
        (
            g_cx + g_step * math.cos(math.radians(60.0 * k)),
            g_cy + g_step * math.sin(math.radians(60.0 * k)),
        )
        for k in range(6)
    ]
    all_grid_pts = [(g_cx, g_cy)] + ring_pts

    # Draw triangular lattice edges (center-to-ring + outer hexagon edges)
    for k in range(6):
        x1, y1 = ring_pts[k]
        x2, y2 = ring_pts[(k + 1) % 6]
        ax.plot(
            [g_cx, x1],
            [g_cy, y1],
            color="#B0B8C0",
            linewidth=0.75,
            zorder=1.5,
        )
        ax.plot(
            [x1, x2],
            [y1, y2],
            color="#B0B8C0",
            linewidth=0.75,
            zorder=1.5,
        )

    # Highlight the bottom horizontal lattice edge (between k=4 at 240 deg and k=5 at 300 deg)
    bx1, by1 = ring_pts[4]
    bx2, by2 = ring_pts[5]
    ax.plot(
        [bx1, bx2],
        [by1, by2],
        color="#000000",
        linewidth=1.10,
        zorder=2.2,
    )

    # Draw all 7 grid nodes cleanly with crisp black outlines
    for idx_pt, (nx, ny) in enumerate(all_grid_pts):
        is_endpoint = idx_pt in (5, 6)  # ring_pts[4] and ring_pts[5]
        node = Circle(
            (nx, ny),
            radius=0.040,
            facecolor="#FFFFFF",
            edgecolor="#000000",
            linewidth=1.05 if is_endpoint else 0.75,
            zorder=3.0,
        )
        ax.add_patch(node)

    # Dimension bracket directly below the bottom horizontal edge of the 7-node hex
    dim_y = by1 - 0.115
    for ex, ey in ((bx1, by1), (bx2, by2)):
        ax.plot(
            [ex, ex],
            [ey - 0.045, dim_y - 0.025],
            color="#475569",
            linewidth=0.65,
            zorder=2.0,
        )
    dim_arrow = FancyArrowPatch(
        (bx1, dim_y),
        (bx2, dim_y),
        arrowstyle="<|-|>,head_length=3.2,head_width=2.1",
        color="#1E293B",
        linewidth=0.90,
        zorder=4.0,
    )
    ax.add_patch(dim_arrow)
    ax.text(
        g_cx,
        dim_y - 0.048,
        r"$l_g = 0.075\ \mathrm{m}$",
        ha="center",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color="#0F172A",
        zorder=5.0,
    )


def create_figure(
    input_csv: Path,
    stiffness_yaml: Path,
    output_stem: Path,
    dpi: int = 600,
) -> list[Path]:
    """Build and export the 17-configuration figure in PDF, SVG, and PNG."""
    configs = read_configurations(input_csv)
    stiffness_map = read_stiffness_values(stiffness_yaml)
    coords = build_hex_coordinates()
    pairs = build_neighbor_pairs(coords)

    if len(configs) != 17:
        raise ValueError(f"Expected 17 configurations, got {len(configs)}.")

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    }

    fig_w, fig_h = 7.10, 5.18  # IEEE double-column width (~180 mm)
    cols, rows = 5, 4

    margin_x = 0.08
    margin_top = 0.08
    margin_bot = 0.08
    gap_x = 0.12
    gap_y = 0.14

    usable_w = fig_w - 2.0 * margin_x
    usable_h = fig_h - margin_top - margin_bot
    col_w = (usable_w - (cols - 1) * gap_x) / cols
    row_h = (usable_h - (rows - 1) * gap_y) / rows

    # Compact hexagon grid spacing inside each cell (keeps every blade inside plate)
    hex_spacing = 0.140

    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, fig_w)
        ax.set_ylim(0.0, fig_h)
        ax.set_aspect("equal")
        ax.axis("off")

        for idx, values in enumerate(configs):
            r = idx // cols
            c = idx % cols

            cell_x0 = margin_x + c * (col_w + gap_x)
            cell_y0 = fig_h - margin_top - (r + 1) * row_h - r * gap_y

            cx = cell_x0 + col_w / 2.0
            cy = cell_y0 + row_h * 0.43

            draw_hex_plate(
                ax=ax,
                center_x=cx,
                center_y=cy,
                spacing=hex_spacing,
                coords=coords,
                pairs=pairs,
                values=values,
                title_num=idx + 1,
            )

        # Bottom-right 3-column-wide LARGE Legend + Reference Geometry panel
        legend_x0 = margin_x + 2 * (col_w + gap_x) + 0.02
        legend_w = 3 * col_w + 2 * gap_x - 0.04
        legend_y0 = margin_bot + 0.01
        legend_h = row_h + 0.04

        draw_legend_and_reference_panel(
            ax=ax,
            x0=legend_x0,
            y0=legend_y0,
            width=legend_w,
            height=legend_h,
            stiffness_map=stiffness_map,
        )

        output_stem.parent.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for ext in (".pdf", ".svg", ".png"):
            out_path = output_stem.with_suffix(ext)
            save_kwargs = {"facecolor": "#FFFFFF", "edgecolor": "none"}
            if ext == ".png":
                save_kwargs["dpi"] = dpi
            fig.savefig(out_path, **save_kwargs)
            written.append(out_path)
        plt.close(fig)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate publication figure of the 17 plant configurations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--stiffness", type=Path, default=DEFAULT_STIFFNESS_YAML)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    outputs = create_figure(
        input_csv=args.input,
        stiffness_yaml=args.stiffness,
        output_stem=args.output_stem,
        dpi=args.dpi,
    )
    for path in outputs:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
