"""Draw the plant orientation and inter-plant spacing schematic."""

from math import atan2, cos, degrees, radians, sin
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon


WIDTH, HEIGHT = 505.5, 225.0
BLUE = "#256BA5"
NAVY = "#193349"
PURPLE = "#765398"
GRAY = "#8997A0"
STEM_FILL = "#A4A9AB"
STEM_EDGE = "#4A545A"


def offset(point, distance, angle):
    """Offset a point by a math angle on the top-down drawing canvas."""
    angle = radians(angle)
    x, y = point
    return x + distance * cos(angle), y - distance * sin(angle)


def draw_stem(ax, center, radius):
    ax.add_patch(Circle(center, radius, fc=STEM_FILL, ec=STEM_EDGE, lw=0.9))
    ax.add_patch(Circle(center, 0.675, fc=NAVY, ec=NAVY, lw=1.0))


def draw_arrow(ax, start, end, color, linewidth):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=12,
            shrinkA=0, shrinkB=0, color=color, linewidth=linewidth,
        )
    )


def draw_orientation(ax):
    center = (112.0, 115.0)
    reference = 180.0
    theta = 22.0  # Measured between the reference and blade 1 in the source PDF.
    first_blade = reference - theta
    reference_tip = offset(center, 98.0, reference)
    ax.plot(
        (center[0], reference_tip[0]), (center[1], reference_tip[1]),
        color=GRAY, lw=1.1, ls=(0, (3.7, 1.6)), zorder=1,
    )

    blade_length, half_width = 92.541, 4.164
    for angle in (first_blade, first_blade - 120, first_blade + 120):
        tip = offset(center, blade_length, angle)
        corners = [
            offset(center, half_width, angle + 90),
            offset(tip, half_width, angle + 90),
            offset(tip, half_width, angle - 90),
            offset(center, half_width, angle - 90),
        ]
        ax.add_patch(Polygon(corners, fc="#24763B", ec="#14582C", lw=0.55))
    draw_stem(ax, center, 17.583)

    radius = 66.715
    arc = [offset(center, radius, reference - theta * step / 40) for step in range(41)]
    ax.plot(*zip(*arc), color=BLUE, lw=1.5)
    tip = arc[-1]
    # The tangent points toward decreasing angles along the clockwise arc.
    head_base = offset(tip, 4.8, first_blade + 90)
    head = [
        tip,
        offset(head_base, 2.4, first_blade),
        offset(head_base, 2.4, first_blade + 180),
    ]
    ax.add_patch(Polygon(head, fc=BLUE, ec=BLUE, lw=1.4))
    ax.text(14.0, 125.0, r"$0^{\circ}$", color=GRAY, fontsize=12, va="top")
    ax.text(35.0, 100.0, r"$\theta$", color=BLUE, fontsize=19, ha="right", va="center")


def draw_spacing(ax):
    # Positions and font sizes are in PDF points, measured from the source PDF.
    point_i = (250.033, 169.061)
    point_j = (434.038, 73.292)
    corner = (point_j[0], point_i[1])
    square_side = 8.608
    ax.plot(
        (corner[0] - square_side, corner[0] - square_side, corner[0]),
        (corner[1], corner[1] - square_side, corner[1] - square_side),
        color=GRAY, lw=0.7,
    )
    draw_arrow(ax, point_i, corner, PURPLE, 1.4)
    draw_arrow(ax, corner, point_j, PURPLE, 1.4)
    draw_arrow(ax, point_i, point_j, NAVY, 1.4)

    origin = (210.757, 206.185)
    axis_length = 31.744
    draw_arrow(ax, origin, offset(origin, axis_length, 0), NAVY, 1.05)
    draw_arrow(ax, origin, offset(origin, axis_length, 90), NAVY, 1.05)
    draw_stem(ax, point_i, 3.373)
    draw_stem(ax, point_j, 3.373)

    diagonal_angle = degrees(atan2(point_i[1] - point_j[1], point_j[0] - point_i[0]))
    ax.text(
        318.92, 125.91, r"$\Vert\Delta\mathbf{p}_{ij}\Vert_2$", color=NAVY,
        fontsize=16, rotation=diagonal_angle, rotation_mode="anchor",
    )
    ax.text(246.50, 209.30, r"$x$", color=NAVY, fontsize=12)
    ax.text(207.76, 169.96, r"$y$", color=NAVY, fontsize=12)
    ax.text(234.00, 140.00, r"$(X_i,Y_i)$", color=NAVY, fontsize=13)
    ax.text(421.00, 48.50, r"$(X_j,Y_j)$", color=NAVY, fontsize=13)
    ax.text(
        291.00, 189.50, r"$\Delta x_{ij} = (X_j - X_i)/l_{\mathrm{ref}}$",
        color=PURPLE, fontsize=14,
    )
    ax.text(454.50, 114.50, r"$|\Delta y_{ij}|$", color=PURPLE, fontsize=14)
    ax.text(
        439.00, 131.00, r"$= |Y_j - Y_i|/l_{\mathrm{ref}}$",
        color=PURPLE, fontsize=10.7,
    )


def main():
    mpl.rcParams.update({
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    draw_orientation(ax)
    draw_spacing(ax)
    # Allow for the arrow style's point setback at the left end of the shaft.
    flow_y = 27.0
    draw_arrow(ax, (WIDTH * 0.75, flow_y), (WIDTH * 0.25 - 1.79, flow_y), BLUE, 1.6)
    ax.text(WIDTH / 2, 17.0, "Flow", color=BLUE, fontsize=11, ha="center")

    output = Path(__file__).resolve().with_name("fig2_geometry")
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
