"""Render the three-bus teaching case as English Schemdraw one-line figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import schemdraw
from schemdraw import elements as elm


OUT = Path(__file__).resolve().parent / "figuras"
INK = "#172e43"
MUTED = "#516678"
DIRECT = "#126c86"
FAULT = "#a44622"
OPEN = "#818d99"
BACKGROUND = "#ffffff"
HIGHLIGHT = "#bc6108"
VIDEO_PARTS = frozenset(("g1", "g2", "load", "bus101", "bus102", "bus201", "base",
                         "line101_102", "line102_201", "line101_201", "fault"))

LEFT = 3.35
MIDDLE = 8.0
RIGHT = 12.65
UPPER = 4.25
LOWER = 1.88
GENERATOR = 3.39

STATES = {
    "pre_falta": (
        "Before the fault",
        r"Both transmission paths in service  $\cdot$  $t < t_{\mathrm{f}}$",
    ),
    "durante_falta": (
        "During the fault",
        r"Solid three-phase short at bus 102  $\cdot$  $t_{\mathrm{f}} \leq t < t_{\mathrm{clear}}$",
    ),
    "pos_falta": (
        "After clearing",
        r"Both branches incident to bus 102 are out of service  $\cdot$  $t \geq t_{\mathrm{clear}}$",
    ),
}


def wire(drawing, start, end, color=INK, width=2.9, style="-"):
    drawing.add(elm.Line().at(start).to(end).color(color).linewidth(width).linestyle(style))


def coil(drawing, start, end, color, width=2.6):
    drawing.add(elm.Inductor2(loops=4).at(start).to(end).color(color).linewidth(width))


def junction(drawing, start, color):
    drawing.add(elm.Dot(radius=0.061).at(start).color(color))


def label(ax, x, y, content, *, color=INK, size=13, align="center", weight="normal"):
    ax.text(x, y, content, color=color, fontsize=size, ha=align, va="center", weight=weight)


def draw_state(ax, state):
    title, subtitle = STATES[state]
    cleared = state == "pos_falta"
    branch = OPEN if cleared else FAULT
    drawing = schemdraw.Drawing(canvas=ax, show=False, color=INK, bgcolor=BACKGROUND, lw=2.9)

    # Busbar 101 / 201, direct 101–201 branch, and both generator feeds.
    for bus_x in (LEFT, RIGHT):
        wire(drawing, (bus_x, 1.58), (bus_x, 4.69), width=6.0)
    wire(drawing, (LEFT, UPPER), (6.95, UPPER), DIRECT)
    coil(drawing, (6.95, UPPER), (9.05, UPPER), DIRECT)
    wire(drawing, (9.05, UPPER), (RIGHT, UPPER), DIRECT)
    for source_start, source_end in ((0.56, 1.83), (14.17, 15.44)):
        drawing.add(
            elm.SourceSin().right().at((source_start, GENERATOR)).to((source_end, GENERATOR))
            .color(DIRECT).linewidth(2.7)
        )
    wire(drawing, (1.83, GENERATOR), (LEFT, GENERATOR), DIRECT)
    wire(drawing, (RIGHT, GENERATOR), (14.17, GENERATOR), DIRECT)

    # Load arrow attached to bus 201, on a separate takeoff from G2.
    load_x = 14.87
    wire(drawing, (RIGHT, 2.72), (load_x, 2.72))
    drawing.add(elm.Arrow(arrowwidth=0.23, arrowlength=0.26)
                .at((load_x, 2.72)).to((load_x, 1.30)).color(INK).linewidth(2.6))

    # The switch marks on the two branches represent their PSS/E service status.
    if cleared:
        wire(drawing, (LEFT, LOWER), (3.62, LOWER), INK)
        drawing.add(elm.Switch().at((3.62, LOWER)).to((4.68, LOWER)).color(FAULT).linewidth(2.5))
        wire(drawing, (11.32, LOWER), (11.34, LOWER), OPEN)
        drawing.add(elm.Switch().at((11.34, LOWER)).to((12.40, LOWER)).color(FAULT).linewidth(2.5))
        wire(drawing, (12.40, LOWER), (RIGHT, LOWER), INK)
    else:
        wire(drawing, (LEFT, LOWER), (4.68, LOWER), branch)
        wire(drawing, (11.32, LOWER), (RIGHT, LOWER), branch)
    coil(drawing, (4.68, LOWER), (6.72, LOWER), branch)
    coil(drawing, (9.28, LOWER), (11.32, LOWER), branch)
    wire(drawing, (6.72, LOWER), (9.28, LOWER), branch)
    wire(drawing, (MIDDLE, 1.57), (MIDDLE, 2.24), branch, 5.6)
    junction(drawing, (MIDDLE, LOWER), branch)

    if state == "pre_falta":
        wire(drawing, (MIDDLE, 1.50), (MIDDLE, 1.08), FAULT, 1.65, "--")
    elif state == "durante_falta":
        wire(drawing, (MIDDLE, 1.57), (MIDDLE, 1.22), FAULT)
        drawing.add(elm.Ground().at((MIDDLE, 1.22)).color(FAULT).linewidth(2.7))

    drawing.draw(show=False)
    ax.set_xlim(-0.02, 16.02)
    ax.set_ylim(0.03, 6.55)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    label(ax, 0.45, 6.17, title, align="left", size=23, weight="bold")
    label(ax, 0.48, 5.66, subtitle, align="left", color=MUTED, size=13.5)
    label(ax, 15.55, 6.14, r"$230\,\mathrm{kV}$  $\cdot$  $100\,\mathrm{MVA}$  $\cdot$  $60\,\mathrm{Hz}$",
          align="right", color=MUTED, size=13)

    label(ax, LEFT, 4.94, "Bus 101", size=16, weight="bold")
    label(ax, RIGHT, 4.94, "Bus 201", size=16, weight="bold")
    label(ax, MIDDLE, 5.24, "Direct line 101–201", color=DIRECT, size=15, weight="bold")
    label(ax, MIDDLE, 4.84, r"$X=0.45\,\mathrm{pu}$", color=DIRECT, size=15)

    label(ax, 1.18, 4.42, r"$\mathrm{G}_{1}$", color=DIRECT, size=18, weight="bold")
    label(ax, 1.18, 4.01, "PV", color=MUTED, size=13)
    label(ax, 14.82, 4.42, r"$\mathrm{G}_{2}$", color=DIRECT, size=18, weight="bold")
    label(ax, 14.82, 4.01, "Slack", color=MUTED, size=13)
    label(ax, load_x, 1.00, "Load at bus 201", weight="bold", size=14)
    label(ax, load_x, 0.66, r"$P_{\mathrm{L}}=140\,\mathrm{MW}$", size=13)
    label(ax, load_x, 0.34, r"$Q_{\mathrm{L}}=25\,\mathrm{MVAr}$", size=13)

    label(ax, 5.70, 2.80, "101–102", color=branch, weight="bold", size=13.5)
    label(ax, 5.70, 2.40, r"$X=0.05\,\mathrm{pu}$", color=branch, size=14)
    label(ax, 10.30, 2.80, "102–201", color=branch, weight="bold", size=13.5)
    label(ax, 10.30, 2.40, r"$X=0.40\,\mathrm{pu}$", color=branch, size=14)
    label(ax, MIDDLE, 2.62, "Bus 102", color=branch, weight="bold", size=16)

    if state == "pre_falta":
        label(ax, MIDDLE, 0.74, r"Fault location  $\cdot$  $t_{\mathrm{f}}=1.000\,\mathrm{s}$",
              color=FAULT, size=14.5)
    elif state == "durante_falta":
        label(ax, MIDDLE, 0.35, r"Solid three-phase fault  $\cdot$  $V_{102}=0$",
              color=FAULT, size=14.5)
    else:
        label(ax, MIDDLE, 1.12, "Isolated", color=OPEN, size=14.5, weight="bold")
        label(ax, 4.20, 1.25, "Open", color=FAULT, size=14, weight="bold")
        label(ax, 11.82, 1.25, "Open", color=FAULT, size=14, weight="bold")
        label(ax, MIDDLE, 0.53, "The direct line remains energized.", color=DIRECT, size=14)


def draw_video_state(ax, state, active=()):
    """Lay out the same case for the split-screen video panel."""
    title, subtitle = {
        "pre_falta": ("Before the fault", r"Both paths energized  $\cdot$  $t < t_{\mathrm{f}}$"),
        "durante_falta": ("During the fault", r"Bus 102 shorted  $\cdot$  $t_{\mathrm{f}} \leq t < t_{\mathrm{clear}}$"),
        "pos_falta": ("After clearing", r"Bus 102 isolated  $\cdot$  $t \geq t_{\mathrm{clear}}$"),
    }[state]
    left, middle, right = 2.02, 4.58, 7.14
    upper, lower = 3.25, 1.84
    clear = state == "pos_falta"
    branch = OPEN if clear else FAULT
    drawing = schemdraw.Drawing(canvas=ax, show=False, color=INK, bgcolor=BACKGROUND, lw=2.65)

    def style(part, color, width):
        return (HIGHLIGHT, width * 1.95) if part in active else (color, width)

    def segment(part, start, stop, color=INK, width=2.9, linestyle="-"):
        ink, weight = style(part, color, width)
        wire(drawing, start, stop, ink, weight, linestyle)

    for x, bus, machine in ((left, "bus101", "g1"), (right, "bus201", "g2")):
        segment(bus, (x, 1.64), (x, 3.73), width=5.4)
        color, width = style(machine, DIRECT, 2.75)
        drawing.add(elm.SourceSin().down().scale(0.78).at((x, 4.89)).to((x, 3.73))
                    .color(color).linewidth(width))
    coil(drawing, (left, upper), (right, upper), *style("line101_201", DIRECT, 2.6))
    load_x = 8.40
    segment("load", (right, 2.71), (load_x, 2.71))
    color, width = style("load", INK, 2.55)
    drawing.add(elm.Arrow(arrowwidth=0.19, arrowlength=0.23)
                .at((load_x, 2.71)).to((load_x, 1.76)).color(color).linewidth(width))

    # Build both links in increasing bus order, with the same open contacts after clearing.
    for start, end, part in ((2.25, 3.31, "line101_102"), (5.85, 6.91, "line102_201")):
        if clear:
            color, width = style(part, FAULT, 2.55)
            drawing.add(elm.Switch().at((start, lower)).to((end, lower)).color(color).linewidth(width))
        else:
            segment(part, (start, lower), (end, lower), branch)
    segment("line101_102", (left, lower), (2.25, lower), INK if clear else branch)
    segment("line102_201", (6.91, lower), (right, lower), INK if clear else branch)
    for start, end, part in ((3.31, 4.31, "line101_102"), (4.85, 5.85, "line102_201")):
        color, width = style(part, branch, 2.6)
        drawing.add(elm.Inductor2(loops=4).scale(0.77).at((start, lower)).to((end, lower))
                    .color(color).linewidth(width))
    segment("line101_102", (4.31, lower), (middle, lower), branch)
    segment("line102_201", (middle, lower), (4.85, lower), branch)
    segment("bus102", (middle, 1.56), (middle, 2.08), branch, 5.25)
    junction(drawing, (middle, lower), style("bus102", branch, 5.25)[0])

    if state == "pre_falta":
        segment("fault", (middle, 1.50), (middle, 0.93), FAULT, 1.6, "--")
    elif state == "durante_falta":
        segment("fault", (middle, 1.56), (middle, 1.23), FAULT)
        color, width = style("fault", FAULT, 2.5)
        drawing.add(elm.Ground().scale(0.64).at((middle, 1.23)).color(color).linewidth(width))

    drawing.draw(show=False)
    ax.set_xlim(0, 9.6)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    label(ax, 0.27, 5.67, title, align="left", size=26, weight="bold")
    label(ax, 0.28, 5.21, subtitle, align="left", color=MUTED, size=17.5)
    base_label = r"$230\,\mathrm{kV}$  $\cdot$  $100\,\mathrm{MVA}$  $\cdot$  $60\,\mathrm{Hz}$"
    if "base" in active:
        ax.text(9.37, 5.68, base_label, color=HIGHLIGHT, fontsize=13.3, ha="right", va="center",
                bbox={"boxstyle": "round,pad=0.33", "facecolor": "#fff0cf", "edgecolor": HIGHLIGHT})
    else:
        label(ax, 9.37, 5.68, base_label, align="right", color=MUTED, size=13.3)

    label(ax, 1.52, 4.48, r"$\mathrm{G}_{1}$", align="right", color=style("g1", DIRECT, 1)[0], size=21, weight="bold")
    label(ax, 1.52, 4.14, "PV", align="right", color=MUTED, size=17.5)
    label(ax, 7.64, 4.48, r"$\mathrm{G}_{2}$", align="left", color=style("g2", DIRECT, 1)[0], size=21, weight="bold")
    label(ax, 7.64, 4.14, "Slack", align="left", color=MUTED, size=17.5)
    label(ax, 1.76, upper, "Bus 101", align="right", color=style("bus101", INK, 1)[0], size=19, weight="bold")
    label(ax, 7.42, upper, "Bus 201", align="left", color=style("bus201", INK, 1)[0], size=19, weight="bold")
    label(ax, middle, 4.31, "Direct 101–201", color=style("line101_201", DIRECT, 1)[0], size=20, weight="bold")
    label(ax, middle, 3.95, r"$X=0.45\,\mathrm{pu}$", color=DIRECT, size=19)

    label(ax, 3.37, 2.78, "101–102", color=style("line101_102", branch, 1)[0], size=17.5, weight="bold")
    label(ax, 3.37, 2.46, r"$X=0.05\,\mathrm{pu}$", color=branch, size=18.5)
    label(ax, 5.78, 2.78, "102–201", color=style("line102_201", branch, 1)[0], size=17.5, weight="bold")
    label(ax, 5.78, 2.46, r"$X=0.40\,\mathrm{pu}$", color=branch, size=18.5)
    label(ax, middle, 2.30, "Bus 102", color=style("bus102", branch, 1)[0], size=17.5, weight="bold")
    label(ax, load_x, 1.49, "Load at 201", color=style("load", INK, 1)[0], size=18.5, weight="bold")
    label(ax, load_x, 1.13, r"$P_{\mathrm{L}}=140\,\mathrm{MW}$", size=17.5)
    label(ax, load_x, 0.78, r"$Q_{\mathrm{L}}=25\,\mathrm{MVAr}$", size=17.5)

    if state == "pre_falta":
        label(ax, middle, 0.62, r"Fault at $t_{\mathrm{f}}=1.000\,\mathrm{s}$", color=style("fault", FAULT, 1)[0], size=19)
    elif state == "durante_falta":
        label(ax, middle, 0.50, r"Solid three-phase short  $\cdot$  $V_{102}\approx 0$",
              color=style("fault", FAULT, 1)[0], size=18.5)
    else:
        label(ax, 2.78, 1.30, "Open", color=style("line101_102", FAULT, 1)[0], size=19, weight="bold")
        label(ax, 6.38, 1.30, "Open", color=style("line102_201", FAULT, 1)[0], size=19, weight="bold")
        label(ax, middle, 0.61, "Direct line still in service", color=DIRECT, size=18.5)


def save(figure, name):
    for ext in ("png", "svg"):
        figure.savefig(OUT / f"{name}.{ext}", dpi=180, facecolor=BACKGROUND)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-only", action="store_true", help="Generate only the split-screen figures.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    if args.video_only:
        for key in STATES:
            fig, ax = plt.subplots(figsize=(1920 / 180, 1200 / 180), facecolor=BACKGROUND)
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
            draw_video_state(ax, key)
            save(fig, f"unifilar_video_{key}")
        return

    for key in STATES:
        fig, ax = plt.subplots(figsize=(16, 6.62), facecolor=BACKGROUND)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        draw_state(ax, key)
        save(fig, f"unifilar_{key}")

    # A vertical comparison keeps annotations legible on a report page.
    fig, axes = plt.subplots(2, 1, figsize=(16, 12.8), facecolor=BACKGROUND)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.08)
    draw_state(axes[0], "pre_falta")
    draw_state(axes[1], "pos_falta")
    save(fig, "unifilar_comparacao")


if __name__ == "__main__":
    main()
