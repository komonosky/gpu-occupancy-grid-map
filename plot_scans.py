"""Plot one panel per Scan ID from the CSV exported by world.cpp.

python3 plot_scans.py /path/to/scan_data.csv --output scans_plot.png --show

Requires matplotlib. Robot poses come from the CSV; world geometry is configured
below. Robot Heading is optional and, when present, must be in radians.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle


# Match the current world.cpp geometry, in meters.
WORLD_WIDTH = 10.0
WORLD_HEIGHT = 10.0
WALL_THICKNESS = 1.0
OBSTACLES = [
    (5.0, 5.0, 1.0, 1.0),
    (3.5, 3.5, 0.5, 3.0),
    (6.5, 3.5, 0.5, 1.0),
    (4.5, 6.5, 2.0, 0.5),
]
# OBSTACLES = [(5.0, 5.0, 1.0, 1.0)]


def read_scans(csv_file):
    """Read numeric beam data and group it by scan ID."""
    reader = csv.DictReader(csv_file)
    required = {
        "Scan ID", "Robot X", "Robot Y", "Beam Angle", "Range", "Hit",
        "X endpoint", "Y endpoint",
    }
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(
            f"Missing CSV columns: {', '.join(sorted(missing))}. "
            "Check that every header column is separated by a comma."
        )

    scans = defaultdict(list)
    for line_number, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"CSV line {line_number}: row and header lengths differ.")
        try:
            hit_text = row["Hit"].strip().lower()
            if hit_text not in {"0", "1", "true", "false"}:
                raise ValueError("Hit must be 0, 1, true, or false")
            beam = {
                "robot_x": float(row["Robot X"]),
                "robot_y": float(row["Robot Y"]),
                "heading": float(row["Robot Heading"]) if "Robot Heading" in row else None,
                "x": float(row["X endpoint"]),
                "y": float(row["Y endpoint"]),
                "hit": hit_text in {"1", "true"},
            }
            scan_id = int(row["Scan ID"])
        except ValueError as error:
            raise ValueError(f"CSV line {line_number}: {error}") from error
        scans[scan_id].append(beam)

    if not scans:
        raise ValueError("The CSV contains no beam readings.")

    for scan_id, beams in scans.items():
        pose = tuple(beams[0][key] for key in ("robot_x", "robot_y", "heading"))
        if any(tuple(beam[key] for key in ("robot_x", "robot_y", "heading")) != pose
               for beam in beams):
            raise ValueError(f"Scan {scan_id}: robot pose changes within one scan.")
    return scans


def draw_scan(ax, scan_id, beams):
    """Draw one stationary scan using its recorded robot position."""
    robot_x = beams[0]["robot_x"]
    robot_y = beams[0]["robot_y"]
    heading = beams[0]["heading"]
    walls = [
        (0, 0, WORLD_WIDTH, WALL_THICKNESS),
        (0, WORLD_HEIGHT - WALL_THICKNESS, WORLD_WIDTH, WALL_THICKNESS),
        (0, 0, WALL_THICKNESS, WORLD_HEIGHT),
        (WORLD_WIDTH - WALL_THICKNESS, 0, WALL_THICKNESS, WORLD_HEIGHT),
    ]
    for i, (x, y, width, height) in enumerate(walls + OBSTACLES):
        ax.add_patch(Rectangle(
            (x, y), width, height, facecolor="#d5dbe2", edgecolor="#8793a1",
            linewidth=0.8, zorder=1,
            label="Known occupied cells" if i == 0 else None,
        ))

    segments = [[(robot_x, robot_y), (beam["x"], beam["y"])] for beam in beams]
    ax.add_collection(LineCollection(
        segments, colors="#3d91c5", linewidths=0.45, alpha=0.18, zorder=2,
    ))
    hits = [beam for beam in beams if beam["hit"]]
    misses = [beam for beam in beams if not beam["hit"]]
    if hits:
        ax.scatter([b["x"] for b in hits], [b["y"] for b in hits],
                   s=9, color="#0878b5", zorder=3, label=f"Hits ({len(hits)})")
    if misses:
        ax.scatter([b["x"] for b in misses], [b["y"] for b in misses],
                   s=20, facecolors="none", edgecolors="#c27614", zorder=3,
                   label=f"No-hit endpoints ({len(misses)})")
    ax.scatter([robot_x], [robot_y], s=55, color="#c43b40", zorder=4, label="Robot")
    if heading is not None:
        ax.annotate(
            "", xy=(robot_x + 0.75 * math.cos(heading),
                    robot_y + 0.75 * math.sin(heading)),
            xytext=(robot_x, robot_y),
            arrowprops={"arrowstyle": "->", "color": "#c43b40", "lw": 2},
            zorder=4,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.25, WORLD_WIDTH + 0.25)
    ax.set_ylim(-0.25, WORLD_HEIGHT + 0.25)
    ax.set_xticks(range(math.floor(WORLD_WIDTH) + 1))
    ax.set_yticks(range(math.floor(WORLD_HEIGHT) + 1))
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World y (m)")
    ax.set_title(f"Scan {scan_id}: robot ({robot_x:g}, {robot_y:g}), {len(beams)} beams")
    ax.legend(loc="upper left", fontsize=8)


def plot_scans(scans):
    """Create up to two columns of panels, including for a single scan."""
    columns = min(2, len(scans))
    rows = math.ceil(len(scans) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(6 * columns, 6 * rows),
        squeeze=False, constrained_layout=True,
    )
    flat_axes = list(axes.flat)
    for ax, (scan_id, beams) in zip(flat_axes, sorted(scans.items())):
        draw_scan(ax, scan_id, beams)
    for ax in flat_axes[len(scans):]:
        ax.set_visible(False)
    fig.suptitle("Simulated lidar scans from recorded robot poses", fontsize=16)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scans_plot.png"))
    parser.add_argument("--show", action="store_true", help="Also open a plot window.")
    args = parser.parse_args()
    try:
        with args.csv_path.open(newline="") as csv_file:
            scans = read_scans(csv_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    # Select four scans distributed around the recorded route
    scan_ids = sorted(scans)
    display_count = min(4, len(scan_ids))

    selected_ids = [scan_ids[i * len(scan_ids) // display_count] for i in range(display_count)]
    selected_scans = {
        scan_id: scans[scan_id] for scan_id in selected_ids
    }

    fig = plot_scans(selected_scans)
    fig.suptitle(f"{display_count} representative scans from {len(scans)} poses", fontsize=16)

    # Show the full robot route
    path_x = [scans[i][0]["robot_x"] for i in scan_ids]
    path_y = [scans[i][0]["robot_y"] for i in scan_ids]

    for ax in fig.axes:
        ax.plot(path_x, path_y, "--", color="darkgreen", linewidth=1, label="Robot path")
        ax.legend(loc="upper left", fontsize=8)
    
    fig.savefig(args.output, dpi=150)
    total = sum(len(beams) for beams in scans.values())
    print(
        f"Saved {args.output.resolve()} "
        f"({display_count} of {len(scans)} scans shown)"
    )
    if any(beams[0]["heading"] is None for beams in scans.values()):
        print("Robot Heading was not exported; heading arrows are omitted.")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
