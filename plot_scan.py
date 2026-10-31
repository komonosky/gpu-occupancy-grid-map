"""Plot one lidar scan exported by world.cpp.

Example:
    python3 plot_scan.py /path/to/scan_data.csv --output scan_plot.png

Requires matplotlib. The world geometry below matches the current C++ example;
the CSV contains beam data, but does not contain the world or robot pose.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle


# Keep these in sync with world.cpp (all distances in meters).
WORLD_WIDTH = 10.0
WORLD_HEIGHT = 10.0
CELL_SIZE = 1.0
OBSTACLES = [(5.0, 5.0, 1.0, 1.0)]  # (left, bottom, width, height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scan_plot.png"))
    parser.add_argument(
        "--robot", type=float, nargs=3, default=(2.5, 2.5, 0.0),
        metavar=("X", "Y", "HEADING"),
        help="Robot x, y in meters and heading in radians (default: 2.5 2.5 0).",
    )
    parser.add_argument("--show", action="store_true", help="Also open a plot window.")
    args = parser.parse_args()

    # DictReader uses the CSV header to identify each field.
    with args.csv_path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    if not rows:
        parser.error("The CSV contains no beam readings.")

    hits = []
    misses = []
    endpoints = []
    for row in rows:
        endpoint = (float(row["X endpoint"]), float(row["Y endpoint"]))
        hit_text = row["Hit"].strip().lower()
        if hit_text not in {"0", "1", "false", "true"}:
            parser.error(f"Invalid Hit value: {row['Hit']!r}")
        hit = hit_text in {"1", "true"}
        endpoints.append(endpoint)
        (hits if hit else misses).append(endpoint)

    robot_x, robot_y, heading = args.robot
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)

    # Draw the known world as a reference, independently of the scan.
    walls = [
        (0, 0, WORLD_WIDTH, CELL_SIZE),
        (0, WORLD_HEIGHT - CELL_SIZE, WORLD_WIDTH, CELL_SIZE),
        (0, 0, CELL_SIZE, WORLD_HEIGHT),
        (WORLD_WIDTH - CELL_SIZE, 0, CELL_SIZE, WORLD_HEIGHT),
    ]
    for i, (x, y, width, height) in enumerate(walls + OBSTACLES):
        ax.add_patch(Rectangle(
            (x, y), width, height, facecolor="#d5dbe2", edgecolor="#8793a1",
            linewidth=0.8, zorder=1,
            label="Known occupied cells" if i == 0 else None,
        ))

    # One line segment per beam, from the robot to its exported endpoint.
    segments = [[(robot_x, robot_y), endpoint] for endpoint in endpoints]
    ax.add_collection(LineCollection(
        segments, colors="#3d91c5", linewidths=0.5, alpha=0.18, zorder=2,
    ))

    if hits:
        x, y = zip(*hits)
        ax.scatter(x, y, s=12, color="#0878b5", zorder=3,
                   label=f"Obstacle hits ({len(hits)})")
    if misses:
        x, y = zip(*misses)
        ax.scatter(x, y, s=22, facecolors="none", edgecolors="#c27614",
                   zorder=3, label=f"No-hit endpoints ({len(misses)})")

    ax.scatter([robot_x], [robot_y], s=75, color="#c43b40", zorder=4,
               label="Robot")
    ax.annotate(
        "", xy=(robot_x + 0.75 * math.cos(heading),
                robot_y + 0.75 * math.sin(heading)),
        xytext=(robot_x, robot_y),
        arrowprops={"arrowstyle": "->", "color": "#c43b40", "lw": 2},
        zorder=4,
    )

    # Equal aspect prevents the map from being stretched in one direction.
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.25, WORLD_WIDTH + 0.25)
    ax.set_ylim(-0.25, WORLD_HEIGHT + 0.25)
    ax.set_xticks(range(math.floor(WORLD_WIDTH) + 1))
    ax.set_yticks(range(math.floor(WORLD_HEIGHT) + 1))
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World y (m)")
    ax.set_title(f"Simulated lidar scan: {len(rows)} beams")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(args.output, dpi=180)
    print(f"Saved {args.output.resolve()} ({len(hits)} hits, {len(misses)} no-hit beams)")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()