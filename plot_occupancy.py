"""Compare an exported occupancy grid with ground truth.

Example:
    python3 plot_occupancy.py occupancy_gpu.csv --scans scan_data.csv --show

Requires numpy and matplotlib. Grid dimensions, resolution, origin, cell states,
and ground truth come from the grid CSV; no geometry is hard-coded here.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def read_grid(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        required = {
            "Grid X", "Grid Y", "Width", "Height", "Resolution",
            "Origin X", "Origin Y", "State", "Ground Truth",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing grid columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("The grid CSV contains no cells.")

    def metadata(row):
        return (int(row["Width"]), int(row["Height"]), float(row["Resolution"]),
                float(row["Origin X"]), float(row["Origin Y"]))

    info = metadata(rows[0])
    width, height, resolution, origin_x, origin_y = info
    if width <= 0 or height <= 0 or resolution <= 0 or not all(
        math.isfinite(value) for value in (resolution, origin_x, origin_y)
    ):
        raise ValueError("Invalid grid dimensions, resolution, or origin.")
    if len(rows) != width * height:
        raise ValueError("Expected exactly one CSV row per grid cell.")

    # NumPy arrays are indexed [row, column], which here means [gy, gx].
    estimated = np.empty((height, width), dtype=np.int16)
    truth = np.empty_like(estimated)
    seen = np.zeros((height, width), dtype=bool)
    for row in rows:
        if metadata(row) != info:
            raise ValueError("Grid metadata changes between CSV rows.")
        gx, gy = int(row["Grid X"]), int(row["Grid Y"])
        if not (0 <= gx < width and 0 <= gy < height):
            raise ValueError(f"Grid cell ({gx}, {gy}) is outside the declared grid.")
        if seen[gy, gx]:
            raise ValueError(f"Duplicate grid cell ({gx}, {gy}).")
        state, known = int(row["State"]), int(row["Ground Truth"])
        if state not in {-1, 0, 100} or known not in {-1, 0, 100}:
            raise ValueError("Cell states must be -1, 0, or 100.")
        estimated[gy, gx], truth[gy, gx] = state, known
        seen[gy, gx] = True

    extent = (origin_x, origin_x + width * resolution,
              origin_y, origin_y + height * resolution)
    return estimated, truth, extent, resolution


def read_path(path):
    poses = {}
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        required = {"Scan ID", "Robot X", "Robot Y"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("The scans CSV needs Scan ID, Robot X, and Robot Y.")
        for row in reader:
            scan_id = int(row["Scan ID"])
            point = (float(row["Robot X"]), float(row["Robot Y"]))
            if scan_id in poses and poses[scan_id] != point:
                raise ValueError(f"Robot position changes within scan {scan_id}.")
            poses[scan_id] = point
    return [poses[scan_id] for scan_id in sorted(poses)]


def make_plot(estimated, truth, extent, resolution, path, label):
    colors = ["#aeb7c2", "#ffffff", "#202732"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    def categories(states):
        # 0: unknown/uncertain; 1: free; 2: occupied.
        return np.where(states == -1, 0, np.where(states == 0, 1, 2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.17, top=0.86, wspace=0.18)
    for ax, states, title in zip(axes, (truth, estimated), ("Ground truth", label)):
        ax.imshow(categories(states), cmap=cmap, norm=norm, origin="lower",
                  extent=extent, interpolation="nearest", aspect="equal")
        if path:
            x, y = zip(*path)
            ax.plot(x, y, "--", color="#248545", linewidth=1.2)
            ax.scatter([x[0]], [y[0]], s=25, color="#248545", zorder=3)
        ax.set_xlabel("World x (m)")
        ax.set_ylabel("World y (m)")
        ax.set_title(title)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    height, width = estimated.shape
    fig.suptitle(f"{width} × {height} occupancy grid — {resolution:g} m per cell",
                 fontsize=15)
    handles = [Patch(facecolor=colors[0], label="Unknown / uncertain"),
               Patch(facecolor=colors[1], edgecolor="#8793a1", label="Free"),
               Patch(facecolor=colors[2], label="Occupied")]
    if path:
        handles.append(Line2D([], [], color="#248545", linestyle="--", label="Robot route"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.025), frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_csv", type=Path)
    parser.add_argument("--scans", type=Path, help="Optional scan CSV containing the route.")
    parser.add_argument("--output", type=Path, default=Path("occupancy_map.png"))
    parser.add_argument("--label", default="Reconstructed occupancy map")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    try:
        estimated, truth, extent, resolution = read_grid(args.grid_csv)
        path = read_path(args.scans) if args.scans else []
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    fig = make_plot(estimated, truth, extent, resolution, path, args.label)
    fig.savefig(args.output, dpi=180)
    unknown = np.count_nonzero(estimated == -1)
    print(f"Saved {args.output.resolve()} ({estimated.shape[1]} × {estimated.shape[0]} cells, "
          f"{unknown} unknown/uncertain)")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
