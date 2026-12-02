"""Run reproducible heat-equation experiments and draw the required plots."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
RESULTS = ROOT / "results"
PATTERN = re.compile(r"(\w+)=([^,\n]+)")


def executable(name: str) -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    direct = BUILD / f"{name}{suffix}"
    if direct.exists():
        return direct
    matches = list(BUILD.rglob(f"{name}{suffix}"))
    if not matches:
        raise FileNotFoundError(f"{name} is absent. Build the project first.")
    return matches[0]


def run(command: list[str], repeats: int = 3) -> dict[str, float | int | str]:
    trials = []
    result = None
    for _ in range(repeats):
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
        result = {key: value for key, value in PATTERN.findall(completed.stdout)}
        trials.append(float(result["seconds"]))
    assert result is not None
    result["seconds"] = statistics.median(trials)
    for key in ("n", "workers", "steps"):
        result[key] = int(result[key])
    for key in ("dt", "max_error"):
        result[key] = float(result[key])
    return result


def serial(name: str, n: int, repeats: int) -> dict:
    return run([str(executable(name)), "--n", str(n)], repeats)


def openmp(n: int, threads: int, repeats: int) -> dict:
    return run([str(executable("heat_openmp")), "--n", str(n), "--threads", str(threads)], repeats)


def mpi(n: int, ranks: int, repeats: int) -> dict:
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if not launcher:
        raise FileNotFoundError("mpiexec/mpirun is not available")
    return run([launcher, "-n", str(ranks), str(executable("heat_mpi")), "--n", str(n)], repeats)


def write_csv(name: str, rows: list[dict]) -> None:
    path = RESULTS / name
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(x, series, title, xlabel, ylabel, filename, log_x=False):
    """Write a compact SVG chart without third-party Python packages."""
    import math

    width, height = 900, 560
    left, right, top, bottom = 105, 35, 70, 90
    colors = ["#1565c0", "#c62828", "#2e7d32", "#7b1fa2"]
    tx = [float(v) for v in x]
    # The logarithmic x-axis makes grid-refinement trends easier to read.
    if log_x:
        tx = [math.log2(v) for v in tx]
    all_y = [float(value) for _, values in series for value in values]
    xmin, xmax = min(tx), max(tx)
    ymin, ymax = min(0.0, min(all_y)), max(all_y)
    if xmax == xmin:
        xmax += 1.0
    if ymax == ymin:
        ymax += 1.0
    ymax += 0.08 * (ymax - ymin)

    def px(value): return left + (value - xmin) / (xmax - xmin) * (width - left - right)
    def py(value): return height - bottom - (value - ymin) / (ymax - ymin) * (height - top - bottom)
    def escape(text): return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Arial,sans-serif;fill:#1f2937}.small{font-size:14px}.axis{stroke:#374151;stroke-width:1.4}.grid{stroke:#d1d5db;stroke-width:1}.line{fill:none;stroke-width:2.5}</style>',
           f'<text x="{width / 2}" y="34" text-anchor="middle" font-size="22">{escape(title)}</text>']
    for tick in range(6):
        value = ymin + (ymax - ymin) * tick / 5
        y = py(value)
        svg += [f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}"/>',
                f'<text class="small" x="{left-12}" y="{y+5:.2f}" text-anchor="end">{value:.4g}</text>']
    for original, transformed in zip(x, tx):
        xpos = px(transformed)
        svg += [f'<line class="grid" x1="{xpos:.2f}" y1="{top}" x2="{xpos:.2f}" y2="{height-bottom}"/>',
                f'<text class="small" x="{xpos:.2f}" y="{height-bottom+25}" text-anchor="middle">{escape(original)}</text>']
    svg += [f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>',
            f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>',
            f'<text x="{width/2}" y="{height-25}" text-anchor="middle" font-size="17">{escape(xlabel)}</text>',
            f'<text transform="translate(25 {height/2}) rotate(-90)" text-anchor="middle" font-size="17">{escape(ylabel)}</text>']
    for index, (label, values) in enumerate(series):
        color = colors[index % len(colors)]
        points = " ".join(f"{px(xx):.2f},{py(float(yy)):.2f}" for xx, yy in zip(tx, values))
        legend_y = top + 22 * index
        svg += [f'<polyline class="line" stroke="{color}" points="{points}"/>',
                *[f'<circle cx="{px(xx):.2f}" cy="{py(float(yy)):.2f}" r="4" fill="{color}"/>' for xx, yy in zip(tx, values)],
                f'<line x1="{width-right-185}" y1="{legend_y}" x2="{width-right-160}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>',
                f'<text class="small" x="{width-right-154}" y="{legend_y+5}">{escape(label)}</text>']
    svg.append('</svg>')
    (RESULTS / filename).write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small experiment for a first check")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    repeats = 1 if args.quick else args.repeats
    grids = [32, 64, 128] if args.quick else [32, 64, 128, 256]
    performance_grids = [64, 128, 256]
    parallel_grids = [64, 128, 256] if args.quick else [128, 256, 512]
    workers = [1, 2] if args.quick else [1, 2, 4, 8]
    main_n = 256 if args.quick else 512

    print("1/5: accuracy")
    errors = [serial("heat_serial_o3", n, repeats) for n in grids]
    write_csv("error_vs_grid.csv", errors)
    plot([r["n"] for r in errors], [("max error", [r["max_error"] for r in errors])],
         "Error of the explicit 2D scheme", "Grid intervals N", "max |u_num - u_exact|",
         "error_vs_grid.svg", log_x=True)

    print("2/5: compiler optimization")
    compiler_rows = []
    for n in performance_grids:
        slow, fast = serial("heat_serial_o0", n, repeats), serial("heat_serial_o3", n, repeats)
        compiler_rows.append({"n": n, "seconds_o0": slow["seconds"], "seconds_o3": fast["seconds"],
                              "speedup": slow["seconds"] / fast["seconds"]})
    write_csv("compiler_speedup.csv", compiler_rows)
    plot([r["n"] for r in compiler_rows], [("-O3 relative to -O0", [r["speedup"] for r in compiler_rows])],
         "Compiler optimization speedup", "Grid intervals N", "speedup", "compiler_speedup_vs_grid.svg", log_x=True)

    print("3/5: OpenMP by grid size")
    omp_grid_rows = []
    omp_threads = 2
    for n in parallel_grids:
        baseline, parallel = serial("heat_serial_o3", n, repeats), openmp(n, omp_threads, repeats)
        omp_grid_rows.append({"n": n, "threads": omp_threads, "serial_seconds": baseline["seconds"],
                              "openmp_seconds": parallel["seconds"], "speedup": baseline["seconds"] / parallel["seconds"]})
    write_csv("openmp_speedup_vs_grid.csv", omp_grid_rows)
    plot([r["n"] for r in omp_grid_rows], [(f"{omp_threads} threads", [r["speedup"] for r in omp_grid_rows])],
         "OpenMP speedup by grid size", "Grid intervals N", "speedup", "openmp_speedup_vs_grid.svg", log_x=True)

    print("4/5: OpenMP scalability")
    omp_base = serial("heat_serial_o3", main_n, repeats)
    omp_workers_rows = []
    for count in workers:
        parallel = openmp(main_n, count, repeats)
        omp_workers_rows.append({"n": main_n, "threads": count, "serial_seconds": omp_base["seconds"],
                                 "openmp_seconds": parallel["seconds"], "speedup": omp_base["seconds"] / parallel["seconds"],
                                 "max_error": parallel["max_error"]})
    write_csv("openmp_speedup_vs_workers.csv", omp_workers_rows)
    plot([r["threads"] for r in omp_workers_rows], [("OpenMP", [r["speedup"] for r in omp_workers_rows])],
         "OpenMP scalability", "Number of threads", "speedup", "openmp_speedup_vs_workers.svg")

    print("5/5: MPI scalability")
    mpi_rows = []
    for count in workers:
        parallel = mpi(main_n, count, repeats)
        mpi_rows.append({"n": main_n, "processes": count, "serial_seconds": omp_base["seconds"],
                         "mpi_seconds": parallel["seconds"], "speedup": omp_base["seconds"] / parallel["seconds"],
                         "max_error": parallel["max_error"]})
    write_csv("mpi_speedup_vs_workers.csv", mpi_rows)
    plot([r["processes"] for r in mpi_rows], [("MPI", [r["speedup"] for r in mpi_rows])],
         "MPI scalability", "Number of MPI processes", "speedup", "mpi_speedup_vs_workers.svg")
    print(f"Done. Results: {RESULTS}")


if __name__ == "__main__":
    main()
