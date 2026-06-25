"""
test_pySimpl_plot.py

Visual test for pySimpl.

It creates a noisy 2D polyline, simplifies it with several algorithms,
and saves a comparison figure as pySimpl_plot_test.png.

Usage:
    python test_pySimpl_plot.py

Optional:
    python test_pySimpl_plot.py --output my_plot.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import pySimpl as ps


def make_curve(n: int = 600, seed: int = 7) -> np.ndarray:
    """Create a synthetic noisy 2D curve for visual comparison."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 120, n)

    # Smooth global shape + small oscillation + noise.
    y = (
        10.0 * np.sin(x / 10.0)
        + 2.5 * np.sin(x / 3.7)
        + 0.35 * rng.normal(size=n)
    )

    return np.column_stack([x, y])


def simplify_all(points: np.ndarray) -> dict[str, np.ndarray]:
    """Run representative simplification algorithms."""
    return {
        "Original": points,
        "Radial": ps.radial_distance(points, tol=2.0),
        "Perpendicular": ps.perpendicular_distance(points, tol=0.8, repeat=3),
        "Reumann-Witkam": ps.reumann_witkam(points, tol=1.5),
        "Opheim": ps.opheim(points, min_tol=1.5, max_tol=10.0),
        "Lang": ps.lang(points, tol=1.5, look_ahead=14),
        "Douglas-Peucker": ps.douglas_peucker(points, tol=1.5),
        "Douglas-Peucker N=35": ps.douglas_peucker_n(points, count=35),
    }


def plot_results(results: dict[str, np.ndarray], output: str | Path) -> Path:
    """Save a comparison plot."""
    output = Path(output)

    fig, ax = plt.subplots(figsize=(12, 7))

    original = results["Original"]
    ax.plot(original[:, 0], original[:, 1], linewidth=1, alpha=0.35, label=f"Original ({len(original)})")

    for name, pts in results.items():
        if name == "Original":
            continue
        ax.plot(pts[:, 0], pts[:, 1], marker="o", markersize=3, linewidth=1.4, label=f"{name} ({len(pts)})")

    ax.set_title("pySimpl visual simplification test")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a visual test plot for pySimpl.")
    parser.add_argument("--output", default="pySimpl_plot_test.png", help="Output PNG path")
    args = parser.parse_args()

    points = make_curve()
    results = simplify_all(points)
    output = plot_results(results, args.output)

    print(f"saved: {output}")
    for name, pts in results.items():
        print(f"{name:22s}: {len(points):4d} -> {len(pts):4d}")


if __name__ == "__main__":
    main()
