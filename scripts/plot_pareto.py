"""Regenerate the side-by-side accuracy-vs-compute Pareto frontier figure cleanly."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

PARETO_DATA: dict[str, tuple[tuple[float, float], list[tuple[str, float, float, str, str, tuple[int, int]]]]] = {
    "GSM8K-50 (Grade-School Math, p = 0.0013)": (
        (43, 80),
        [
            ("Raw R1 (Baseline)", 852.3, 48.0, "#6B7280", "o", (-115, -24)),
            ("ASLI Embed (RMSNorm)", 845.3, 50.0, "#9CA3AF", "x", (-150, 10)),
            ("NoWait (SOTA)", 722.8, 64.0, "#D97706", "s", (-115, -10)),
            ("Static Entropy (0.3)", 56.7, 70.0, "#2563EB", "^", (12, 6)),
            ("DCM 0.15\u21920.45 (Ours)", 108.6, 68.0, "#059669", "D", (12, -18)),
            ("DCM 0.10\u21920.35 (Ours)", 129.2, 76.0, "#047857", "*", (14, -4)),
        ],
    ),
    "MATH-50 (Competition Math, p = 0.0034)": (
        (17, 50),
        [
            ("Raw R1 (Baseline)", 951.8, 24.0, "#6B7280", "o", (-125, -4)),
            ("ASLI Embed (RMSNorm)", 959.5, 22.0, "#9CA3AF", "x", (-150, -20)),
            ("NoWait (SOTA)", 941.5, 24.0, "#D97706", "s", (-125, 16)),
            ("Static Entropy (0.3)", 48.0, 28.0, "#2563EB", "^", (12, -4)),
            ("DCM 0.15\u21920.45 (Ours)", 84.9, 38.0, "#059669", "D", (12, -4)),
            ("DCM 0.10\u21920.35 (Ours)", 113.2, 46.0, "#047857", "*", (14, -4)),
        ],
    ),
}

UNFILLED_MARKERS = {"x", "+", "|", "_"}


def plot_pareto(output_path: Path, show: bool = False) -> Path:
    """Render and save the side-by-side Pareto frontier plot with zero Matplotlib warnings."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    for ax, (title, (ylim, points)) in zip(axes, PARETO_DATA.items()):
        for label, x, y, color, marker, offset in points:
            size = 270 if marker == "*" else 110
            if marker in UNFILLED_MARKERS:
                scatter_kwargs = {"linewidths": 1.8}
            else:
                scatter_kwargs = {"edgecolors": "#111827", "linewidths": 0.8}

            ax.scatter(x, y, s=size, c=color, marker=marker, zorder=4, **scatter_kwargs)
            weight = "bold" if "0.10\u21920.35" in label else "normal"
            ax.annotate(
                f"{label}\n({y:.0f}%, {x:.0f} tok)",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.5,
                fontweight=weight,
                color="#111827",
            )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Average <think> Tokens (Lower is Faster)", fontsize=10.5)
        ax.set_ylabel("Accuracy (% Exact Match)", fontsize=10.5)
        ax.set_xlim(0, 1060)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Accuracy vs. Reasoning Compute: Diminishing Criterion (DCM) Beats All Baselines (p < 0.005)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the accuracy-vs-compute Pareto plot.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "assets" / "pareto_frontier.png",
        help="Output PNG path (default: assets/pareto_frontier.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    saved = plot_pareto(args.output, show=args.show)
    print(f"Saved Pareto figure to: {saved}")


if __name__ == "__main__":
    main()
