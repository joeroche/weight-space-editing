"""Plot paired estimates and the saved source-question bootstrap intervals."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load(pattern):
    return json.loads(next(RESULTS.glob(pattern)).read_text())["graded"]


def plot():
    olmo = load("edit_olmo*.json")
    smol = load("edit_smollm*.json")
    rows = [
        ("OLMo  /  Rotations", olmo["astra_compile"]),
        ("OLMo  /  Synthetic probes", olmo["astra_mech"]),
        ("SmolLM2  /  Rotations", smol["astra_smollm"]),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.15), layout="constrained")
    ax.set_xlim(-4, 5.2)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xticks(range(-4, 6))
    ax.set_yticks([2, 1, 0], [label for label, _ in rows])
    ax.tick_params(length=0, pad=10, labelsize=11, colors="#243c50")
    ax.set_xlabel("Change in accuracy (percentage points)", labelpad=12)
    ax.grid(axis="x", color="#e3eaed", linewidth=0.8)
    ax.axvline(0, color="#546a7c", linestyle="--", linewidth=1.2)
    ax.spines[:].set_visible(False)
    for y, (_, arm) in zip([2, 1, 0], rows):
        lo, hi = [100 * v for v in arm["ci95"]["paired_delta"]]
        x = 100 * arm["paired_delta"]
        ax.plot([lo, hi], [y, y], color="#148477", linewidth=3, solid_capstyle="round")
        ax.scatter([x], [y], s=110, color="#102e45", edgecolor="white", zorder=3)
        ax.text(x, y + 0.21, f"{x:+.2f}", ha="center", color="#102e45", weight="bold")
    fig.savefig(ROOT / "figures/paired_effects.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
