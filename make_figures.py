"""Generate publication-grade NeurIPS figures from verified JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PAPER = ROOT
FIGS = PAPER / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def plot_fig1_mc_reversal() -> None:
    """Plot 5-model ARC recovery: 1-pass vs closed-book likelihood vs cyclic mean."""
    data = json.loads((PAPER / "results/arc.json").read_text())["mc_v2"]
    models = [
        ("mc-v2-olmo1b-inst", "OLMo-1B\nInst"),
        ("mc-v2-olmo1b-rlvr1", "OLMo-1B\nRLVR1"),
        ("mc-v2-smollm2", "SmolLM2\n1.7B"),
        ("mc-v2-qwen15b", "Qwen2.5\n1.5B"),
        ("mc-v2-qwen3b", "Qwen2.5\n3B"),
    ]
    arms = [
        ("original", "Original (1-pass)", "#64748b"),
        ("optimized_nohint", "1-pass Prefill", "#0284c7"),
        ("likelihood_norm", "Closed-Book Lik (norm)", "#d97706"),
        ("ic_likelihood_norm", "In-Context Opt Lik", "#dc2626"),
        ("mean", "4-Pass Cyclic Mean", "#0d9488"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(models))
    w = 0.155
    for idx, (arm_key, label, color) in enumerate(arms):
        vals = [100.0 * data[mk][arm_key]["content_accuracy"] for mk, _ in models]
        lo = [vals[i] - 100.0 * data[mk][arm_key]["ci95"]["content_accuracy"][0] for i, (mk, _) in enumerate(models)]
        hi = [100.0 * data[mk][arm_key]["ci95"]["content_accuracy"][1] - vals[i] for i, (mk, _) in enumerate(models)]
        offset = (idx - 2) * w
        ax1.bar(x + offset, vals, width=w, label=label, color=color, alpha=0.92, yerr=[lo, hi], capsize=1.5, error_kw={"lw": 0.7})

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models])
    ax1.set_ylabel("ARC Content Accuracy (%)")
    ax1.set_ylim(25, 102)
    ax1.set_title("(a) Five-Model Reversal: Context vs. Closed-Book Likelihood")
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, frameon=False)

    tb2 = json.loads((PAPER / "results/arc.json").read_text())["mc_tb2"]
    tb_models = [
        ("mc-tb2-olmo1b-inst", "OLMo-Inst", "o"),
        ("mc-tb2-olmo1b-rlvr1", "OLMo-RLVR1", "s"),
        ("mc-tb2-smollm2", "SmolLM2", "^"),
        ("mc-tb2-qwen15b", "Qwen-1.5B", "D"),
        ("mc-tb2-qwen3b", "Qwen-3B", "P"),
    ]
    tb_arms = [
        ("optimized_nohint", "1-pass base", "#0284c7"),
        ("lm_head_edit_live", "lm_head edit (1-pass)", "#7c3aed"),
        ("multilayer_head", "Multilayer head", "#ea580c"),
        ("mean", "4-pass mean", "#0d9488"),
    ]
    for mk, mlbl, marker in tb_models:
        rep = tb2[mk]["report"]
        xs = [100.0 * rep[a]["consistency"] for a, _, _ in tb_arms]
        ys = [100.0 * rep[a]["content_accuracy"] for a, _, _ in tb_arms]
        ax2.plot(xs, ys, color="#cbd5e1", lw=0.9, zorder=1)
        for (a, albl, col) in tb_arms:
            ax2.scatter(
                100.0 * rep[a]["consistency"],
                100.0 * rep[a]["content_accuracy"],
                color=col,
                marker=marker,
                s=34,
                zorder=3,
                edgecolors="white",
                linewidths=0.4,
            )
    for _, albl, col in tb_arms:
        ax2.scatter([], [], color=col, label=albl, s=28)
    ax2.set_xlabel("All-Rotation Consistency (%)")
    ax2.set_ylabel("ARC Test Accuracy (%)")
    ax2.set_xlim(25, 104)
    ax2.set_ylim(52, 98)
    ax2.set_title("(b) lm_head-Only Edit Gap vs. 4-Pass Mean", fontsize=8.8)
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.34), frameon=True, framealpha=0.92, edgecolor="#e2e8f0", fontsize=6.5)

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_mc_reversal.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_debug_and_weight_edit() -> None:
    """Plot 24h debugging wrapper breakdown + new pure weight-space edit results (if present)."""
    we_files = sorted((ROOT / "results").glob("edit_*.json"))
    fig, axes = plt.subplots(1, 2 if we_files else 1, figsize=(7.2 if we_files else 4.5, 2.7))
    ax1 = axes[0] if we_files else axes

    opt_mc = json.loads((ROOT / "results/subset.json").read_text())["scores"]
    labels = ["Original\n(1-pass)", "Mean\n(4-pass)", "Opt.\nFixed", "Opt.\nNo-Hint", "Lik.\n(norm)", "Lik.\n(sum)"]
    keys = ["original", "mean", "optimized_fixed", "optimized_nohint", "likelihood_norm", "likelihood"]
    cols = ["#64748b", "#0d9488", "#0284c7", "#38bdf8", "#f59e0b", "#d97706"]
    vals = [100.0 * opt_mc[k]["correct"] / opt_mc[k]["n"] for k in keys]
    ax1.bar(np.arange(len(keys)), vals, color=cols, width=0.62, alpha=0.92)
    for i, v in enumerate(vals):
        ax1.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(np.arange(len(keys)))
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Accuracy (% of 192)")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) 48-Group Subset: Option Likelihood vs. Mean", fontsize=8.8)
    ax1.grid(axis="y", ls=":", alpha=0.4)

    if we_files:
        ax2 = axes[1]
        by_model = {}
        for wf in we_files:
            d = json.loads(wf.read_text())
            by_model.setdefault(d["model"], {}).update(d["graded"])
        tb2 = json.loads((PAPER / "results/arc.json").read_text())["mc_tb2"]
        mean_ceil = {
            "OLMo-2-0425-1B-RLVR1": 100.0 * tb2["mc-tb2-olmo1b-rlvr1"]["report"]["mean"]["content_accuracy"],
            "SmolLM2-1.7B-Instruct": 100.0 * tb2["mc-tb2-smollm2"]["report"]["mean"]["content_accuracy"],
        }
        models_order = [m for m in ["OLMo-2-0425-1B-RLVR1", "SmolLM2-1.7B-Instruct", "OLMo-2-0425-1B-Instruct", "Qwen2.5-1.5B-Instruct"] if m in by_model]
        arm_order = [
            (("original",), "Original", "#64748b"),
            (("svd_head_debias",), "SVD Head", "#94a3b8"),
            (("lm_head_adamw",), "lm_head KL", "#7c3aed"),
            (("astra_mech", "candidate"), "Astra Mech (0-data)", "#0284c7"),
            (("astra_compile", "astra_smollm"), "Astra Compile", "#0d9488"),
            (("random_delta:astra_compile", "random_delta:astra_smollm", "random_delta:astra_mech", "random_delta"), "Norm Random Ctrl", "#dc2626"),
        ]
        present_arms = [(ks, lbl, c) for ks, lbl, c in arm_order if any(any(k in by_model[m] for k in ks) for m in models_order)]
        x = np.arange(len(models_order))
        w = 0.80 / max(1, len(present_arms))
        for idx, (ks, albl, col) in enumerate(present_arms):
            ys = []
            for m in models_order:
                match = next((k for k in ks if k in by_model[m]), None)
                ys.append(100.0 * by_model[m][match]["content_accuracy"] if match is not None else np.nan)
            offset = (idx - (len(present_arms) - 1) / 2.0) * w
            for mi, yv in enumerate(ys):
                if not np.isnan(yv):
                    ax2.bar(x[mi] + offset, yv, width=w, label=albl if mi == 0 else None, color=col, alpha=0.92)
                    ax2.text(x[mi] + offset, yv + 0.7, f"{yv:.1f}", ha="center", va="bottom", fontsize=5.6, rotation=35)
        for mi, m in enumerate(models_order):
            if m in mean_ceil:
                ax2.hlines(mean_ceil[m], x[mi] - 0.43, x[mi] + 0.43, colors="#0f172a", linestyles="--", lw=1.1, label="4-Pass Mean Ceiling" if mi == 0 else None)
        ax2.set_xticks(x)
        ax2.set_xticklabels([m.replace("OLMo-2-0425-", "OLMo-").replace("-Instruct", "").replace("SmolLM2-1.7B", "SmolLM2") for m in models_order])
        ax2.set_ylabel("ARC Test Accuracy (%)")
        ax2.set_ylim(48, 86)
        ax2.set_title("(b) Pure In-Place Weight Edits (1-Pass)", fontsize=8.8)
        ax2.grid(axis="y", ls=":", alpha=0.4)
        handles, lbls = ax2.get_legend_handles_labels()
        by_lbl = dict(zip(lbls, handles))
        ax2.legend(by_lbl.values(), by_lbl.keys(), loc="upper left", ncol=2, frameon=False, fontsize=5.8)

    fig.tight_layout()
    fig.savefig(FIGS / "fig2_debug_and_weight_edit.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_mc_reversal()
    plot_fig2_debug_and_weight_edit()
    print("Generated figures:", [p.name for p in sorted(FIGS.glob("*.pdf"))])
