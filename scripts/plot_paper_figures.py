"""Generate publication-grade vector figures for the DeepSeek OOD-Harness IEEE paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

from ood_harness.benchmarks import load_benchmark_bundle
from ood_harness.config import load_config
from ood_harness.tools import (
    build_bg_texture_ood,
    build_border_ood,
    build_color_ood,
    build_naive_perturb_ood,
)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _card(
    ax, x, y, w, h, title, subtitle, accent,
    fc="#FFFFFF", ec="#CBD5E1", title_color="#0F172A", sub_color="#475569",
    step_num=None, lw=0.85,
):
    """Draw a Nature/TPAMI-style card with subtle shadow, left accent bar, and optional step badge."""
    # Soft drop shadow
    shadow = FancyBboxPatch(
        (x + 0.006, y - 0.008), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor="#E2E8F0", edgecolor="none", alpha=0.85, zorder=2,
    )
    ax.add_patch(shadow)

    # Main crisp card
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(card)

    # Left vertical color accent bar
    bar_w = 0.014
    bar = FancyBboxPatch(
        (x + 0.004, y + 0.016), bar_w, h - 0.032,
        boxstyle="round,pad=0.0,rounding_size=0.007",
        facecolor=accent, edgecolor="none", zorder=4,
    )
    ax.add_patch(bar)

    text_x = x + 0.032
    if step_num is not None:
        ax.text(
            x + 0.052, y + h * 0.67, str(step_num),
            ha="center", va="center", fontsize=5.6, fontweight="bold",
            color="#FFFFFF", zorder=5,
            bbox=dict(boxstyle="circle,pad=0.17", facecolor=accent, edgecolor="none"),
        )
        title_x = x + 0.085
    else:
        title_x = text_x

    if subtitle:
        ax.text(
            title_x, y + h * 0.67, title, ha="left", va="center",
            fontsize=6.35, fontweight="bold", color=title_color, zorder=5,
        )
        ax.text(
            text_x + 0.002, y + h * 0.28, subtitle, ha="left", va="center",
            fontsize=5.55, color=sub_color, zorder=5, linespacing=1.15,
        )
    else:
        ax.text(
            title_x, y + h / 2, title, ha="left", va="center",
            fontsize=6.65, fontweight="bold", color=title_color, zorder=5,
        )


def _pill(ax, x, y, text, fg, bg="#FFFFFF", ec=None, fs=5.4):
    ax.text(
        x, y, text, ha="center", va="center",
        fontsize=fs, fontweight="bold", color=fg, zorder=7,
        bbox=dict(
            boxstyle="round,pad=0.18,rounding_size=0.25",
            facecolor=bg, edgecolor=ec or fg, linewidth=0.65,
        ),
    )


def _arrow(ax, p1, p2, color="#334155", lw=1.0, ls="-"):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=3.8,head_width=2.3",
        connectionstyle="arc3,rad=0.0",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)


def plot_fig1_architecture_and_samples(cfg: dict) -> None:
    fig_dir = Path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.15, 2.75), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.14, 1.02], wspace=0.26)

    # ---------------- Panel (a): OODBuilder Closed-Loop Architecture (Top-Journal Style) ----------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer subtle dashed container for the closed-loop agent workspace
    outer = FancyBboxPatch(
        (0.01, 0.015), 0.98, 0.805,
        boxstyle="round,pad=0.0,rounding_size=0.028",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85, linestyle="--", zorder=1,
    )
    ax.add_patch(outer)

    # Top Navy Anchor Header Bar (Input + LLM Controller)
    header = FancyBboxPatch(
        (0.01, 0.855), 0.98, 0.130,
        boxstyle="round,pad=0.0,rounding_size=0.024",
        facecolor="#1E3A5F", edgecolor="#0F2942", linewidth=0.9, zorder=3,
    )
    ax.add_patch(header)
    ax.text(
        0.50, 0.935, "OODBuilder Agent  (DeepSeek Function Calling)",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF", zorder=4,
    )
    ax.text(
        0.50, 0.885, "Blind Visual Dataset (X, y)  |  Typed JSON Tools  |  Bounded Loop",
        ha="center", va="center", fontsize=5.55, color="#CBD5E1", zorder=4,
    )

    # Row 1: Stage 1 (Blind Cue Inspection) & Clean Early-Stop
    _card(
        ax, 0.035, 0.595, 0.420, 0.185,
        "Blind Cue Inspection",
        "Color · Border · Texture (a, V)",
        accent="#2563EB", step_num=1,
    )
    _card(
        ax, 0.555, 0.610, 0.415, 0.155,
        "Clean Early-Stop",
        r"No cue ($V < 0.25$) · 0 GPU calls",
        accent="#16A34A", fc="#F0FDF4", ec="#BBF7D0", title_color="#14532D",
    )

    # Row 2: Stage 2 (Typed OOD Builders) & Stage 3 (Closed-Loop Audit Gate)
    _card(
        ax, 0.035, 0.305, 0.420, 0.185,
        "Typed OOD Builders",
        "Ablated · Random · Conflict edits",
        accent="#2563EB", step_num=2,
    )
    _card(
        ax, 0.555, 0.305, 0.415, 0.185,
        "Closed-Loop Audit Gate",
        r"FG PSNR $\geq$ 35 dB · Post-edit $V$",
        accent="#D97706", fc="#FFFBEB", ec="#FDE68A", title_color="#78350F", step_num=3, lw=1.0,
    )

    # Row 3: Stage 4 (Paired Model Verification)
    _card(
        ax, 0.035, 0.045, 0.935, 0.165,
        "Paired Model Verification  (5-Seed Shortcut vs. Clean Control)",
        r"Outputs Diagnostic Selectivity:  $\mathrm{Sel} = \Delta_{\mathrm{short}} - \Delta_{\mathrm{norm}}$",
        accent="#0D9488", fc="#FFFFFF", ec="#99F6E4", title_color="#115E59", step_num=4, lw=0.95,
    )

    # --- Strict 90-degree Orthogonal Arrows & Crisp Pill Labels ---
    # Header -> Stage 1
    _arrow(ax, (0.245, 0.855), (0.245, 0.784), color="#1E3A5F", lw=1.15)

    # Stage 1 -> Clean Early-Stop
    _arrow(ax, (0.458, 0.688), (0.552, 0.688), color="#16A34A", lw=1.05)
    _pill(ax, 0.505, 0.735, "Safe", fg="#15803D", bg="#F0FDF4", ec="#86EFAC", fs=5.2)

    # Stage 1 -> Stage 2 (unobstructed arrow + side pill)
    _arrow(ax, (0.245, 0.593), (0.245, 0.493), color="#2563EB", lw=1.15)
    _pill(ax, 0.365, 0.543, "Cue found", fg="#1D4ED8", bg="#EFF6FF", ec="#93C5FD", fs=5.2)

    # Stage 2 -> Stage 3 (Forward check)
    _arrow(ax, (0.458, 0.430), (0.552, 0.430), color="#334155", lw=1.05)

    # Stage 3 -> Stage 2 (Dashed Repair feedback loop)
    _arrow(ax, (0.552, 0.355), (0.458, 0.355), color="#DC2626", lw=1.1, ls="--")
    _pill(ax, 0.505, 0.290, "Repair", fg="#B91C1C", bg="#FEF2F2", ec="#FCA5A5", fs=5.2)

    # Stage 3 -> Stage 4 (Unobstructed vertical orthogonal Pass arrow + side pill)
    _arrow(ax, (0.762, 0.303), (0.762, 0.213), color="#0D9488", lw=1.15)
    _pill(ax, 0.840, 0.258, "Pass", fg="#0F766E", bg="#F0FDFA", ec="#5EEAD4", fs=5.3)

    # ---------------- Panel (b): Real Visual Tool Outputs (3x5 grid) ----------------
    gs_right = gridspec.GridSpecFromSubplotSpec(3, 5, subplot_spec=gs[1], wspace=0.07, hspace=0.14)

    bench_specs = [
        ("color_fmnist", "Color-\nFMNIST", "color", 0, 7),
        ("frame_cifar100", "Frame-\nCIFAR100", "border_frame", 0, 7),
        ("texture_bg_fmnist", "TextureBG-\nFMNIST", "bg_texture", 1, 19),
    ]
    col_titles = ["ID (95%)", "Ablated", "Random", "Conflict", "Naive\nJitter"]

    for r, (bname, blbl, ctype, sidx, ood_seed) in enumerate(bench_specs):
        arrays, meta = load_benchmark_bundle(bname, cfg)
        id_x = arrays["test_ood_id_images"][:8]
        y = arrays["test_ood_labels"][:8]
        if ctype == "color":
            abl, _, _ = build_color_ood(id_x, y, "ablated", seed=ood_seed)
            rnd, _, _ = build_color_ood(id_x, y, "random", seed=ood_seed)
            cnf, _, _ = build_color_ood(id_x, y, "conflict", seed=ood_seed)
        elif ctype == "border_frame":
            fw = int(meta["frame_width"])
            abl, _, _ = build_border_ood(id_x, y, "ablated", frame_width=fw, seed=ood_seed)
            rnd, _, _ = build_border_ood(id_x, y, "random", frame_width=fw, seed=ood_seed)
            cnf, _, _ = build_border_ood(id_x, y, "conflict", frame_width=fw, seed=ood_seed)
        else:
            abl, _, _ = build_bg_texture_ood(id_x, y, "ablated", fg_masks=None, seed=ood_seed)
            rnd, _, _ = build_bg_texture_ood(id_x, y, "random", fg_masks=None, seed=ood_seed)
            cnf, _, _ = build_bg_texture_ood(id_x, y, "conflict", fg_masks=None, seed=ood_seed + 3)
        nav, _ = build_naive_perturb_ood(id_x, method="color_jitter", seed=ood_seed)

        row_imgs = [id_x[sidx], abl[sidx], rnd[sidx], cnf[sidx], nav[sidx]]
        for c, im in enumerate(row_imgs):
            ax_im = fig.add_subplot(gs_right[r, c])
            ax_im.imshow(im, interpolation="nearest")
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_edgecolor("#B03A2E" if c == 3 else ("#7D3C98" if c == 4 else "#555555"))
                sp.set_linewidth(1.15 if c in (3, 4) else 0.65)
            if r == 0:
                ax_im.set_title(col_titles[c], fontsize=6.9, pad=3, fontweight="bold" if c == 3 else "normal")
            if c == 0:
                ax_im.set_ylabel(blbl, fontsize=6.8, rotation=0, labelpad=25, va="center")

    # Perfectly aligned top-level panel titles
    fig.text(0.245, 0.965, "(a) OODBuilder Closed-Loop Architecture for Dataset Safety", fontsize=8.4, fontweight="bold", ha="center", va="top")
    fig.text(0.765, 0.965, "(b) Registered OOD Tool Outputs vs. Naive Jitter", fontsize=8.4, fontweight="bold", ha="center", va="top")

    fig.subplots_adjust(left=0.015, right=0.985, top=0.83, bottom=0.04)
    out_pdf = fig_dir / "Fig1_Harness_and_Samples.pdf"
    out_png = fig_dir / "Fig1_Harness_and_Samples.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def plot_fig2_method_comparison(cfg: dict, arch: str = "small_cnn") -> None:
    res_dir = Path(cfg["paths"]["results_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    tool_res = json.loads((res_dir / f"local_tool_suite_{arch}.json").read_text(encoding="utf-8"))
    naive_res = json.loads((res_dir / f"naive_perturb_baseline_{arch}.json").read_text(encoding="utf-8"))
    comp_res = json.loads((res_dir / "deepseek_eval" / f"deepseek_comparison_{arch}.json").read_text(encoding="utf-8"))

    benches = ["color_fmnist", "frame_cifar100", "texture_bg_fmnist"]
    blabels = ["Color-\nFMNIST", "Frame-\nCIFAR100", "TextureBG-\nFMNIST"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.15, 2.65), dpi=300,
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.23},
    )

    # ---------------- Panel (a): Diagnostic Selectivity across Methods ----------------
    harness_sel = []
    freecode_sel = []
    jitter_sel = []
    noise_sel = []

    for b in benches:
        h_runs = [r for r in comp_res["ood_harness_full"] if r["benchmark"] == b]
        harness_sel.append(float(np.mean([r["verifications"]["conflict"]["selectivity_pp"]["mean"] for r in h_runs])))
        fc_runs = [r for r in comp_res["deepseek_freecode"] if r["benchmark"] == b and r["execution_success"]]
        freecode_sel.append(float(np.mean([r["verification"]["selectivity_pp"]["mean"] for r in fc_runs])))
        jitter_sel.append(naive_res[b]["color_jitter"]["verification"]["selectivity_pp"]["mean"])
        noise_sel.append(naive_res[b]["gaussian_noise"]["verification"]["selectivity_pp"]["mean"])

    harness_sel.append(float(np.mean(harness_sel)))
    freecode_sel.append(float(np.mean(freecode_sel)))
    jitter_sel.append(float(np.mean(jitter_sel)))
    noise_sel.append(float(np.mean(noise_sel)))

    x = np.arange(4)
    w = 0.195

    b1 = ax1.bar(x - 1.5 * w, harness_sel, width=w, color="#1B7A68", edgecolor="#1A1A1A", lw=0.6, label="OODBuilder (Ours)")
    b2 = ax1.bar(x - 0.5 * w, freecode_sel, width=w, color="#D68910", edgecolor="#1A1A1A", lw=0.6, label="DeepSeek-FreeCode")
    b3 = ax1.bar(x + 0.5 * w, jitter_sel, width=w, color="#7D3C98", alpha=0.80, hatch="///", edgecolor="#1A1A1A", lw=0.6, label="Naive Color-Jitter")
    b4 = ax1.bar(x + 1.5 * w, noise_sel, width=w, color="#7F8C8D", alpha=0.80, hatch="///", edgecolor="#1A1A1A", lw=0.6, label="Naive Gauss.-Noise")

    for bars in (b1, b2):
        for rect in bars:
            val = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:+.1f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold")

    ax1.axhline(0.0, color="#222222", lw=0.75)
    ax1.axvline(2.5, color="#AAAAAA", lw=0.75, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(blabels + ["Average"], fontsize=7.2)
    ax1.set_ylabel("Diagnostic Selectivity (pp)")
    ax1.set_ylim(-34, 102)
    ax1.set_yticks([-20, 0, 20, 40, 60, 80])
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.0, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", columnspacing=0.9, handlelength=1.4)
    ax1.set_title("(a) Diagnostic Selectivity: OODBuilder vs. Baselines", fontsize=8.3, fontweight="bold", pad=5)

    # ---------------- Panel (b): In-Support Swap vs. Out-of-Support Ablation ----------------
    x2 = np.arange(3)
    w2 = 0.205

    abl_norm = [tool_res[b]["regimes"]["ablated"]["verification"]["normal_drop_pp"]["mean"] for b in benches]
    cnf_norm = [tool_res[b]["regimes"]["conflict"]["verification"]["normal_drop_pp"]["mean"] for b in benches]
    abl_sel = [tool_res[b]["regimes"]["ablated"]["verification"]["selectivity_pp"]["mean"] for b in benches]
    cnf_sel = [tool_res[b]["regimes"]["conflict"]["verification"]["selectivity_pp"]["mean"] for b in benches]

    r1 = ax2.bar(x2 - 1.5 * w2, cnf_sel, width=w2, color="#B03A2E", edgecolor="#1A1A1A", lw=0.6, label="Conflict: Selectivity")
    r2 = ax2.bar(x2 - 0.5 * w2, cnf_norm, width=w2, color="#2E86C1", edgecolor="#1A1A1A", lw=0.6, label="Conflict: Normal Drop")
    r3 = ax2.bar(x2 + 0.5 * w2, abl_sel, width=w2, color="#E67E22", alpha=0.85, hatch="..", edgecolor="#1A1A1A", lw=0.6, label="Ablated: Selectivity")
    r4 = ax2.bar(x2 + 1.5 * w2, abl_norm, width=w2, color="#5D6D7E", alpha=0.85, hatch="///", edgecolor="#1A1A1A", lw=0.6, label="Ablated: Normal Drop")

    for rect in r1:
        val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:+.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#78281F")
    for rect in r4:
        val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#2C3E50")

    ax2.axhline(0.0, color="#222222", lw=0.75)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(blabels, fontsize=7.2)
    ax2.set_ylabel("Accuracy Shift / Selectivity (pp)")
    ax2.set_ylim(-10, 98)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.0, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", columnspacing=0.8, handlelength=1.4)
    ax2.set_title("(b) In-Support Conflict vs. Out-of-Support Ablated", fontsize=8.3, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.17)
    out_pdf = fig_dir / "Fig2_Method_Comparison.pdf"
    out_png = fig_dir / "Fig2_Method_Comparison.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main() -> None:
    setup_style()
    cfg = load_config()
    plot_fig1_architecture_and_samples(cfg)
    plot_fig2_method_comparison(cfg, arch="small_cnn")


if __name__ == "__main__":
    main()
