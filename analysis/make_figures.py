"""All figures for the report and the slides. Reads saved results only; writes PDFs to documents/report/figures and documents/presentation/figures.

Colour roles (validated palette, first three slots are safe together): blue = LoRA D (ours), orange = full fine-tuning,
grey = every other model. Markers differ as well, so the charts also read in black and white.
Run: python analysis/make_figures.py
"""
import json, os, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, AQUA, GRAY, LGRAY, TXT = "#257de0", "#f47230", "#00b894", "#6f6f6f", "#b9b9b9", "#191919"
SLIDES = os.environ.get("SLIDES") == "1"      # slide version: no "(ours)" labels, writes to documents/presentation/figures
OUT = "documents/presentation/figures" if SLIDES else "documents/report/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans"})
TEST = pd.read_csv("results/12_evaluation/test/analysis/metrics_table.csv").set_index("name")
MOD = pd.read_csv("results/14_dashboard_data/models.csv").set_index("model")
PRED = lambda n: pd.read_csv(f"results/12_evaluation/test/dl/out/test/preds_{n}_K2.csv")
FULL_MAE = TEST.loc["full_lr1e-4", "mae"]


def save(fig, name):
    if SLIDES:
        import re
        for t_ in fig.findobj(matplotlib.text.Text):
            txt = t_.get_text()
            if "(ours" in txt:
                t_.set_text(re.sub(r"\(ours, ", "(", re.sub(r" \(ours\)", "", txt)))
    fig.savefig(f"{OUT}/{name}.pdf")
    if os.environ.get("PNG_DIR"):
        os.makedirs(os.environ["PNG_DIR"], exist_ok=True); fig.savefig(f"{os.environ['PNG_DIR']}/{name}.png", dpi=130)
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc="#f4f4f4", ec="#666", tc=TXT, fs=7, bold=False, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, c="#444"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=c,
                                 shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ 1. pipeline
fig, ax = plt.subplots(figsize=(7.1, 2.05)); ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
ws = [0.13, 0.15, 0.25, 0.11, 0.11, 0.07]; gap = 0.03
xs = [0.0]
for w_ in ws[:-1]: xs.append(xs[-1] + w_ + gap)
labels = ["Echo video\n112x112 grey\n~175 frames", "Clip\n16 frames, 1 in 4\n3 channels",
          "VideoMamba-Tiny\npatch embedding\n+ 24 Mamba blocks\n(6.93 M parameters)",
          "Pooled\nfeature\n(192)", "Linear head\n192 to 1\n(193 params)", "EF\n(%)"]
fcs = ["#f4f4f4", "#f4f4f4", "#e7f0fc", "#f4f4f4", "#fdeee6", "#f4f4f4"]
for x, w, t, fc in zip(xs, ws, labels, fcs):
    box(ax, x, 0.30, w, 0.50, t, fc=fc, fs=6.3)
for i in range(5):
    arrow(ax, xs[i] + ws[i], 0.55, xs[i + 1], 0.55)
ax.text(0.5, 0.97, "Same input, same backbone, same head in every model; only the set of trainable parameters differs",
        ha="center", va="top", fontsize=7.5, color=TXT)
cx3 = xs[2] + ws[2] / 2; cx5 = xs[4] + ws[4] / 2
box(ax, xs[2] - 0.06, 0.04, ws[2] + 0.12, 0.17, "Full fine-tuning: all 6.93 M trainable\nLoRA: backbone frozen, adapters trainable", fc="#ffffff", ec="#999", fs=6.3)
box(ax, xs[4] - 0.045, 0.04, ws[4] + 0.09, 0.17, "Head trained in\nevery method", fc="#ffffff", ec="#999", fs=6.3)
arrow(ax, cx3, 0.21, cx3, 0.30, "#999"); arrow(ax, cx5, 0.21, cx5, 0.30, "#999")
save(fig, "fig_pipeline")

# ------------------------------------------------------------------ 2. Mamba block with the six LoRA targets
fig, ax = plt.subplots(figsize=(7.1, 2.9)); ax.set_xlim(-0.01, 1.03); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
LB = dict(fc="#e7f0fc", ec=BLUE, lw=1.3, tc=TXT, fs=6.6)
PL = dict(fc="#f4f4f4", ec="#777", fs=6.6)
box(ax, 0.01, 0.40, 0.08, 0.2, "input\nx (192)", **PL)
box(ax, 0.13, 0.36, 0.13, 0.28, "in_proj\n192 -> 768\n(split into\nx and gate z)", **LB)
box(ax, 0.295, 0.62, 0.11, 0.17, "causal conv\n+ SiLU", **PL)
# forward branch
box(ax, 0.44, 0.74, 0.12, 0.2, "x_proj\n384 -> 44", **LB)
box(ax, 0.60, 0.74, 0.12, 0.2, "dt_proj\n12 -> 384", **LB)
# backward branch
box(ax, 0.44, 0.40, 0.12, 0.2, "x_proj_b\n384 -> 44", **LB)
box(ax, 0.60, 0.40, 0.12, 0.2, "dt_proj_b\n12 -> 384", **LB)
box(ax, 0.76, 0.57, 0.10, 0.22, "selective\nscan\n(forward +\nbackward)", **PL)
box(ax, 0.31, 0.16, 0.09, 0.15, "SiLU(z)\ngate", **PL)
box(ax, 0.88, 0.36, 0.11, 0.28, "out_proj\n384 -> 192", **LB)
arrow(ax, 0.09, 0.50, 0.13, 0.50); arrow(ax, 0.26, 0.55, 0.31, 0.70); arrow(ax, 0.26, 0.45, 0.31, 0.25)
arrow(ax, 0.40, 0.70, 0.44, 0.84); arrow(ax, 0.40, 0.68, 0.44, 0.52)
arrow(ax, 0.56, 0.84, 0.60, 0.84); arrow(ax, 0.56, 0.50, 0.60, 0.50)
arrow(ax, 0.72, 0.84, 0.76, 0.72); arrow(ax, 0.72, 0.50, 0.76, 0.62)
arrow(ax, 0.40, 0.235, 0.81, 0.235, "#999"); arrow(ax, 0.81, 0.235, 0.86, 0.43)
arrow(ax, 0.86, 0.60, 0.88, 0.55)
ax.text(0.81, 0.275, "multiply", ha="center", fontsize=6.0, color=GRAY)
ax.text(0.5, 0.03, "Blue boxes are the six projection layers that receive LoRA adapters in every one of the 24 blocks (144 layers). "
        "dt_proj rank is capped at 12 by its shape.", ha="center", fontsize=6.8, color=TXT)
ax.text(0.5, 0.985, "One Mamba mixer of VideoMamba-Tiny (d = 192, inner width 384, state size 16, dt rank 12)", ha="center",
        va="top", fontsize=7.8, color=TXT)
save(fig, "fig_mamba_block")

# ------------------------------------------------------------------ 3. LoRA principle
fig, ax = plt.subplots(figsize=(3.45, 1.75)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
box(ax, 0.02, 0.40, 0.10, 0.2, "x", **PL)
box(ax, 0.26, 0.64, 0.30, 0.22, "W0 (frozen)\nd x k", fc="#f4f4f4", ec="#777", fs=7)
box(ax, 0.22, 0.12, 0.15, 0.22, "A\nr x k", fc="#e7f0fc", ec=BLUE, lw=1.3, fs=7)
box(ax, 0.43, 0.12, 0.15, 0.22, "B\nd x r", fc="#e7f0fc", ec=BLUE, lw=1.3, fs=7)
box(ax, 0.66, 0.38, 0.10, 0.24, "+", fc="#ffffff", ec="#777", fs=11)
box(ax, 0.86, 0.40, 0.12, 0.2, "y", **PL)
arrow(ax, 0.12, 0.52, 0.26, 0.75); arrow(ax, 0.12, 0.48, 0.22, 0.25)
arrow(ax, 0.37, 0.23, 0.43, 0.23); arrow(ax, 0.56, 0.75, 0.68, 0.60); arrow(ax, 0.58, 0.23, 0.68, 0.40)
arrow(ax, 0.76, 0.50, 0.86, 0.50)
ax.text(0.615, 0.02, "scaled by alpha / r = 2", ha="center", fontsize=6.5, color=TXT)
ax.text(0.5, 0.98, r"$W' = W_0 + (\alpha/r)\,BA$, $B=0$ at start", ha="center", va="top", fontsize=7.5)
save(fig, "fig_lora")

# ------------------------------------------------------------------ 4. adaptation efficiency: test MAE vs trainable parameters
rank_names = [("rank_r1", 1), ("rank_r2", 2), ("varC_all_r4", 4), ("rank_r8", 8), ("rank_r16", 16), ("rank_r32_lr5e-4", 32)]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.axhspan(TEST.loc["full_lr1e-4", "mae_lo"], TEST.loc["full_lr1e-4", "mae_hi"], color=ORANGE, alpha=0.13, lw=0)
ax.axhline(FULL_MAE, color=ORANGE, lw=1.2)
ax.text(1.2e2, FULL_MAE + 0.12, "full fine-tuning 4.46 (6.93 M)", color=TXT, fontsize=6.8, va="bottom")
ax.axhline(4.22, color=GRAY, lw=0.9, ls=(0, (4, 3)))
ax.text(1.2e2, 4.22 - 0.1, "published R(2+1)D 4.22 [3]", color=GRAY, fontsize=6.6, va="top")
xs = [MOD.loc[n, "trainable"] for n, _ in rank_names]; ys = [TEST.loc[n, "mae"] for n, _ in rank_names]
lo = [TEST.loc[n, "mae"] - TEST.loc[n, "mae_lo"] for n, _ in rank_names]; hi = [TEST.loc[n, "mae_hi"] - TEST.loc[n, "mae"] for n, _ in rank_names]
ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=GRAY, ms=4, lw=1, capsize=2, elinewidth=0.7, label="LoRA, uniform rank (r = 1 ... 32)")
for (n, r), x, y in zip(rank_names, xs, ys):
    off = {1: (0, 8), 2: (0, 8), 4: (-13, -10), 8: (0, -12), 16: (2, 8), 32: (7, 7)}[r]
    ax.annotate(f"r{r}", (x, y), textcoords="offset points", xytext=off, ha="center", fontsize=6.3, color=GRAY)
for n, mk, lab in [("place_in_r13", "s", "single layer type"), ("place_out_r22", "s", None), ("place_nodt_r5", "s", None),
                   ("varA_proj_r8", "^", "A: in/out_proj"), ("varB_ssm_r8", "v", "B: SSM projections"), ("place_x_r15", "D", "x_proj + x_proj_b")]:
    ax.plot(MOD.loc[n, "trainable"], TEST.loc[n, "mae"], mk, color="white", mec=GRAY, mew=1.1, ms=4.5, label=lab)
ax.errorbar(MOD.loc["varD_importance", "trainable"], TEST.loc["varD_importance", "mae"],
            yerr=[[TEST.loc["varD_importance", "mae"] - TEST.loc["varD_importance", "mae_lo"]], [TEST.loc["varD_importance", "mae_hi"] - TEST.loc["varD_importance", "mae"]]],
            fmt="*", color=BLUE, ms=11, capsize=2, elinewidth=0.9, label="LoRA D (ours, 305,673)", zorder=5)
ax.errorbar(MOD.loc["full_lr1e-4", "trainable"], FULL_MAE, fmt="o", color=ORANGE, ms=6, zorder=5)
ax.errorbar(193, TEST.loc["head_lr1e-4", "mae"], fmt="X", color=TXT, ms=6, label="head-only (193)")
ax.set_xscale("log"); ax.set_xlim(1e2, 1.2e7); ax.set_ylim(3.9, 8.8)
ax.set_xlabel("Trainable parameters (log scale)"); ax.set_ylabel("Test MAE (EF points)")
ax.legend(loc="upper right", frameon=False, handlelength=1.4, labelspacing=0.3)
save(fig, "fig_mae_vs_params")

# ------------------------------------------------------------------ 5. rank study + placement study (two panels)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw={"width_ratios": [1, 1.25]})
rv = [MOD.loc[n, "best_val_mae"] for n, _ in rank_names]
a.errorbar([r for _, r in rank_names], ys, yerr=[lo, hi], fmt="o-", color=GRAY, capsize=2, ms=4, lw=1, elinewidth=0.7, label="test")
a.plot([r for _, r in rank_names], rv, "s--", color=LGRAY, ms=3.5, lw=1, label="validation")
a.axhline(FULL_MAE, color=ORANGE, lw=1.1, label="full fine-tuning (test)")
a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 16, 32]); a.set_xticklabels(["1", "2", "4", "8", "16", "32"])
a.set_xlabel("LoRA rank r (all six layer types)"); a.set_ylabel("MAE (EF points)"); a.set_ylim(4.0, 5.2)
a.set_title("Rank study"); a.legend(frameon=False, loc="upper right")
pl = [("place_in_r13", "in_proj\nr13"), ("place_out_r22", "out_proj\nr22"), ("varA_proj_r8", "in+out\nr8 (A)"), ("place_nodt_r5", "all but dt\nr5"),
      ("varC_all_r4", "all six\nr4 (C)"), ("varD_importance", "all six\nimportance (D)"), ("varB_ssm_r8", "SSM only\nr8 (B)"), ("place_x_r15", "x_proj+x_proj_b\nr15")]
vals = [TEST.loc[n, "mae"] for n, _ in pl]; el = [[TEST.loc[n, "mae"] - TEST.loc[n, "mae_lo"] for n, _ in pl], [TEST.loc[n, "mae_hi"] - TEST.loc[n, "mae"] for n, _ in pl]]
cols = [BLUE if n == "varD_importance" else GRAY for n, _ in pl]
b.bar(range(len(pl)), vals, color=cols, width=0.62, yerr=el, capsize=2, error_kw=dict(lw=0.7))
for i, v in enumerate(vals): b.text(i, v + 0.33, f"{v:.2f}", ha="center", fontsize=6.6)
b.axhline(FULL_MAE, color=ORANGE, lw=1.1)
b.set_xticks(range(len(pl))); b.set_xticklabels([l.replace("\n", " ") for _, l in pl], fontsize=6.0, rotation=35, ha="right"); b.set_ylim(0, 6.9)
b.set_ylabel("Test MAE (EF points)"); b.set_title("Placement study (about 300 k trainable parameters each)")
b.grid(axis="x", visible=False)
save(fig, "fig_rank_placement")

# ------------------------------------------------------------------ 6. reduced data
fr = [10, 25, 50]
fig, ax = plt.subplots(figsize=(3.45, 2.5))
for tag, col, mk, lab, full_n in [("full", ORANGE, "o", "full fine-tuning", "full_lr1e-4"), ("D", BLUE, "*", "LoRA D (ours)", "varD_importance")]:
    names = [f"{tag}_{p}pct" for p in fr] + [full_n]
    m = [TEST.loc[n, "mae"] for n in names]
    e = [[TEST.loc[n, "mae"] - TEST.loc[n, "mae_lo"] for n in names], [TEST.loc[n, "mae_hi"] - TEST.loc[n, "mae"] for n in names]]
    off = -1.2 if tag == "full" else 1.2
    ax.errorbar(np.array(fr + [100]) + off, m, yerr=e, fmt=mk + "-", color=col, ms=5 if mk == "o" else 9, lw=1.2, capsize=2, elinewidth=0.7, label=lab)
ax.set_xlabel("Share of the training videos used (%)"); ax.set_ylabel("Test MAE (EF points)")
ax.set_xticks([10, 25, 50, 100]); ax.legend(frameon=False)
save(fig, "fig_reduced_data")

# ------------------------------------------------------------------ 7. Bland-Altman and scatter (full fine-tuning vs D)
def ba(ax, name, title, col):
    d = PRED(name); mean = (d.pred_ef + d.true_ef) / 2; diff = d.pred_ef - d.true_ef
    bias, sd = diff.mean(), diff.std(ddof=1)
    ax.scatter(mean, diff, s=5, color=col, alpha=0.35, lw=0)
    for v, ls in [(bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")]:
        ax.axhline(v, color=TXT, lw=0.9, ls=ls)
    bb = dict(fc="white", ec="none", alpha=0.85, pad=0.8)
    ax.text(7, bias + 1.2, f"bias {bias:+.2f}", ha="left", fontsize=6.6, bbox=bb)
    ax.text(7, bias + 1.96 * sd + 1.2, f"upper limit {bias + 1.96 * sd:+.1f}", ha="left", fontsize=6.6, bbox=bb)
    ax.text(7, bias - 1.96 * sd - 4.2, f"lower limit {bias - 1.96 * sd:+.1f}", ha="left", fontsize=6.6, bbox=bb)
    ax.set_xlim(5, 90); ax.set_ylim(-45, 45)
    ax.set_xlabel("Mean of predicted and true EF (%)"); ax.set_title(title)

fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
ba(a, "full_lr1e-4", "Full fine-tuning", ORANGE); ba(b, "varD_importance", "LoRA D (ours)", BLUE)
a.set_ylabel("Predicted minus true EF (points)")
save(fig, "fig_bland_altman")

fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True)
for ax, name, title, col in [(a, "full_lr1e-4", "Full fine-tuning", ORANGE), (b, "varD_importance", "LoRA D (ours)", BLUE)]:
    d = PRED(name)
    ax.scatter(d.true_ef, d.pred_ef, s=5, color=col, alpha=0.35, lw=0)
    ax.plot([5, 90], [5, 90], color=TXT, lw=0.9)
    ax.axvline(40, color=GRAY, lw=0.7, ls=(0, (4, 3))); ax.axhline(40, color=GRAY, lw=0.7, ls=(0, (4, 3)))
    m = TEST.loc[name]
    ax.text(7, 83, f"MAE {m.mae:.2f}  RMSE {m.rmse:.2f}\nR$^2$ {m.r2:.3f}  Pearson r {m.pearson:.3f}", fontsize=6.8, va="top")
    ax.set_xlim(5, 90); ax.set_ylim(5, 90); ax.set_aspect("equal"); ax.set_xlabel("True EF (%)"); ax.set_title(title)
a.set_ylabel("Predicted EF (%)")
save(fig, "fig_scatter")

# ------------------------------------------------------------------ 8. rank map of variant D
rm = json.load(open("results/07_lora_variants_and_lr_search/rank_map_D.json"))["rank_map"]
types = ["in_proj", "x_proj", "dt_proj", "x_proj_b", "dt_proj_b", "out_proj"]
grid = np.zeros((6, 24))
for k, v in rm.items():
    p = k.split("."); grid[types.index(p[3]), int(p[1])] = v
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.32})
im = a.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=7)
for i in range(6):
    for j in range(24): a.text(j, i, int(grid[i, j]), ha="center", va="center", fontsize=5.2, color="white" if grid[i, j] >= 5 else TXT)
a.set_yticks(range(6)); a.set_yticklabels(types); a.set_xticks(range(0, 24, 3)); a.set_xticklabels(range(0, 24, 3))
a.set_xlabel("Block index (0 = first)"); a.set_title("Rank assigned to each of the 144 layers (variant D)"); a.grid(False)
cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.01); cb.set_label("rank", fontsize=7)
mean_t = grid.mean(1)
b.barh(range(6), mean_t, color=BLUE, height=0.6); b.set_yticks(range(6)); b.set_yticklabels([]); b.invert_yaxis()
for i, v in enumerate(mean_t): b.text(v + 0.08, i, f"{v:.1f}", va="center", fontsize=6.8)
b.set_xlim(0, 6.6); b.set_xlabel("Mean rank"); b.set_title("By layer type"); b.grid(axis="y", visible=False)
save(fig, "fig_rank_map")

# ------------------------------------------------------------------ 9. clip count chosen on validation
ev = json.load(open("results/12_evaluation/validation/out/val/all_metrics.json"))
Ks = [1, 2, 4, 8, 16]
fig, ax = plt.subplots(figsize=(3.45, 2.4))
for n, col, mk, lab in [("full_lr1e-4", ORANGE, "o", "full fine-tuning"), ("varD_importance", BLUE, "*", "LoRA D (ours)")]:
    ax.plot(Ks, [ev[f"{n}_K{k}"]["mae"] for k in Ks], mk + "-", color=col, ms=5 if mk == "o" else 9, lw=1.2, label=lab)
ax.axvline(2, color=GRAY, lw=0.8, ls=(0, (4, 3))); ax.text(2.1, ax.get_ylim()[1] - 0.02, "K = 2 chosen", fontsize=6.8, va="top", color=TXT)
ax.set_xscale("log", base=2); ax.set_xticks(Ks); ax.set_xticklabels([str(k) for k in Ks])
ax.set_xlabel("Clips averaged per video (K)"); ax.set_ylabel("Validation MAE (EF points)"); ax.legend(frameon=False, loc="center right")
save(fig, "fig_clips")

# ------------------------------------------------------------------ 10. resources (training time, memory, inference, storage)
rs = [("head_lr1e-4", "head-only", LGRAY), ("full_lr1e-4", "full FT", ORANGE), ("varA_proj_r8", "A", GRAY), ("varB_ssm_r8", "B", GRAY),
      ("varC_all_r4", "C", GRAY), ("varD_importance", "D" if SLIDES else "D (ours)", BLUE)]
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.3))
lab = [l for _, l, _ in rs]; col = [c for _, _, c in rs]; idx = [n for n, _, _ in rs]
def bars(ax, vals, title, ylabel, fmt="{:.2f}", log=False, ylim=None):
    ax.bar(range(len(vals)), vals, color=col, width=0.65)
    for i, v in enumerate(vals): ax.text(i, v * (1.12 if log else 1) + (0 if log else max(vals) * 0.02), ("{:.3f}" if v < 0.01 else fmt).format(v), ha="center", fontsize=5.8, rotation=0)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=6.3); ax.set_title(title, fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=7); ax.grid(axis="x", visible=False)
    if log: ax.set_yscale("log")
    if ylim: ax.set_ylim(*ylim)
bars(axs[0], [MOD.loc[n, "train_epoch_min"] for n in idx], "Training time", "minutes per epoch", "{:.2f}", ylim=(0, 4.3))
bars(axs[1], [MOD.loc[n, "train_peak_gb"] for n in idx], "Training GPU memory", "peak GB", "{:.2f}", ylim=(0, 3.0))
ax = axs[2]; w = 0.38; xs_ = np.arange(len(idx))
um = [MOD.loc[n, "infer_unmerged_ms"] for n in idx]; mg = [MOD.loc[n, "infer_ms"] for n in idx]
ax.bar(xs_ - w / 2, um, w, color="white", edgecolor=GRAY, hatch="////", lw=0.6, label="adapters separate")
ax.bar(xs_ + w / 2, mg, w, color=col, label="merged into weights")
ax.set_xticks(xs_); ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=6.3); ax.set_title("Time per video", fontsize=7.5)
ax.set_ylabel("ms (2 clips, T4)", fontsize=7); ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=5.8, loc="upper left"); ax.set_ylim(0, 70)
bars(axs[3], [MOD.loc[n, "ckpt_mb"] for n in idx], "Saved weights", "MB (log scale)", "{:.2f}", log=True, ylim=(1e-3, 120))
fig.tight_layout(w_pad=0.8)
save(fig, "fig_resources")

# ------------------------------------------------------------------ 11. training curves
fig, ax = plt.subplots(figsize=(3.45, 2.5))
for n, c, ls, lab_ in [("head_lr1e-4", LGRAY, "-", "head-only"), ("full_lr1e-4", ORANGE, "-", "full fine-tuning"), ("varC_all_r4", GRAY, "-", "LoRA C"), ("varD_importance", BLUE, "-", "LoRA D (ours)")]:
    h = json.load(open(f"models/checkpoints/{n}__results.json"))["history"]
    ax.plot(range(1, len(h) + 1), [x["val"]["mae"] for x in h], ls, color=c, lw=1.4 if n in ("full_lr1e-4", "varD_importance") else 1.0, label=lab_)
ax.set_ylim(4, 10); ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE (EF points)"); ax.legend(frameon=False, ncol=2, loc="upper right")
save(fig, "fig_training_curves")

# ------------------------------------------------------------------ 12. ROC for reduced EF (EF <= 40)
def roc(name):
    d = PRED(name); pos = d.true_ef.values <= 40; s = -d.pred_ef.values
    o = np.argsort(-s, kind="stable"); tp = np.cumsum(pos[o]); fp = np.cumsum(~pos[o])
    return np.r_[0, fp / (~pos).sum()], np.r_[0, tp / pos.sum()]
fig, ax = plt.subplots(figsize=(3.2, 3.0))
for n, c, lab_ in [("full_lr1e-4", ORANGE, "full fine-tuning"), ("varD_importance", BLUE, "LoRA D (ours)"), ("varC_all_r4", GRAY, "LoRA C"), ("head_lr1e-4", LGRAY, "head-only")]:
    x, y = roc(n); ax.plot(x, y, color=c, lw=1.6 if n in ("full_lr1e-4", "varD_importance") else 1.0, label=f"{lab_} (AUC {TEST.loc[n, 'le40_auc']:.3f})")
ax.plot([0, 1], [0, 1], color=GRAY, lw=0.7, ls=(0, (4, 3)))
ax.set_xlabel("False positive rate"); ax.set_ylabel("Recall (sensitivity)"); ax.set_aspect("equal"); ax.legend(frameon=False, loc="lower right", fontsize=6.4)
save(fig, "fig_roc")

# ------------------------------------------------------------------ 13. slide 10: MAE against trainable parameters, large and clean
if SLIDES:
    with plt.rc_context({"font.size": 10.5, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10}):
        fig, (ax, zx) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.85, 1], "wspace": 0.12})
        fm = TEST.loc["full_lr1e-4"]
        ax.axhspan(fm.mae_lo, fm.mae_hi, color=ORANGE, alpha=0.13, lw=0)
        ax.axhline(fm.mae, color=ORANGE, lw=1.2)
        rk = [("rank_r1", "r1"), ("rank_r2", "r2"), ("varC_all_r4", "r4"), ("rank_r8", "r8"), ("rank_r16", "r16"), ("rank_r32_lr5e-4", "r32")]
        rx = [MOD.loc[n, "trainable"] for n, _ in rk]; ry = [TEST.loc[n, "mae"] for n, _ in rk]
        ax.plot(rx, ry, "-o", color=GRAY, lw=1.2, ms=7, zorder=3)
        offs = {"r1": (0, 10), "r2": (0, 10), "r4": None, "r8": (0, 10), "r16": (0, 10), "r32": (0, 10)}
        for (n, lab), x_, y_ in zip(rk, rx, ry):
            if offs[lab]: ax.annotate(lab, (x_, y_), textcoords="offset points", xytext=offs[lab], ha="center", fontsize=10, color=GRAY)
        for n, mk, lab in [("varB_ssm_r8", "v", "B: state-space layers only, r8"), ("place_x_r15", "X", "x_proj + x_proj_b only, r15")]:
            x_, y_ = MOD.loc[n, "trainable"], TEST.loc[n, "mae"]
            ax.plot(x_, y_, mk, mfc="white", mec=GRAY, mew=1.6, ms=9, zorder=4)
            ax.annotate(lab, (x_, y_), textcoords="offset points", xytext=(11, 0), ha="left", va="center", fontsize=10, color=TXT)
        ax.plot(MOD.loc["full_lr1e-4", "trainable"], fm.mae, "o", color=ORANGE, ms=11, zorder=5)
        ax.annotate("Full fine-tuning\n4.46 with 6.93 M parameters", (MOD.loc["full_lr1e-4", "trainable"], fm.mae),
                    textcoords="offset points", xytext=(0, -16), ha="center", va="top", fontsize=10, color=TXT, fontweight="bold")
        # marker for the cluster that is shown enlarged on the right
        ax.add_patch(plt.Rectangle((2.7e5, 4.47), 0.7e5, 0.18, fill=False, ec="#8a8a8a", lw=1.0, ls=(0, (3, 2)), zorder=6))
        ax.annotate("same budget, different\nplacements: enlarged at right", (3.1e5, 4.65), textcoords="offset points", xytext=(70, 62),
                    ha="center", va="bottom", fontsize=9.5, color=GRAY, arrowprops=dict(arrowstyle="-", color="#8a8a8a", lw=0.8))
        ax.text(4.3e4, 5.93, "Orange band: 95% interval of full fine-tuning.\nGrey line: same rank in all 144 layers.", ha="left", va="top", fontsize=9.5, color=GRAY)
        ax.set_xscale("log"); ax.set_xlim(4e4, 2.2e7); ax.set_ylim(4.12, 5.95)
        ax.set_xlabel("Trainable parameters (log scale)"); ax.set_ylabel("Test MAE (EF points, lower is better)")

        # zoom on the six variants of about 300 k parameters
        zx.axhspan(fm.mae_lo, fm.mae_hi, color=ORANGE, alpha=0.13, lw=0); zx.axhline(fm.mae, color=ORANGE, lw=1.2)
        pts = [("place_nodt_r5", "p", "all but dt_proj, r5"), ("varD_importance", "*", "D: all six, importance ranks"),
               ("varC_all_r4", "o", "C: all six, r4"), ("place_in_r13", "s", "in_proj only, r13"),
               ("place_out_r22", "D", "out_proj only, r22"), ("varA_proj_r8", "^", "A: in_proj + out_proj, r8")]
        ly = [4.505, 4.537, 4.569, 4.601, 4.633, 4.665]
        for (n, mk, lab), yl in zip(pts, ly):
            x_, y_ = MOD.loc[n, "trainable"] / 1e3, TEST.loc[n, "mae"]
            if n == "varD_importance":
                zx.plot(x_, y_, "*", color=BLUE, ms=17, zorder=6)
            elif n == "varC_all_r4":
                zx.plot(x_, y_, "o", color=GRAY, ms=8, zorder=5)
            else:
                zx.plot(x_, y_, mk, mfc="white", mec=GRAY, mew=1.6, ms=9, zorder=4)
            zx.annotate(lab, (x_, y_), xytext=(311, yl), textcoords="data", ha="left", va="center", fontsize=9.5,
                        color=BLUE if n == "varD_importance" else TXT, fontweight="bold" if n == "varD_importance" else "normal",
                        arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.7, shrinkA=1, shrinkB=6), annotation_clip=False)
        zx.set_xlim(283, 312); zx.set_ylim(4.47, 4.69)
        zx.set_xticks([285, 295, 305]); zx.set_xlabel("Trainable parameters (thousands)")
        zx.set_title("Enlarged: about 300 thousand parameters", fontsize=10.5)
        zx.set_ylabel("Test MAE")
        fig.subplots_adjust(left=0.07, right=0.84, bottom=0.14, top=0.92)
        save(fig, "fig_mae_slide")
print("done")
