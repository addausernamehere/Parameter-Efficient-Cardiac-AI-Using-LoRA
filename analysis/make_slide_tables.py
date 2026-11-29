"""Compact LaTeX tables for the slides (documents/presentation/tables/*.tex), generated from the saved results.
Run: python analysis/make_slide_tables.py
"""
import os
import pandas as pd

BS = "\\"
OUT = "documents/presentation/tables"
os.makedirs(OUT, exist_ok=True)
T = pd.read_csv("results/12_evaluation/test/analysis/metrics_table.csv").set_index("name")
M = pd.read_csv("results/14_dashboard_data/models.csv").set_index("model")
FULL_N = int(M.loc["full_lr1e-4", "trainable"])
D = "varD_importance"


def w(name, text):
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write(text)


def comma(n):
    return f"{int(n):,}"


def bold(s, on):
    return BS + "textbf{" + s + "}" if on else s


def pct(n):
    v = 100 * M.loc[n, "trainable"] / FULL_N
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


def table(head, rows, colspec):
    return (BS + "begin{tabular}{" + colspec + "}\n" + BS + "toprule\n" + " & ".join(head) + " " + BS + BS + "\n" + BS + "midrule\n"
            + "".join(" & ".join(r) + " " + BS + BS + "\n" for r in rows) + BS + "bottomrule\n" + BS + "end{tabular}\n")


models = [("head_lr1e-4", "Head-only"), ("full_lr1e-4", "Full fine-tuning"), ("varA_proj_r8", "LoRA A"), ("varB_ssm_r8", "LoRA B"),
          ("varC_all_r4", "LoRA C"), (D, "LoRA D")]

# ---- main result
rows = [[bold(lab, n == D), bold(comma(M.loc[n, "trainable"]), n == D), bold(pct(n), n == D), bold(f"{T.loc[n, 'mae']:.2f}", n == D),
         bold(f"{T.loc[n, 'rmse']:.2f}", n == D), bold(f"{T.loc[n, 'r2']:.3f}", n == D), bold(f"{T.loc[n, 'pearson']:.3f}", n == D)]
        for n, lab in models]
w("slide_main", table(["Model", "Trainable", "Ratio (" + BS + "%)", "MAE", "RMSE", "$R^2$", "Pearson"], rows, "lrrcccc"))

# ---- time, memory, inference, storage
rows = []
for n, lab in models:
    sto = f"{M.loc[n, 'ckpt_mb']:.2f}" if M.loc[n, "ckpt_mb"] >= 0.01 else "0.002"
    rows.append([bold(lab, n == D), bold(f"{M.loc[n, 'train_epoch_min']:.2f}", n == D), bold(f"{M.loc[n, 'train_total_min']:.1f}", n == D),
                 bold(f"{M.loc[n, 'train_peak_gb']:.2f}", n == D), bold(f"{M.loc[n, 'infer_ms']:.1f}", n == D), bold(sto, n == D)])
w("slide_resources", table(["Model", "min/epoch", "Total (min)", "Peak GPU (GB)", "Infer. (ms)", "Storage (MB)"], rows, "lrrrrr"))

# ---- rank study (LoRA on all six layer types, same rank everywhere)
rk = [("rank_r1", "1"), ("rank_r2", "2"), ("varC_all_r4", "4"), ("rank_r8", "8"), ("rank_r16", "16"), ("rank_r32_lr5e-4", "32")]
rows = [[lab, comma(M.loc[n, "trainable"]), pct(n), f"{T.loc[n, 'mae']:.2f}", f"{T.loc[n, 'r2']:.3f}"] for n, lab in rk]
rows.append([BS + "textit{Full fine-tuning}", comma(FULL_N), "100.00", f"{T.loc['full_lr1e-4', 'mae']:.2f}", f"{T.loc['full_lr1e-4', 'r2']:.3f}"])
w("slide_rank", table(["Rank $r$", "Trainable parameters", "Ratio (" + BS + "%)", "Test MAE", "Test $R^2$"], rows, "rrrcc"))

# ---- placement study (about 300 k parameters each)
tt = lambda s: BS + "texttt{" + s.replace("_", BS + "_") + "}"
pl = [("place_in_r13", tt("in_proj") + " only", "13"), ("place_out_r22", tt("out_proj") + " only", "22"),
      ("varA_proj_r8", tt("in_proj") + " + " + tt("out_proj") + " (A)", "8"), ("place_nodt_r5", "all except the " + tt("dt") + " layers", "5"),
      ("varC_all_r4", "all six layers, same rank (C)", "4"), (D, "all six layers, importance-based rank (D)", "1--6"),
      ("varB_ssm_r8", "state-space layers only (B)", "8"), ("place_x_r15", tt("x_proj") + " + " + tt("x_proj_b") + " only", "15")]
rows = [[lab, r, comma(M.loc[n, "trainable"]), f"{T.loc[n, 'mae']:.2f}", f"{T.loc[n, 'r2']:.3f}"] for n, lab, r in pl]
w("slide_place", table(["LoRA placed on", "Rank", "Trainable", "Test MAE", "Test $R^2$"], rows, "lcrcc"))

# ---- reduced data (no time column)
rows = []
for pc in (10, 25, 50):
    f_, d_ = f"full_{pc}pct", f"D_{pc}pct"
    rows.append([f"{pc}" + BS + "%", comma(round(pc / 100 * 7465)), f"{T.loc[f_, 'mae']:.2f}", f"{T.loc[d_, 'mae']:.2f}", f"{T.loc[d_, 'mae'] - T.loc[f_, 'mae']:+.2f}"])
rows.append(["100" + BS + "%", "7,465", f"{T.loc['full_lr1e-4', 'mae']:.2f}", f"{T.loc[D, 'mae']:.2f}", f"{T.loc[D, 'mae'] - T.loc['full_lr1e-4', 'mae']:+.2f}"])
w("slide_reduced", table(["Training data", "Videos", "Full fine-tuning", "LoRA D", "Difference"], rows, "rrccc"))

# ---- detection (kept for completeness; not used in the current slides)
rows = []
f3 = lambda v: "--" if pd.isna(v) else f"{v:.3f}"
for n, lab in [("head_lr1e-4", "Head-only"), ("full_lr1e-4", "Full fine-tuning"), ("varC_all_r4", "LoRA C"), (D, "LoRA D")]:
    r = T.loc[n]
    rows.append([bold(lab, n == D)] + [bold(f3(x), n == D) for x in (r.le40_acc, r.le40_prec, r.le40_rec, r.le40_f1, r.le40_auc)])
w("slide_detect", table(["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"], rows, "lccccc"))
print("written:", sorted(os.listdir(OUT)))
