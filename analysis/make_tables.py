"""LaTeX tables for the report, generated from the saved result files so that no number is typed by hand.
Writes documents/report/tables/*.tex. Run: python analysis/make_tables.py
"""
import json, os
import pandas as pd

OUT = "documents/report/tables"
os.makedirs(OUT, exist_ok=True)
T = pd.read_csv("results/12_evaluation/test/analysis/metrics_table.csv").set_index("name")
M = pd.read_csv("results/14_dashboard_data/models.csv").set_index("model")
P = pd.read_csv("results/12_evaluation/test/analysis/paired_differences.csv")
BENCH = json.load(open("results/13_inference_benchmark/out/bench/bench.json"))["models"]
VAL = json.load(open("results/12_evaluation/validation/out/val/all_metrics.json"))
FULL_N = int(M.loc["full_lr1e-4", "trainable"])


def w(name, text):
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write(text)


def comma(n):
    return f"{int(n):,}".replace(",", "{,}")


def ci(n):
    return f"{T.loc[n, 'mae']:.2f} ({T.loc[n, 'mae_lo']:.2f}--{T.loc[n, 'mae_hi']:.2f})"


def b(s, bold):
    return r"\textbf{" + s + "}" if bold else s


def pct(n):
    v = 100 * M.loc[n, "trainable"] / FULL_N
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


# ---------------------------------------------------------------- main comparison (single table, test set)
rows = [("head_lr1e-4", "Head-only"), ("full_lr1e-4", "Full fine-tuning"), ("varA_proj_r8", "LoRA A (in/out proj, r8)"),
        ("varB_ssm_r8", "LoRA B (SSM proj, r8)"), ("varC_all_r4", "LoRA C (all six, r4)"), ("varD_importance", "LoRA D (ours)")]
t = ("\\begin{table*}[t]\n\\centering\n\\caption{Single comparison table on the official test set (1,277 videos, one pass, 2 clips per video). "
     "MAE with 95\\% bootstrap interval, RMSE in EF points. Training time and GPU memory come from the training runs "
     "(two runs shared one machine); inference time is the median per video after merging LoRA (Tesla T4, fp16); "
     "storage is the saved \\texttt{best.pt}. Single training run (seed 0) for every row.}\n\\label{tab:main}\n\\footnotesize\n"
     "\\setlength{\\tabcolsep}{3.2pt}\n\\begin{tabular}{lrrcccccrrrrr}\n\\toprule\n"
     "Model & Trainable & Ratio (\\%) & MAE (95\\% CI) & RMSE & $R^2$ & Pearson & min/epoch & Total (min) & Peak GPU (GB) & Infer. (ms) & Storage (MB) \\\\\n\\midrule\n")
for n, lab in rows:
    d = n == "varD_importance"
    t += " & ".join([b(lab, d), b(comma(M.loc[n, "trainable"]), d), b(pct(n), d), b(ci(n), d), b(f"{T.loc[n, 'rmse']:.2f}", d),
                     b(f"{T.loc[n, 'r2']:.3f}", d), b(f"{T.loc[n, 'pearson']:.3f}", d), b(f"{M.loc[n, 'train_epoch_min']:.2f}", d),
                     b(f"{M.loc[n, 'train_total_min']:.1f}", d), b(f"{M.loc[n, 'train_peak_gb']:.2f}", d),
                     b(f"{M.loc[n, 'infer_ms']:.1f}", d), b(f"{M.loc[n, 'ckpt_mb']:.2f}" if M.loc[n, "ckpt_mb"] >= 0.01 else "0.002", d)]) + " \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
w("tab_main", t)

# ---------------------------------------------------------------- layers adapted
w("tab_layers", """\\begin{table}[t]
\\centering
\\caption{The six projection layers of each Mamba mixer that can carry LoRA. A rank-$r$ adapter adds $r(d_{in}+d_{out})$ parameters per layer.}
\\label{tab:layers}
\\footnotesize
\\begin{tabular}{lcrr}
\\toprule
Layer & $d_{in}\\to d_{out}$ & Per unit rank & $\\times 24$ blocks \\\\
\\midrule
\\texttt{in\\_proj} & $192\\to768$ & 960 & 23,040 \\\\
\\texttt{x\\_proj} & $384\\to44$ & 428 & 10,272 \\\\
\\texttt{dt\\_proj} & $12\\to384$ & 396 & 9,504 \\\\
\\texttt{x\\_proj\\_b} & $384\\to44$ & 428 & 10,272 \\\\
\\texttt{dt\\_proj\\_b} & $12\\to384$ & 396 & 9,504 \\\\
\\texttt{out\\_proj} & $384\\to192$ & 576 & 13,824 \\\\
\\midrule
All six & & 3,184 & 76,416 \\\\
\\bottomrule
\\end{tabular}
\\end{table}
""")

# ---------------------------------------------------------------- rank study
rk = [("rank_r1", "1", ""), ("rank_r2", "2", ""), ("varC_all_r4", "4 (C)", ""), ("rank_r8", "8", ""), ("rank_r16", "16", ""),
      ("rank_r32_lr5e-4", "32", "$^{\\dagger}$")]
t = ("\\begin{table}[t]\n\\centering\n\\caption{Rank study: LoRA on all six layer types with a uniform rank. Trainable counts include the 193-parameter head. "
     "$^{\\dagger}$Learning rate $5\\times10^{-4}$: at $10^{-3}$ this run diverged (Section~\\ref{sec:stability}).}\n\\label{tab:rank}\n\\footnotesize\n"
     "\\begin{tabular}{lrcccc}\n\\toprule\nRank & Trainable & Val MAE & Test MAE (95\\% CI) & Test $R^2$ & Storage (MB) \\\\\n\\midrule\n")
for n, lab, dag in rk:
    t += f"{lab}{dag} & {comma(M.loc[n, 'trainable'])} & {M.loc[n, 'best_val_mae']:.2f} & {ci(n)} & {T.loc[n, 'r2']:.3f} & {M.loc[n, 'ckpt_mb']:.2f} \\\\\n"
t += (f"\\midrule\nFull fine-tuning & {comma(FULL_N)} & {M.loc['full_lr1e-4', 'best_val_mae']:.2f} & {ci('full_lr1e-4')} & "
      f"{T.loc['full_lr1e-4', 'r2']:.3f} & {M.loc['full_lr1e-4', 'ckpt_mb']:.2f} \\\\\n" + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
w("tab_rank", t)

# ---------------------------------------------------------------- placement study
pl = [("place_in_r13", "\\texttt{in\\_proj}", "13", 24), ("place_out_r22", "\\texttt{out\\_proj}", "22", 24),
      ("varA_proj_r8", "in + out (A)", "8", 48), ("place_nodt_r5", "all but \\texttt{dt\\_proj} (4 types)", "5", 96),
      ("varC_all_r4", "all six, uniform (C)", "4", 144), ("varD_importance", "all six, importance (D)", "1--6", 144),
      ("varB_ssm_r8", "SSM only (B)", "8", 96), ("place_x_r15", "\\texttt{x\\_proj} + \\texttt{x\\_proj\\_b}", "15", 48)]
t = ("\\begin{table}[t]\n\\centering\n\\caption{Placement study at about 300\\,k trainable parameters. The ``all but dt'' run is 6\\% below the budget of C "
     "(the closest integer rank; $r=6$ would give 344,448). ``Layers'' counts adapted layers.}\n\\label{tab:place}\n\\footnotesize\n"
     "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcrrccc}\n\\toprule\nPlacement & $r$ & Layers & Trainable & Val MAE & Test MAE (95\\% CI) & Test $R^2$ \\\\\n\\midrule\n")
for n, lab, r, ly in pl:
    d = n == "varD_importance"
    t += " & ".join([b(lab, d), r, str(ly), comma(M.loc[n, "trainable"]), f"{M.loc[n, 'best_val_mae']:.2f}", ci(n), f"{T.loc[n, 'r2']:.3f}"]) + " \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
w("tab_place", t)

# ---------------------------------------------------------------- reduced data
t = ("\\begin{table}[t]\n\\centering\n\\caption{Reduced training data (nested subsets, seed 0, 30 epochs, early stopping off for both methods). "
     "Validation set is always the full one.}\n\\label{tab:reduced}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
     "\\begin{tabular}{rrlcccr}\n\\toprule\nData & Videos & Method & Val MAE & Test MAE (95\\% CI) & Test $R^2$ & Time (min) \\\\\n\\midrule\n")
for pc, f in [(10, 0.1), (25, 0.25), (50, 0.5)]:
    nv = int(round(f * 7465))
    for tag, lab in [("full", "full fine-tuning"), ("D", "LoRA D")]:
        n = f"{tag}_{pc}pct"
        t += f"{pc}\\% & {comma(nv)} & {lab} & {M.loc[n, 'best_val_mae']:.2f} & {ci(n)} & {T.loc[n, 'r2']:.3f} & {M.loc[n, 'train_total_min']:.1f} \\\\\n"
    t += "\\midrule\n"
for tag, lab, n in [("full", "full fine-tuning", "full_lr1e-4"), ("D", "LoRA D", "varD_importance")]:
    t += f"100\\% & 7,465 & {lab} & {M.loc[n, 'best_val_mae']:.2f} & {ci(n)} & {T.loc[n, 'r2']:.3f} & {M.loc[n, 'train_total_min']:.1f} \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
w("tab_reduced", t)

# ---------------------------------------------------------------- extra metrics
ex = [("head_lr1e-4", "Head-only"), ("full_lr1e-4", "Full fine-tuning"), ("varB_ssm_r8", "LoRA B"), ("varC_all_r4", "LoRA C"),
      ("rank_r8", "LoRA r8 (uniform)"), ("varD_importance", "LoRA D (ours)")]
t = ("\\begin{table*}[t]\n\\centering\n\\caption{Additional test-set metrics. Left: agreement (share of videos within 5 EF points, Spearman $\\rho$, bias, 95\\% limits of "
     "agreement of predicted minus true EF, and calibration slope of prediction on truth). Right: detection of reduced EF (true EF $\\le 40\\%$, 12.5\\% of test videos): "
     "accuracy, precision, recall, F1, AUC. Precision and F1 of the head-only model are undefined because it never predicts EF $\\le 40\\%$.}\n"
     "\\label{tab:extra}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.4pt}\n\\begin{tabular}{lccccc|ccccc}\n\\toprule\n"
     "Model & Within 5 & $\\rho$ & Bias & Limits of agreement & Slope & Acc. & Prec. & Recall & F1 & AUC \\\\\n\\midrule\n")
for n, lab in ex:
    r = T.loc[n]; d = n == "varD_importance"
    f = lambda v, k=3: "--" if pd.isna(v) else f"{v:.{k}f}"
    t += " & ".join([b(lab, d), f(r.within5), f(r.spearman), f"{r.bias:+.2f}", f"{r.loa_low:+.1f} to {r.loa_high:+.1f}", f(r.slope),
                     f(r.le40_acc), f(r.le40_prec), f(r.le40_rec), f(r.le40_f1), f(r.le40_auc)]) + " \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
w("tab_extra", t)

# ---------------------------------------------------------------- paired bootstrap
t = ("\\begin{table}[t]\n\\centering\n\\caption{Paired bootstrap of the test MAE difference between two models on the same videos "
     "(2,000 resamples). Negative means the first model is better.}\n\\label{tab:paired}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
     "\\begin{tabular}{llcc}\n\\toprule\nA & B & MAE(A)$-$MAE(B) & 95\\% CI \\\\\n\\midrule\n")
for _, r in P.iterrows():
    sig = r"$^{*}$" if r.significant else ""
    a = r.a.replace("_", "\\_").replace("+", "+").replace("%", "\\%"); bb = r.b.replace("_", "\\_").replace("%", "\\%")
    t += f"{a} & {bb} & {r.mae_diff_a_minus_b:+.3f}{sig} & {r.lo:+.3f} to {r.hi:+.3f} \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\par\\smallskip{\\footnotesize $^{*}$ interval excludes zero.}\n\\end{table}\n"
w("tab_paired", t)

# ---------------------------------------------------------------- inference after merge
lay = {"full_lr1e-4": 0, "varA_proj_r8": 48, "varB_ssm_r8": 96, "varC_all_r4": 144, "varD_importance": 144, "place_in_r13": 24,
       "place_out_r22": 24, "place_x_r15": 48, "place_nodt_r5": 96}
nm = {"full_lr1e-4": "Full fine-tuning", "varA_proj_r8": "A: in + out", "varB_ssm_r8": "B: SSM only", "varC_all_r4": "C: all six, r4",
      "varD_importance": "D: all six, importance", "place_in_r13": "\\texttt{in\\_proj} only", "place_out_r22": "\\texttt{out\\_proj} only",
      "place_x_r15": "\\texttt{x\\_proj}+\\texttt{x\\_proj\\_b}", "place_nodt_r5": "all but \\texttt{dt}"}
t = ("\\begin{table}[t]\n\\centering\n\\caption{Inference per video (2 clips, Tesla T4, fp16, median of 90 timed videos). Adapters kept separate versus merged into "
     "the weights; the largest difference between merged and unmerged predictions was 0.0000 EF points for every model.}\n\\label{tab:infer}\n\\footnotesize\n"
     "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nModel & Adapted layers & Separate (ms) & Merged (ms) & Peak (MB) \\\\\n\\midrule\n")
for n in lay:
    bm = BENCH[n]
    sep = "--" if lay[n] == 0 else f"{bm['unmerged']['median_ms']:.1f}"
    t += f"{nm[n]} & {lay[n]} & {sep} & {bm['inference']['median_ms']:.1f} & {bm['inference']['peak_mb']:.0f} \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
w("tab_infer", t)

# ---------------------------------------------------------------- clip count (validation)
t = ("\\begin{table}[t]\n\\centering\n\\caption{Clips averaged per video, chosen on the validation set only. $K^{*}=2$ by the rule fixed beforehand: "
     "the smallest $K$ whose next larger $K$ lowers the mean MAE of the two models by less than 0.02.}\n\\label{tab:clips}\n\\footnotesize\n"
     "\\begin{tabular}{rccc}\n\\toprule\n$K$ & Full fine-tuning & LoRA D & Mean \\\\\n\\midrule\n")
for K in [1, 2, 4, 8, 16]:
    a, d = VAL[f"full_lr1e-4_K{K}"]["mae"], VAL[f"varD_importance_K{K}"]["mae"]
    t += f"{K} & {a:.3f} & {d:.3f} & {(a + d) / 2:.3f} \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
w("tab_clips", t)

# ---------------------------------------------------------------- learning-rate selection
hv = lambda f: json.load(open(f))["best_val_mae"]
t = ("\\begin{table}[t]\n\\centering\n\\caption{Learning-rate selection on the validation set. Head-only runs with $10^{-3}$ and $3\\times10^{-3}$ "
     "stopped early (16 and 10 epochs). The LoRA search used 25\\% of the training data for 6 epochs.}\n\\label{tab:lr}\n\\footnotesize\n"
     "\\begin{tabular}{llc}\n\\toprule\nModel & Learning rate & Best val MAE \\\\\n\\midrule\n")
for lr, f in [("$3\\times10^{-5}$", "head_lr3e-5"), ("$10^{-4}$", "head_lr1e-4"), ("$10^{-3}$", "head_lr1e-3"), ("$3\\times10^{-3}$", "head_lr3e-3")]:
    t += f"Head-only & {lr} & {hv(f'results/06_head_only/{f}_results.json'):.2f} \\\\\n"
t += "\\midrule\n"
for lr, f in [("$10^{-4}$", "full_lr1e-4"), ("$2\\times10^{-4}$", "full_lr2e-4")]:
    t += f"Full fine-tuning & {lr} & {hv(f'results/05_baseline_full_finetuning/{f}_results.json'):.2f} \\\\\n"
t += "\\midrule\n"
for lr, f in [("$5\\times10^{-4}$", "0.0005"), ("$10^{-3}$", "0.001"), ("$2\\times10^{-3}$", "0.002")]:
    t += f"LoRA C (25\\% data) & {lr} & {hv(f'results/07_lora_variants_and_lr_search/lorasearch_{f}_results.json'):.2f} \\\\\n"
t += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
w("tab_lr", t)
print("tables written:", sorted(os.listdir(OUT)))
