"""Metrics from saved per-video predictions (preds_<name>_K<k>.csv: video, split, true_ef, pred_ef).

Usage: python analysis/eval_metrics.py <preds_dir> <out_dir> [K]
Writes <out_dir>/metrics_table.csv / .md, <out_dir>/paired_differences.csv / .md.

Every extra metric has a reason (also copied into the report):
- MAE, RMSE: size of the error in EF points; RMSE punishes the large misses more. R2: share of EF variance explained.
- Pearson r: linear agreement; Spearman rho: rank agreement (insensitive to a monotone bias).
- 95% bootstrap CI of MAE (2000 resamples of videos): a single test set has sampling noise; this shows how big.
- Within-5 share: fraction of videos with |error| <= 5 EF points, a clinically readable accuracy (5 points is about the
  inter-observer variability of manual EF).
- Bias and 95% limits of agreement (Bland-Altman): systematic over/under-estimation, and the range containing 95% of errors.
- Calibration slope (pred regressed on true): <1 means the model shrinks toward the mean (typical for regression to the mean).
- Classification at EF <= 40 (reduced EF, the usual heart-failure cut) and EF < 50: accuracy, precision, recall (sensitivity),
  specificity, F1, balanced accuracy, AUC (score = -predicted EF). Regression is the training task; these show whether the
  predicted EF is useful for the decisions clinicians make with it. Accuracy alone is misleading when classes are unbalanced,
  hence the others.
- 3-class (<=40 / 40-50 / >=50) accuracy and macro-F1.
- Paired bootstrap of the MAE difference between two models on the same videos: separates a real difference from noise.
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd

K = sys.argv[3] if len(sys.argv) > 3 else "2"
SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
NBOOT, RNG = 2000, np.random.RandomState(0)

ORDER = ["head_lr1e-4", "full_lr1e-4", "varA_proj_r8", "varB_ssm_r8", "varC_all_r4", "varD_importance",
         "rank_r1", "rank_r2", "rank_r8", "rank_r16", "rank_r32_lr5e-4",
         "place_in_r13", "place_out_r22", "place_x_r15", "place_nodt_r5",
         "full_10pct", "full_25pct", "full_50pct", "D_10pct", "D_25pct", "D_50pct"]
LABEL = {"head_lr1e-4": "Head-only", "full_lr1e-4": "Full fine-tuning", "varA_proj_r8": "LoRA A in/out r8",
         "varB_ssm_r8": "LoRA B SSM r8", "varC_all_r4": "LoRA C uniform r4", "varD_importance": "LoRA D importance",
         "rank_r1": "Rank r1", "rank_r2": "Rank r2", "rank_r8": "Rank r8", "rank_r16": "Rank r16",
         "rank_r32_lr5e-4": "Rank r32 (lr 5e-4)", "place_in_r13": "Place in_proj r13",
         "place_out_r22": "Place out_proj r22", "place_x_r15": "Place x_proj+x_proj_b r15",
         "place_nodt_r5": "Place all but dt r5", "full_10pct": "Full FT 10% data", "full_25pct": "Full FT 25% data",
         "full_50pct": "Full FT 50% data", "D_10pct": "LoRA D 10% data", "D_25pct": "LoRA D 25% data",
         "D_50pct": "LoRA D 50% data"}


def auc(score, pos):
    """Mann-Whitney AUC with tie handling; pos is a boolean array."""
    r = pd.Series(score).rank().values
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def binary(t, p, cut, strict):
    pos_t = (t < cut) if strict else (t <= cut)
    pos_p = (p < cut) if strict else (p <= cut)
    tp, fp = int((pos_t & pos_p).sum()), int((~pos_t & pos_p).sum())
    fn, tn = int((pos_t & ~pos_p).sum()), int((~pos_t & ~pos_p).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    return dict(acc=(tp + tn) / len(t), prec=prec, rec=rec, spec=spec, f1=f1, bacc=(rec + spec) / 2,
                auc=auc(-p, pos_t), prevalence=float(pos_t.mean()))


def three(x):
    return np.where(x <= 40, 0, np.where(x < 50, 1, 2))


def metrics(t, p):
    e = p - t
    m = dict(n=len(t), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()),
             r2=1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum(), pearson=np.corrcoef(p, t)[0, 1],
             spearman=pd.Series(p).rank().corr(pd.Series(t).rank()), within5=(np.abs(e) <= 5).mean(),
             bias=e.mean(), loa_low=e.mean() - 1.96 * e.std(ddof=1), loa_high=e.mean() + 1.96 * e.std(ddof=1),
             slope=np.polyfit(t, p, 1)[0])
    idx = RNG.randint(0, len(t), (NBOOT, len(t)))
    bm = np.abs(e)[idx].mean(1)
    m["mae_lo"], m["mae_hi"] = np.percentile(bm, [2.5, 97.5])
    for cut, strict, tag in ((40, False, "le40"), (50, True, "lt50")):
        for k, v in binary(t, p, cut, strict).items():
            m[f"{tag}_{k}"] = v
    a, b = three(t), three(p)
    m["cls3_acc"] = (a == b).mean()
    f1s = []
    for c in range(3):
        tp = ((a == c) & (b == c)).sum(); fp = ((a != c) & (b == c)).sum(); fn = ((a == c) & (b != c)).sum()
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    m["cls3_macro_f1"] = float(np.mean(f1s))
    return m


preds, rows = {}, []
for name in ORDER:
    f = f"{SRC}/preds_{name}_K{K}.csv"
    if not os.path.exists(f):
        print("missing", f); continue
    d = pd.read_csv(f)
    preds[name] = d
    rec = {}
    mf = f"{SRC}/metrics_{name}_K{K}.json"
    if os.path.exists(mf):
        j = json.load(open(mf)); rec = {"trainable": j.get("trainable")}
    t, p = d.true_ef.values.astype(float), d.pred_ef.values.astype(float)
    rows.append({"name": name, "label": LABEL[name], **rec, **metrics(t, p)})
df = pd.DataFrame(rows)
if "full_lr1e-4" in preds:
    full_n = df.loc[df.name == "full_lr1e-4", "trainable"].iloc[0] if "trainable" in df else None
    if full_n: df["trainable_ratio_pct"] = 100 * df.trainable / full_n
df.to_csv(f"{OUT}/metrics_table.csv", index=False)


def fmt(v, f):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)


cols = [("label", "Model", "s"), ("trainable", "Trainable", ",.0f"), ("mae", "MAE", ".2f"), ("rmse", "RMSE", ".2f"),
        ("r2", "R2", ".3f"), ("pearson", "Pearson", ".3f"), ("within5", "Within 5", ".3f"), ("bias", "Bias", "+.2f"),
        ("le40_acc", "Acc<=40", ".3f"), ("le40_prec", "Prec<=40", ".3f"), ("le40_rec", "Recall<=40", ".3f"),
        ("le40_f1", "F1<=40", ".3f"), ("le40_auc", "AUC<=40", ".3f"), ("cls3_acc", "3-class acc", ".3f")]
md = "| " + " | ".join(c[1] for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
for _, r in df.iterrows():
    md += "| " + " | ".join(fmt(r[c], f) if f != "s" else str(r[c]) for c, _, f in cols) + " |\n"
md += "\nMAE 95% bootstrap CI:\n\n| Model | MAE | 95% CI |\n|---|---|---|\n"
for _, r in df.iterrows():
    md += f"| {r.label} | {r.mae:.2f} | {r.mae_lo:.2f} to {r.mae_hi:.2f} |\n"
open(f"{OUT}/metrics_table.md", "w", encoding="utf-8").write(md)

PAIRS = [("varD_importance", "full_lr1e-4"), ("varC_all_r4", "full_lr1e-4"), ("varD_importance", "varC_all_r4"),
         ("rank_r8", "full_lr1e-4"), ("rank_r8", "varC_all_r4"), ("rank_r16", "rank_r8"), ("place_x_r15", "varC_all_r4"),
         ("D_10pct", "full_10pct"), ("D_25pct", "full_25pct"), ("D_50pct", "full_50pct")]
pr = []
for a, b in PAIRS:
    if a in preds and b in preds:
        da, db = preds[a].set_index("video"), preds[b].set_index("video")
        common = da.index.intersection(db.index)
        t = da.loc[common, "true_ef"].values.astype(float)
        diff = np.abs(da.loc[common, "pred_ef"].values - t) - np.abs(db.loc[common, "pred_ef"].values - t)
        idx = RNG.randint(0, len(diff), (NBOOT, len(diff)))
        bm = diff[idx].mean(1); lo, hi = np.percentile(bm, [2.5, 97.5])
        pr.append(dict(a=LABEL[a], b=LABEL[b], mae_diff_a_minus_b=diff.mean(), lo=lo, hi=hi,
                       significant=bool(lo > 0 or hi < 0)))
pdf = pd.DataFrame(pr); pdf.to_csv(f"{OUT}/paired_differences.csv", index=False)
md2 = "MAE(A) - MAE(B) on the same videos, paired bootstrap 95% CI (negative = A better):\n\n| A | B | diff | 95% CI | excludes 0 |\n|---|---|---|---|---|\n"
for _, r in pdf.iterrows():
    md2 += f"| {r.a} | {r.b} | {r.mae_diff_a_minus_b:+.3f} | {r.lo:+.3f} to {r.hi:+.3f} | {'yes' if r.significant else 'no'} |\n"
open(f"{OUT}/paired_differences.md", "w", encoding="utf-8").write(md2)
print(md); print(md2)
