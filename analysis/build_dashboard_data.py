"""Builds the two data files behind the EF dashboard.

results/14_dashboard_data/predictions.csv : one row per TEST video, true EF and every model's predicted EF (K=2 clips).
results/14_dashboard_data/models.csv      : one row per model: parameters, training time / GPU memory (from results.json of each
                                    training run), checkpoint size, test metrics, reduced-EF detection metrics, and the
                                    measured inference time / GPU memory if results/13_inference_benchmark/bench.json exists.
Usage: python analysis/build_dashboard_data.py
"""
import json, os
import numpy as np
import pandas as pd

STAGE, TEST, OUT = "models/checkpoints", "results/12_evaluation/test", "results/14_dashboard_data"
BENCH = "results/13_inference_benchmark/out/bench/bench.json"
os.makedirs(OUT, exist_ok=True)
metrics = pd.read_csv(f"{TEST}/analysis/metrics_table.csv").set_index("name")
order = list(metrics.index)

GROUP = {"head_lr1e-4": "Head-only", "full_lr1e-4": "Full fine-tuning",
         "varA_proj_r8": "LoRA variants", "varB_ssm_r8": "LoRA variants", "varC_all_r4": "LoRA variants",
         "varD_importance": "LoRA variants (ours: D)"}
for n in order:
    if n.startswith("rank_"): GROUP[n] = "Rank study"
    elif n.startswith("place_"): GROUP[n] = "Placement study"
    elif n.startswith("full_") and n.endswith("pct"): GROUP[n] = "Reduced data, full FT"
    elif n.startswith("D_"): GROUP[n] = "Reduced data, LoRA D"

bench = json.load(open(BENCH))["models"] if os.path.exists(BENCH) else {}
full_trainable = json.load(open(f"{STAGE}/full_lr1e-4__results.json"))["trainable"]
rows = []
for n in order:
    r = json.load(open(f"{STAGE}/{n}__results.json"))
    h = r["history"]
    t = [x["train_time_s"] for x in h]
    m = metrics.loc[n]
    row = dict(model=n, label=m["label"], group=GROUP[n], mode=r["cfg"]["mode"],
               data_pct=round(100 * r["cfg"].get("frac", 1.0)), trainable=int(r["trainable"]),
               trainable_pct=100 * r["trainable"] / full_trainable, epochs=len(h),
               train_total_min=sum(t) / 60, train_epoch_min=float(np.mean(t)) / 60,
               train_peak_gb=max(x["peak_gb"] for x in h), best_val_mae=r["best_val_mae"],
               ckpt_mb=os.path.getsize(f"{STAGE}/{n}__best.pt") / 2 ** 20,
               test_mae=m["mae"], test_rmse=m["rmse"], test_r2=m["r2"], test_pearson=m["pearson"],
               det_acc=m["le40_acc"], det_prec=m["le40_prec"], det_recall=m["le40_rec"], det_f1=m["le40_f1"],
               det_auc=m["le40_auc"])
    b = bench.get(n)
    row["infer_ms"] = b["inference"]["median_ms"] if b else np.nan
    row["infer_peak_mb"] = b["inference"]["peak_mb"] if b else np.nan
    row["infer_unmerged_ms"] = b["unmerged"]["median_ms"] if b else np.nan
    rows.append(row)
pd.DataFrame(rows).round(4).to_csv(f"{OUT}/models.csv", index=False)

pred = None
for n in order:
    d = pd.read_csv(f"{TEST}/dl/out/test/preds_{n}_K2.csv")
    if pred is None:
        pred = d[["video", "true_ef"]].copy()
    assert (pred.video.values == d.video.values).all(), n
    pred[n] = d.pred_ef.round(1).values
pred["true_ef"] = pred.true_ef.round(1)
pred.sort_values("video").to_csv(f"{OUT}/predictions.csv", index=False)
print(len(rows), "models,", len(pred), "videos; bench included:", bool(bench))
print(pd.DataFrame(rows)[["model", "trainable", "train_total_min", "train_epoch_min", "train_peak_gb", "ckpt_mb", "test_mae", "infer_ms"]].round(2).to_string())
