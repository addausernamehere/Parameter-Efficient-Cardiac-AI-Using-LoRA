# Parameter-Efficient Cardiac AI Using LoRA

**Subject:** AI-512  |  **Team:** 3  |  **Institute:** Department of CSE, IIT Ropar
**Team members:** Charvi Pahuja, Krishna Agarwal, Tamanna

**Description.** We predict the left-ventricular ejection fraction (EF) directly from echocardiography videos (EchoNet-Dynamic) by adapting a pretrained **VideoMamba-Tiny** (6.93 M parameters) with **low-rank adaptation (LoRA)**, and compare it with full fine-tuning and head-only training under one identical protocol. LoRA is applied to all six projection layers of every Mamba block (compatible with the fused Mamba kernel; merging is exact). Our variant **D** sets the rank of each layer in proportion to how far full fine-tuning moved that layer's weights, under a fixed parameter budget.

| | Full fine-tuning | LoRA D |
|---|---|---|
| Trainable parameters | 6,930,049 | 305,673 (4.41 %) |
| Test MAE (EF points) | 4.46 | 4.54 |
| Test R² / Pearson | 0.758 / 0.872 | 0.749 / 0.866 |
| Checkpoint size | 26.56 MB | 1.24 MB |
| Inference per video (merged, T4) | 34.9 ms | 34.2 ms |

The 0.08-point MAE gap is not statistically significant (paired bootstrap, 95 % CI −0.04 to +0.21). All results are from one training seed (seed 0), with a run-to-run noise of about 0.1 MAE.

## Start here

1. Read the report: [`documents/final/Report_Team3_Parameter-Efficient_Cardiac_AI_Using_LoRA.pdf`](documents/final/Report_Team3_Parameter-Efficient_Cardiac_AI_Using_LoRA.pdf) (or the slides, [`documents/final/PPT_Team3_Parameter-Efficient_Cardiac_AI_Using_LoRA.pdf`](documents/final/PPT_Team3_Parameter-Efficient_Cardiac_AI_Using_LoRA.pdf)). The problem statement is `documents/final/Problem_Statement.pdf`.
2. See how the project was run, step by step: [`experiments/README.md`](experiments/README.md) (14 numbered steps, from data preparation to the dashboard).
3. Look at the numbers: [`results/README.md`](results/README.md), and the trained models in [`models/`](models/).
4. The model code is small: [`src/`](src/) (backbone, EF wrapper, LoRA, training loop).

## Where each required item is

| Requirement of the problem statement | Where |
|---|---|
| Baseline (full fine-tuning) and LoRA model with a stated innovation (importance-based ranks, variant D) | `models/checkpoints/full_lr1e-4__best.pt`, `varD_importance__best.pt`; code in `src/lora.py`; method in the report |
| Single comparison table on the official test set (MAE, RMSE, R², trainable parameters and ratio, training time per epoch and total, peak GPU memory, inference time after merging, storage) | report Table II; `results/12_evaluation/test/analysis/metrics_table.md`; `results/14_dashboard_data/models.csv` |
| Plot of MAE against trainable parameters | `plots/fig_mae_vs_params.png` |
| Rank study r = 1, 2, 4, 8, 16, 32 | `plots/fig_rank_placement.png` (left); `results/09a_*`, `results/09b_*` |
| Placement study at equal parameters | `plots/fig_rank_placement.png` (right); `results/10_placement_study/` |
| Head-only training | `models/checkpoints/head_lr1e-4__best.pt`; `results/06_head_only/` |
| Pearson correlation and Bland-Altman analysis | `plots/fig_scatter.png`, `plots/fig_bland_altman.png` |
| Storage size of the LoRA parameters against the full model | `models/checkpoints/` file sizes (1.24 MB against 26.56 MB); `results/13_inference_benchmark/` |
| Reduced training data 10, 25, 50 % for both methods | `plots/fig_reduced_data.png`; `results/11_reduced_data/` |
| Further metrics with justification (bootstrap CIs, paired bootstrap, within-5, bias and limits of agreement, calibration slope, Spearman, EF <= 40 detection) | the justification of each is in the header of `analysis/eval_metrics.py`; values in `results/12_evaluation/test/analysis/`; report source `documents/report/main.tex`, section "Additional Metrics and Their Justification" |
| Inference time after merging LoRA, merge changes no prediction | `results/13_inference_benchmark/out/bench/bench.json` |

## Repository layout

```
documents/
  final/             the final report, presentation and problem statement (PDF)
  report/            report LaTeX source, figures and tables (generated from results/); the submitted report is documents/final/
  presentation/      slides LaTeX source, figures and tables (generated from results/)
src/                 model and training code: VideoMamba backbone, EF model, LoRA (apply / merge), training library
experiments/         Kaggle notebooks and scripts in the order they were run, 01 data preparation ... 14 dashboard
results/             outputs of each experiment (same numbers): run logs, per-video test predictions, metric tables, benchmark
plots/               PNG copies of every figure (the PDF versions used in the report are in documents/report/figures)
models/
  checkpoints/       21 trained models: best.pt + results.json each (LoRA files hold only the trained tensors)
  pretrained/        VideoMamba-Tiny Kinetics-400 weights used as the starting point
analysis/            scripts that turn results/ into metrics, tables and figures
data/echo112/        index.csv (split, EF, frame offsets) and stats.json (training mean/std); the 11 GB frames.u8 is NOT here
environment/wheels/  compiled mamba-ssm 1.0.1 and causal-conv1d 1.0.0 wheels (Python 3.13, Linux x86-64, built for the T4)
requirements.txt     Python dependencies
```

## Trained models (`models/checkpoints/`)

Files are named `<run>__best.pt` and `<run>__results.json` (config, trainable parameters, per-epoch history).

| Run | What it is | Trainable | Test MAE |
|---|---|---|---|
| `head_lr1e-4` | head only | 193 | 8.21 |
| `full_lr1e-4` | full fine-tuning (baseline) | 6,930,049 | 4.46 |
| `varA_proj_r8` | LoRA A: in_proj + out_proj, rank 8 | 295,105 | 4.62 |
| `varB_ssm_r8` | LoRA B: state-space layers only, rank 8 | 316,609 | 4.96 |
| `varC_all_r4` | LoRA C: all six layers, uniform rank 4 | 305,857 | 4.56 |
| `varD_importance` | LoRA D: all six layers, importance-based ranks (1 to 6) | 305,673 | 4.54 |
| `rank_r1`, `rank_r2`, `rank_r8`, `rank_r16`, `rank_r32_lr5e-4` | rank study (r32 at lr 5e-4, see note below) | 76,609 to 2,065,345 | 4.80, 4.67, 4.55, 4.61, 4.49 |
| `place_in_r13`, `place_out_r22`, `place_x_r15`, `place_nodt_r5` | placement study at about 300 k parameters | 287 k to 308 k | 4.56, 4.63, 5.71, 4.51 |
| `full_10/25/50pct`, `D_10/25/50pct` | reduced training data, full fine-tuning and LoRA D | | 6.34/6.38, 5.35/5.53, 4.82/4.95 |

A LoRA checkpoint stores only the LoRA matrices and the head; the backbone comes from `models/pretrained/`. The rank map of variant D is `results/07_lora_variants_and_lr_search/rank_map_D.json`.

## What was studied

- Single test-set comparison table with MAE, RMSE, R², Pearson, trainable parameters and ratio, training time per epoch and in total, peak GPU memory, inference time after merging, and storage size.
- MAE against trainable parameters; rank study (r = 1, 2, 4, 8, 16, 32); placement study at equal parameter count; head-only training; reduced data (10, 25, 50 %) for both methods.
- Bland-Altman analysis, Pearson correlation, calibration slope, within-5-points rate, EF ≤ 40 detection metrics, bootstrap and paired-bootstrap confidence intervals, each justified in the report.

Headline findings: LoRA with about 4.4 % of the parameters is statistically indistinguishable from full fine-tuning; accuracy flattens above rank 8; adapters on the input and output projections work while state-space-only adapters are clearly worse; training time and GPU memory fall by only about 2.5 % and 1.1 %; merged LoRA infers as fast as the full model with identical predictions; the stored model is 21 times smaller; with less data both methods degrade alike.

## Protocol (identical for every run unless stated)

Official EchoNet-Dynamic split (7,465 / 1,288 / 1,277). Grey 112x112 clips of 16 frames (every 4th original frame), normalised with training mean/std 0.129 / 0.196 and replicated to 3 channels. AdamW, smooth-L1 loss, batch 16, cosine schedule with 1 warm-up epoch, 30 epochs, fp16 autocast, Tesla T4. Best checkpoint chosen by validation MAE. Learning rates chosen on validation (1e-4 full and head-only, 1e-3 LoRA). The test set was evaluated once per final model with K = 2 clips per video, chosen on validation. Nothing was tuned on the test set.

Known deviations and caveats (also stated in the report):

- Rank 32 diverged at lr 1e-3 (fp16) and was rerun at 5e-4, so that one point breaks the identical-learning-rate protocol. The diverged run is kept in `results/09a_rank_study_r1_r2_r8_r16/diverged_r32_lr1e-3/`.
- Training time and GPU memory come from runs that shared one machine, so they are approximate. Inference time comes from a separate clean benchmark (`results/13_inference_benchmark/`).
- Single seed everywhere; seeds 1 and 2 were not run.
- Reduced-data runs used patience 30 (early stopping off) for both methods so each trains 30 epochs.

## Reproducing

Everything ran on Kaggle (2x Tesla T4), not locally.

**Data.** `experiments/01_data_preparation` decodes the EchoNet-Dynamic videos once into `frames.u8` (887,858 grey 112x112 frames, 11 GB, not in git) with `index.csv` and `stats.json` (both in `data/echo112/`). EchoNet-Dynamic itself must be obtained from its authors under their data-use agreement; the notebook reads it from the Kaggle dataset `mahnurrahman/echonet-dynamic`. `src/train_lib.py` finds `index.csv`, `stats.json` and `frames.u8` by searching `/kaggle/input`.

**Mamba kernels.** `mamba-ssm 1.0.1` and `causal-conv1d 1.0.0` were compiled by us for sm_75 (T4, Python 3.13, Linux x86-64) because no prebuilt wheel matched the Kaggle environment. The wheels are in `environment/wheels/` and install with `pip install --no-deps environment/wheels/*.whl`; `experiments/02_mamba_kernel_build` shows how they were built. `mamba_ssm/__init__.py` must not import `MambaLMHeadModel`; the kernel scripts patch this at start-up. Other GPUs or Python versions need a rebuild.

**Kaggle datasets.** The scripts expect these datasets, here is how to recreate each from the repository: `mamba-wheels-t4` = `environment/wheels/*.whl` + `src/vm_local.py` + `models/pretrained/*.pth`; `echo-code` = `src/echo_model.py`, `src/train_lib.py`, `src/lora.py`; `echo-ckpts` = `models/checkpoints/*`; `echo112-frames` = output of notebook 01.

**Run an experiment.** Steps 09-14 under `experiments/` each have a `run.py` and a `kernel-metadata.json` (Kaggle script kernel); steps 01-08 are notebooks. The scripts attach Kaggle datasets by the original owner's names (`tamanna0110/...`); change the `dataset_sources` and `kernel_sources` to your own copies.

```
python -m kaggle kernels push -p experiments/<experiment> --accelerator NvidiaTeslaT4
```

**Figures, tables, metrics** (run locally, no GPU needed):

```
python analysis/eval_metrics.py results/12_evaluation/test/dl/out/test results/12_evaluation/test/analysis
                                      # metrics, bootstrap CIs, paired differences from the per-video predictions
python analysis/build_dashboard_data.py   # results/14_dashboard_data/predictions.csv and models.csv
python analysis/make_figures.py       # documents/report/figures/*.pdf   (SLIDES=1: documents/presentation/figures)
python analysis/make_tables.py        # documents/report/tables/*.tex
python analysis/make_slide_tables.py  # documents/presentation/tables/*.tex
```

**Dashboard.** `experiments/14_dashboard/run.py` loads all models on one GPU and runs them on a chosen test video or an uploaded video, showing each model's predicted EF, trainable parameters and the error against the reference. Build it with `python build.py` in that folder (it embeds `results/14_dashboard_data/models.csv`), then push it as a Kaggle kernel. The saved test predictions and the model table behind it are in `results/14_dashboard_data/`.

## References

EchoNet-Dynamic (Ouyang et al., NeurIPS ML4H 2019; Nature 2020), LoRA (Hu et al., 2021), Mamba (Gu and Dao, 2023), VideoMamba (Li et al., ECCV 2024).
