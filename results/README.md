# Results

Outputs of each experiment, numbered like `../experiments/`. Each training folder holds, per run, `results.json` (config, trainable parameters, per-epoch history with validation MAE, time and GPU memory) and training logs. Model weights are not duplicated here; they are in `../models/checkpoints/`.

| Folder | Contents |
|---|---|
| `05_baseline_full_finetuning/` | Full fine-tuning at lr 1e-4 and 2e-4 (`*_results.json`) |
| `06_head_only/` | Head-only runs at four learning rates |
| `07_lora_variants_and_lr_search/` | LoRA lr search, variants A, B, C, D, and `rank_map_D.json` (the importance-based ranks of D) |
| `09a_rank_study_r1_r2_r8_r16/` | Rank study; `diverged_r32_lr1e-3/` keeps the evidence of the diverged run |
| `09b_rank_study_r32_rerun/` | Rank 32 at lr 5e-4 |
| `10_placement_study/` | Placement study runs |
| `11_reduced_data/` | Reduced-data runs (10, 25, 50 %) for full fine-tuning and D |
| `12_evaluation/validation/` | Validation evaluation: clip-count (K) selection, reproduction check of every checkpoint |
| `12_evaluation/test/` | The single test evaluation: per-video predictions (`dl/out/test/`) and the metric tables (`analysis/`): MAE, RMSE, R², Pearson, bootstrap CIs, Bland-Altman, EF <= 40 detection, paired differences |
| `13_inference_benchmark/` | Inference time, GPU memory, merge check, storage (`out/bench/bench.json`) |
| `14_dashboard_data/` | `predictions.csv` (every model's prediction for every test video) and `models.csv` (one row per model: parameters, training time, memory, test metrics) |

The tables and figures in `../documents/` are generated from these files by `../analysis/`; nothing in the LaTeX tables is typed by hand.
