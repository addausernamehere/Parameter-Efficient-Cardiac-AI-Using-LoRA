# Experiments, in the order they were run

Every folder is one step of the project and holds the code that ran on Kaggle (2x Tesla T4): a notebook (`*.ipynb`, steps 01-08, with its saved log output) or a script (`run.py`, steps 09-14), plus the Kaggle `kernel-metadata.json` that lists the datasets it attached.
Outputs of each step are in `../results/` under the same number.

| # | Folder | What it does | Results |
|---|---|---|---|
| 01 | `01_data_preparation` | Decodes every EchoNet-Dynamic video once: grey (OpenCV BGR2GRAY), 112x112, every 2nd frame, into one `frames.u8` file, plus `index.csv` (split, EF, offsets) and `stats.json` (training mean/std). Reads the official data from the Kaggle dataset `mahnurrahman/echonet-dynamic`. | `../data/echo112/` (the 11 GB `frames.u8` is not in git) |
| 02 | `02_mamba_kernel_build` | Compiles `mamba-ssm 1.0.1` and `causal-conv1d 1.0.0` for the T4 (sm_75, Python 3.13). | `../environment/wheels/` |
| 03 | `03_environment_check` | Prints Python, PyTorch and CUDA versions. | |
| 04 | `04_pipeline_overfit_smoke_test` | Installs the wheels, loads the data pipeline, overfit test on 32 videos, 1-epoch smoke run. | |
| 05 | `05_baseline_full_finetuning` | Full fine-tuning baseline (learning rates 1e-4 and 2e-4). | `../results/05_baseline_full_finetuning/` |
| 06 | `06_head_only` | Head-only training and its learning-rate search. | `../results/06_head_only/` |
| 07 | `07_lora_variants_and_lr_search` | LoRA learning-rate search (5e-4, 1e-3, 2e-3 on 25 % data) and LoRA variants A, B, C, D. | `../results/07_lora_variants_and_lr_search/` |
| 08 | `08_rank_study_first_attempt` | First launcher for the rank study; superseded by 09a and 09b. | |
| 09a | `09a_rank_study_r1_r2_r8_r16` | Rank study: uniform rank 1, 2, 8, 16 on all six layer types (r4 is variant C). | `../results/09a_rank_study_r1_r2_r8_r16/` |
| 09b | `09b_rank_study_r32_rerun` | Rank 32 rerun at lr 5e-4, because lr 1e-3 diverged (fp16). | `../results/09b_rank_study_r32_rerun/` |
| 10 | `10_placement_study` | Placement study at about 300 k parameters: in_proj only, out_proj only, x_proj+x_proj_b only, all but dt. | `../results/10_placement_study/` |
| 11 | `11_reduced_data` | Full fine-tuning and LoRA D on 10, 25, 50 % of the training videos. | `../results/11_reduced_data/` |
| 12 | `12_evaluation_val_and_test` | Chooses the number of clips K on validation, then evaluates all 21 models on the test set once; saves per-video predictions. | `../results/12_evaluation/` |
| 13 | `13_inference_benchmark` | Clean inference benchmark: time per video, GPU memory, storage, merge check (all 21 models, one at a time). | `../results/13_inference_benchmark/` |
| 14 | `14_dashboard` | Live Gradio dashboard: every model predicts the EF of a chosen test video or an uploaded video. | `../results/14_dashboard_data/` (saved predictions) |

## Running a step

Steps 01-08 are notebooks: upload to Kaggle and run (or `python -m kaggle kernels push -p experiments/<folder>`).
Steps 09-14 are scripts: `python -m kaggle kernels push -p experiments/<folder> --accelerator NvidiaTeslaT4`.

The Kaggle datasets and notebook outputs they attach are named in each `kernel-metadata.json` (owner `tamanna0110`). To run elsewhere, recreate them from this repository, as described in the top-level README ("Reproducing"), and change the names in the metadata.
Each script writes `results.json` after every epoch and resumes from `last.pt`. Run the first epoch as a smoke test (`SMOKE=1` where the script supports it) before a full run.
