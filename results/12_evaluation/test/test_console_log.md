# TEST-set results, K = 2 clips (K chosen on validation), single pass, from the console log of the manual run (echo-eval v6)
Test split: 1277 videos. All 21 checkpoints loaded, FAILED: none. Validation reproduction of every model matched training-time val MAE (see results/eval_val).

| Model | MAE | RMSE | R2 | Pearson |
|---|---|---|---|---|
| head_lr1e-4 | 8.210 | 11.923 | 0.049 | 0.370 |
| full_lr1e-4 | 4.459 | 6.015 | 0.758 | 0.872 |
| varA_proj_r8 | 4.621 | 6.212 | 0.742 | 0.862 |
| varB_ssm_r8 | 4.962 | 6.684 | 0.701 | 0.840 |
| varC_all_r4 | 4.559 | 6.165 | 0.746 | 0.865 |
| varD_importance | 4.543 | 6.126 | 0.749 | 0.866 |
| rank_r1 | 4.796 | 6.469 | 0.720 | 0.851 |
| rank_r2 | 4.669 | 6.329 | 0.732 | 0.858 |
| rank_r8 | 4.551 | 6.134 | 0.748 | 0.866 |
| rank_r16 | 4.609 | 6.152 | 0.747 | 0.865 |
| rank_r32_lr5e-4 | 4.493 | 6.093 | 0.752 | 0.869 |
| place_in_r13 | 4.563 | 6.118 | 0.750 | 0.868 |
| place_out_r22 | 4.627 | 6.225 | 0.741 | 0.861 |
| place_x_r15 | 5.710 | 7.816 | 0.591 | 0.772 |
| place_nodt_r5 | 4.508 | 6.073 | 0.753 | 0.869 |
| full_10pct | 6.337 | 8.646 | 0.500 | 0.713 |
| full_25pct | 5.351 | 7.256 | 0.648 | 0.809 |
| full_50pct | 4.817 | 6.403 | 0.726 | 0.852 |
| D_10pct | 6.381 | 8.752 | 0.488 | 0.708 |
| D_25pct | 5.525 | 7.534 | 0.620 | 0.791 |
| D_50pct | 4.949 | 6.681 | 0.701 | 0.839 |
