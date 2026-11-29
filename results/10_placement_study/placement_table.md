| Placement | Layers | Trainable | % of full FT | Val MAE | Val RMSE | Val R2 | Pearson | Best epoch |
|---|---|---|---|---|---|---|---|---|
| In-proj only (r13) | in_proj | 299,713 | 4.32% | 4.39 | 5.86 | 0.773 | 0.880 | 26 |
| Out-proj only (r22) | out_proj | 304,321 | 4.39% | 4.43 | 5.97 | 0.765 | 0.875 | 27 |
| x_proj + x_proj_b (r15) | x_proj, x_proj_b | 308,353 | 4.45% | 5.67 | 7.74 | 0.604 | 0.779 | 30 |
| All except dt (r5) | in, out, x_proj, x_proj_b | 287,233 | 4.14% | 4.40 | 5.86 | 0.773 | 0.880 | 26 |
| Variant A: in+out proj (r8) | in_proj, out_proj | 295,105 | 4.26% | 4.39 | 5.93 | 0.768 | 0.877 | 27 |
| Variant B: SSM projections (r8) | x_proj, x_proj_b, dt_proj, dt_proj_b | 316,609 | 4.57% | 4.69 | 6.40 | 0.729 | 0.855 | 29 |
| Variant C: all six (r4) | all six | 305,857 | 4.41% | 4.32 | 5.77 | 0.780 | 0.884 | 27 |
| Variant D: all six, importance ranks | all six | 305,673 | 4.41% | 4.30 | 5.71 | 0.785 | 0.886 | 30 |

All rows use lr 1e-3, scale 2.0, 30 epochs, seed 0. Budgets are ~300k params but not identical (287k to 316k); place_nodt_r5 is 6% below C. Single seed: differences below ~0.1 MAE are within noise.
