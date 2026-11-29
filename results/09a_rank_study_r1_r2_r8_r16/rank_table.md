| Rank | Trainable params | % of full FT | Val MAE | Val RMSE | Val R2 | Pearson | Best epoch |
|---|---|---|---|---|---|---|---|
| 1 | 76,609 | 1.11% | 4.48 | 6.04 | 0.759 | 0.872 | 30 |
| 2 | 153,025 | 2.21% | 4.46 | 6.02 | 0.761 | 0.873 | 28 |
| 4 | 305,857 | 4.41% | 4.32 | 5.77 | 0.780 | 0.884 | 27 |
| 8 | 611,521 | 8.82% | 4.25 | 5.70 | 0.785 | 0.887 | 30 |
| 16 | 1,146,817 | 16.55% | 4.26 | 5.67 | 0.788 | 0.888 | 27 |
| 32 (lr 5e-4)* | 2,065,345 | 29.80% | 4.25 | 5.75 | 0.782 | 0.885 | 26 |

*r32 diverged to NaN at lr 1e-3 (kept in diverged_r32_lr1e-3/), so it was rerun at lr 5e-4; all other ranks used lr 1e-3. Not an identical-protocol comparison.
