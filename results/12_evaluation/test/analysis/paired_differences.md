MAE(A) - MAE(B) on the same videos, paired bootstrap 95% CI (negative = A better):

| A | B | diff | 95% CI | excludes 0 |
|---|---|---|---|---|
| LoRA D importance | Full fine-tuning | +0.084 | -0.044 to +0.209 | no |
| LoRA C uniform r4 | Full fine-tuning | +0.100 | -0.036 to +0.238 | no |
| LoRA D importance | LoRA C uniform r4 | -0.016 | -0.136 to +0.106 | no |
| Rank r8 | Full fine-tuning | +0.092 | -0.040 to +0.224 | no |
| Rank r8 | LoRA C uniform r4 | -0.009 | -0.134 to +0.122 | no |
| Rank r16 | Rank r8 | +0.058 | -0.056 to +0.172 | no |
| Place x_proj+x_proj_b r15 | LoRA C uniform r4 | +1.151 | +0.925 to +1.365 | yes |
| LoRA D 10% data | Full FT 10% data | +0.044 | -0.142 to +0.236 | no |
| LoRA D 25% data | Full FT 25% data | +0.174 | +0.002 to +0.360 | yes |
| LoRA D 50% data | Full FT 50% data | +0.133 | -0.023 to +0.290 | no |
