MAE(A) - MAE(B) on the same videos, paired bootstrap 95% CI (negative = A better):

| A | B | diff | 95% CI | excludes 0 |
|---|---|---|---|---|
| LoRA D importance | Full fine-tuning | +0.091 | -0.029 to +0.213 | no |
| LoRA C uniform r4 | Full fine-tuning | +0.119 | -0.008 to +0.244 | no |
| LoRA D importance | LoRA C uniform r4 | -0.028 | -0.143 to +0.086 | no |
| Rank r8 | Full fine-tuning | +0.043 | -0.079 to +0.163 | no |
| Rank r8 | LoRA C uniform r4 | -0.076 | -0.198 to +0.050 | no |
| Rank r16 | Rank r8 | +0.007 | -0.112 to +0.130 | no |
| Place x_proj+x_proj_b r15 | LoRA C uniform r4 | +1.342 | +1.128 to +1.558 | yes |
| LoRA D 10% data | Full FT 10% data | -0.139 | -0.324 to +0.048 | no |
| LoRA D 25% data | Full FT 25% data | +0.074 | -0.102 to +0.254 | no |
| LoRA D 50% data | Full FT 50% data | +0.096 | -0.057 to +0.251 | no |
