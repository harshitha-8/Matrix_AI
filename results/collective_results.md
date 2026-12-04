**Table 4. Persona collapse (diversity sweep, 50 agents, 400 questions, mean of 5 seeds).**

| Diversity | Single agent | Majority | Confidence-weighted | Surprisingly popular | Effective crowd size | Confident consensus errors | Answer homogeneity (label-free) |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.661 | 0.591 | 0.634 | 0.725 | 2.0 | 0.224 | 0.674 |
| 0.2 | 0.665 | 0.593 | 0.693 | 0.886 | 2.6 | 0.062 | 0.585 |
| 0.4 | 0.668 | 0.641 | 0.793 | 0.963 | 3.6 | 0.008 | 0.511 |
| 0.6 | 0.670 | 0.782 | 0.905 | 0.990 | 5.3 | 0.001 | 0.450 |
| 0.8 | 0.673 | 0.928 | 0.977 | 0.998 | 8.6 | 0.000 | 0.402 |
| 1.0 | 0.677 | 0.993 | 0.998 | 1.000 | 15.6 | 0.000 | 0.370 |

**Table 5. Meta-predictions that mirror the crowd (social accuracy sweep).**

| Social accuracy | Majority | Surprisingly popular | Surprise (label-free) |
|---|---|---|---|
| 0.0 | 0.608 | 0.936 | 0.140 |
| 0.25 | 0.608 | 0.935 | 0.105 |
| 0.5 | 0.608 | 0.934 | 0.070 |
| 0.75 | 0.608 | 0.919 | 0.035 |
| 0.9 | 0.608 | 0.802 | 0.015 |
| 1.0 | 0.608 | 0.229 | 0.005 |

**Table 6. Shared metacognition (does the base model know when it is wrong?).**

| Base-model sensitivity | Majority | Confidence-weighted | Metacognitive AUROC |
|---|---|---|---|
| 0.0 | 0.608 | 0.717 | 0.723 |
| 0.5 | 0.608 | 0.748 | 0.787 |
| 1.0 | 0.608 | 0.776 | 0.840 |
| 1.5 | 0.608 | 0.805 | 0.881 |
| 2.0 | 0.608 | 0.833 | 0.911 |
| 3.0 | 0.608 | 0.895 | 0.945 |

**Table 7. Do label-free diagnostics track the labelled quantities? (Spearman rank correlation over 300 random crowds.)**

| Label-free signal vs labelled quantity | Spearman ρ |
|---|---|
| answer_homogeneity vs effective crowd size | -0.75 |
| answer_homogeneity vs error correlation | +0.75 |
| agreement vs confident consensus errors | +0.59 |
| surprise vs surprisingly-popular gain over majority | +0.07 |
| sp_disagreement vs surprisingly-popular gain over majority | +0.42 |
