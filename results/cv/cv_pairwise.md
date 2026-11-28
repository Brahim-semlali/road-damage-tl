| Configuration A | Configuration B | Folds | Mean F1 (A - B) | Paired t-test p | Wilcoxon p |
|---|---|---|---|---|---|
| AlexNet / Partial fine-tuning | CNN (scratch) / From scratch | 5 | +0.0061 | 0.474 | 0.625 |
| AlexNet / Partial fine-tuning | ViT-B/16 / Full fine-tuning | 5 | -0.0087 | 0.276 | 0.438 |
| CNN (scratch) / From scratch | ViT-B/16 / Full fine-tuning | 5 | -0.0148 | 0.003 | 0.062 |

With 5 folds the tests have little power (the smallest possible two-sided Wilcoxon p-value is 0.0625): a large p-value means 'no detectable difference', not 'equal'.
