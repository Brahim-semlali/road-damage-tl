| Configuration | Folds | CV Accuracy | CV Precision | CV Recall | CV F1-score | CV AUC | Fixed-test F1 | Fixed-test AUC | Training time (min) |
|---|---|---|---|---|---|---|---|---|---|
| CNN (scratch) / From scratch | 5/5 | 0.9635 ± 0.0091 | 0.9579 ± 0.0097 | 0.9566 ± 0.0112 | 0.9568 ± 0.0104 | 0.9943 ± 0.0027 | 0.9320 ± 0.0057 | 0.9822 | 9.1 |
| AlexNet / Partial fine-tuning | 5/5 | 0.9681 ± 0.0089 | 0.9639 ± 0.0100 | 0.9628 ± 0.0105 | 0.9629 ± 0.0104 | 0.9925 ± 0.0029 | 0.9422 ± 0.0039 | 0.9853 | 8.6 |
| ViT-B/16 / Full fine-tuning | 5/5 | 0.9761 ± 0.0059 | 0.9733 ± 0.0076 | 0.9707 ± 0.0075 | 0.9716 ± 0.0071 | 0.9938 ± 0.0033 | 0.9470 ± 0.0093 | 0.9911 | 10.2 |

Stratified 5-fold cross-validation on the train+val pool (1,756 images); CV = metrics on the held-out folds (mean ± std over folds). Fixed test = the same 310 test images, scored by each fold model.
