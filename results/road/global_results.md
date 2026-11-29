| Model | Strategy | Runs | Accuracy | Precision | Recall | F1-score | AUC | Params (M) | Trainable (M) | Training time (min) | Peak GPU mem (MB) | Latency (ms) | Best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN (scratch) | From scratch | 1 | 0.9129 | 0.9091 | 0.8885 | 0.8913 | 0.9769 | 4.72 | 4.72 | 6.57 | 1128 | 3.09 | 26 |
| AlexNet | Partial fine-tuning | 1 | 0.9258 | 0.9189 | 0.9055 | 0.9102 | 0.9743 | 57.02 | 56.03 | 7.57 | 1110 | 2.14 | 28 |
| ConvNeXtV2-T | Full fine-tuning | 1 | 0.9677 | 0.9686 | 0.9586 | **0.9618** | 0.9911 | 27.87 | 27.87 | 10.18 | 3803 | 8.72 | 24 |
| NFNet-F1 | Full fine-tuning | 1 | 0.9516 | 0.9484 | 0.9417 | 0.9436 | 0.9877 | 129.57 | 129.57 | 11.29 | 4145 | 30.24 | 11 |
| ViT-B/16 | Full fine-tuning | 1 | 0.9645 | 0.9659 | 0.9544 | 0.9579 | 0.9873 | 85.80 | 85.80 | 9.92 | 3292 | 18.19 | 21 |

Metrics are the mean over the repeated runs (Runs > 1: mean ± std of the macro F1); figures use the median-F1 run of each model/strategy.
