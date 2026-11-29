| Model | Strategy | F1 full image | F1 road only | Δ F1 (road − full) |
|---|---|---|---|---|
| CNN (scratch) | From scratch | 0.9160 | 0.8913 | -0.0247 |
| AlexNet | Partial fine-tuning | 0.9458 | 0.9102 | -0.0356 |
| ConvNeXtV2-T | Full fine-tuning | 0.9432 | 0.9618 | +0.0186 |
| NFNet-F1 | Full fine-tuning | 0.9505 | 0.9436 | -0.0069 |
| ViT-B/16 | Full fine-tuning | 0.9539 | 0.9579 | +0.0040 |

Same fixed test set (310 images). Road only = SegFormer road region, gray elsewhere (src/data/road_mask.py). A negative Δ is the part of the score that came from outside the road.
