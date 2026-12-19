# Photo detector: before vs after fine-tuning (Open Images test photos, held out)

Before: COCO YOLO26x as published, conf 0.5. After: runs/photo_ft_x/weights/best.pt (fine-tuned on Open Images *train* photos), conf 0.55. Both at 640 px; settings chosen on val only.

| Photos | Model | Precision | Recall | F1 | Count MAE | MAPE % | Exact count % |
|---|---|---|---|---|---|---|---|
| All (2,063) | before | 0.964 | 0.906 | 0.934 | 0.133 | 8.2 | 88.9 |
| All (2,063) | after | 0.962 | 0.930 | 0.946 | 0.110 | 6.2 | 91.3 |
| >= 3 aircraft (89) | before | 0.960 | 0.696 | 0.807 | 1.034 | 29.2 | 37.1 |
| >= 3 aircraft (89) | after | 0.961 | 0.706 | 0.814 | 0.933 | 25.8 | 42.7 |

Paired bootstrap over photos (10,000 resamples), after minus before:

| Photos | n | ΔMAE [95% CI] | P(after better, MAE) | Δrecall [95% CI] | P(after better, recall) |
|---|---|---|---|---|---|
| All test photos | 2063 | -0.024 [-0.038, -0.010] | 1.000 | +0.025 [+0.015, +0.035] | 1.000 |
| Photos with >= 3 aircraft | 89 | -0.101 [-0.281, +0.079] | 0.856 | +0.010 [-0.039, +0.059] | 0.634 |
