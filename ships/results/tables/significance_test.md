Paired bootstrap over the 108 test scenes (10,000 resamples). Differences are model minus reference; negative ship-count-MAE and positive ship-F1 differences favour the model. **Bold**: the 95% interval excludes 0.

| Model | Reference | Δ ship count MAE [95% CI] | P(lower MAE) | Δ ship F1 [95% CI] | P(higher F1) | F1 matched with |
|---|---|---|---|---|---|---|
| E0 YOLO26n OBB | B1 YOLO26s OBB | **+1.57 [+0.56, +2.70]** | 0.1% | **-0.0106 [-0.0191, -0.0054]** | 0.0% | oriented boxes |
| F1 = B1 + land negatives | B1 YOLO26s OBB | -0.15 [-0.99, +0.66] | 61.9% | -0.0022 [-0.0083, +0.0019] | 15.3% | oriented boxes |
