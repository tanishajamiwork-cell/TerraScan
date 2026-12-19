Paired bootstrap over the 165 DOTA test scenes (10,000 resamples). Differences are model minus reference; negative car-count-MAE and positive car-F1 differences favour the model. **Bold**: the 95% interval excludes 0.

| Model | Reference | Δ car count MAE [95% CI] | P(lower MAE) | Δ car F1 [95% CI] | P(higher F1) | F1 matched with |
|---|---|---|---|---|---|---|
| B0 HBB | B1 OBB | +3.95 [-2.64, +13.14] | 16.9% | -0.0375 [-0.0882, +0.0141] | 10.2% | horizontal boxes |
| P2 OBB+P2 | B1 OBB | +4.52 [-0.36, +11.24] | 4.0% | -0.0243 [-0.0606, +0.0170] | 13.6% | oriented boxes |
| E0 nano OBB | B1 OBB | -2.64 [-7.82, +1.84] | 86.5% | +0.0149 [-0.0219, +0.0624] | 75.5% | oriented boxes |
| M1 medium OBB | B1 OBB | **-4.40 [-8.65, -1.11]** | 99.8% | **+0.0352 [+0.0054, +0.0666]** | 99.2% | oriented boxes |
| P2 OBB+P2 | B0 HBB | +0.57 [-4.88, +4.99] | 38.3% | +0.0128 [-0.0211, +0.0522] | 73.0% | horizontal boxes |
| B0 + flip TTA | B0 HBB | **-1.19 [-2.45, -0.14]** | 99.0% | **+0.0126 [+0.0059, +0.0194]** | 100.0% | horizontal boxes |
| B1 + flip TTA | B1 OBB | **-2.39 [-4.73, -0.54]** | 99.7% | **+0.0194 [+0.0044, +0.0335]** | 99.4% | oriented boxes |
| P2 + flip TTA | P2 OBB+P2 | **-4.24 [-7.52, -1.85]** | 100.0% | **+0.0303 [+0.0144, +0.0471]** | 100.0% | oriented boxes |
