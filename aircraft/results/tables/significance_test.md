Paired bootstrap over the 70 DOTA test scenes (10,000 resamples). Differences are model minus reference; negative count-MAE and positive F1 differences favour the model. **Bold**: the 95% interval excludes 0.

| Model | Reference | Δ count MAE [95% CI] | P(lower MAE) | Δ F1 [95% CI] | P(higher F1) | F1 matched with |
|---|---|---|---|---|---|---|
| B0 HBB | B1 OBB | -0.11 [-0.90, +0.93] | 63.0% | -0.0057 [-0.0144, +0.0053] | 18.4% | horizontal boxes |
| P1 OBB+MRC/GIAM | B1 OBB | -0.30 [-0.87, +0.14] | 88.0% | -0.0019 [-0.0071, +0.0016] | 15.9% | oriented boxes |
| P2 OBB+P2 | B1 OBB | **-0.51 [-1.06, -0.09]** | 99.2% | +0.0016 [-0.0016, +0.0064] | 82.4% | oriented boxes |
| P3 OBB+P2+MRC/GIAM | B1 OBB | **-0.40 [-0.86, -0.01]** | 98.0% | -0.0036 [-0.0105, +0.0020] | 10.8% | oriented boxes |
| P3 OBB+P2+MRC/GIAM | P2 OBB+P2 | +0.11 [-0.07, +0.31] | 10.1% | **-0.0052 [-0.0143, -0.0003]** | 1.4% | oriented boxes |
| E0 nano OBB | B1 OBB | +0.30 [-0.19, +0.76] | 9.6% | **-0.0086 [-0.0173, -0.0031]** | 0.0% | oriented boxes |
| B1 + flip TTA | B1 OBB | **-0.44 [-0.89, -0.09]** | 99.5% | +0.0021 [-0.0022, +0.0060] | 84.8% | oriented boxes |
| P2 OBB+P2 | B0 HBB | -0.40 [-1.29, +0.19] | 84.0% | +0.0073 [-0.0023, +0.0152] | 92.5% | horizontal boxes |
