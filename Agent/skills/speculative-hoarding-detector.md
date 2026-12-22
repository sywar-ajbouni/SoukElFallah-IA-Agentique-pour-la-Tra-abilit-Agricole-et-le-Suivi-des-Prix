---
name: SpeculativeHoardingDetectorSkill
description: Flag hoarding when a price spike (>=20 %) coincides with low stock (<35 %), a weight drop (<=-10 %) or an IsolationForest/z-score outlier.
---
# SpeculativeHoardingDetectorSkill
- Class: `SpeculativeHoardingDetectorSkill().execute(stock_level_pct, storage_temp_c, dispatch_rate, weight_change_pct, current_price, reference_price, prior_stock_values)`.
- Uses the shared model of `backend/tunisovereign_core/ml_anomaly.py` (trained once on synthetic normal behaviour).
- Output: ML scores, `price_spike_pct`, `hoarding_risk`, `severity` (LOW/MEDIUM/CRITICAL).
- Baseline is synthetic, not field-trained. Tests: `SpeculativeHoardingDetectorSkillTests`.
