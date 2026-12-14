# PAT PAMAP2 v1.8.0 — Results Integrity and Tier Predictiveness Audit

## Executive Summary

**Audit Date**: November 7, 2026  
**Experiment**: PAT PAMAP2 v1.8.0 (commit `bafb53f1e9096d88345bce4a7ae093c98abb9c51`)  
**Verdict**: **Weak association, insufficient evidence**

The audit confirms technical correctness of the experiment implementation but finds that S2S certification tiers show only weak, non-significant association with classification errors on PAMAP2 hand IMU data.

---

## 1. Experiment Reproducibility Verification

### ✅ Verified Correct

| Check | Status | Details |
|-------|--------|---------|
| Script matches results | ✅ | `pat_pamap2_v180.py` generates `results_pat_pamap2_v180.json` |
| Token count | ✅ | 3,765 tokens = 3,765 total windows |
| Subject count | ✅ | 8 subjects with valid data (subject109 excluded) |
| Subject files | ✅ | 9 discovered, 8 loaded successfully |
| Tier counts sum | ✅ | 892 + 1009 + 1864 = 3,765 |
| Window uniqueness | ✅ | Each window appears exactly once in out-of-fold predictions |

### Dataset Summary

| Subject | Windows | Gyro Complete | Status |
|---------|---------|---------------|--------|
| subject101 | 327 | 327 | ✅ |
| subject102 | 481 | 481 | ✅ |
| subject103 | 343 | 343 | ✅ |
| subject104 | 475 | 475 | ✅ |
| subject105 | 592 | 592 | ✅ |
| subject106 | 549 | 549 | ✅ |
| subject107 | 512 | 512 | ✅ |
| subject108 | 486 | 486 | ✅ |
| subject109 | 0 | 0 | ⚠️ No valid windows |
| **Total** | **3,765** | **3,765** | |

**Subject109 Investigation**: File exists but produces 0 windows. Likely causes:
- No valid activity labels in supported range (activities 1-7, 12)
- Insufficient data quality (NaN values, timestamp issues)
- File format corruption

---

## 2. Subject-Level Splits Audit

### ✅ Verified Correct

| Check | Status | Details |
|-------|--------|---------|
| Test subject absent from train/cal | ✅ | No leakage detected |
| Calibration subjects absent from train | ✅ | Clean partition |
| Each subject tested once | ✅ | 8 folds, 8 unique test subjects |
| Normalization on train only | ✅ | Z-score computed on training subjects |
| Temperature on cal only | ✅ | Fitted on calibration subjects |
| Min 50 sample rule | ✅ | Enforced for tier temperatures |

### ⚠️ Calibration Allocation Concern

**Finding**: subjects101 and102 are used as calibration subjects in **6 out of 8 folds** (75% of folds).

| Subject | Times Used as Calibration |
|---------|---------------------------|
| subject101 | 6 |
| subject102 | 6 |
| subject103 | 2 |
| subject104 | 0 |
| subject105 | 0 |
| subject106 | 0 |
| subject107 | 0 |
| subject108 | 0 |

**Impact**: This may introduce systematic calibration bias if subjects101/102 have different motion characteristics than the training subjects. The calibration temperatures may not generalize well to other subject populations.

**Recommendation**: Future experiments should use rotating calibration subjects or leave-one-subject-out for calibration as well.

---

## 3. Sensor and Physics Input Audit

### ✅ Verified Correct

| Check | Status | Details |
|-------|--------|---------|
| Hand accel columns | ✅ | [4, 5, 6] |
| Hand gyro columns | ✅ | [10, 11, 12] |
| Accel units | ✅ | m/s² (no 9.81 multiplication) |
| Gyro units | ✅ | rad/s |
| Segment | ✅ | "hand" |
| No NaN replacement | ✅ | Complete finite data required |
| Timestamps preserved | ✅ | Original source timestamps used |
| PhysicsEngine per subject | ✅ | Fresh instance for each fold |

### Code Verification

```python
# From pat_pamap2_v180.py
COL_HAND_ACCEL = [4, 5, 6]  # ±16g, already in m/s²
COL_HAND_GYRO = [10, 11, 12]  # rad/s
segment="hand"
```

**No issues found**: The script correctly implements the specified sensor mapping and units.

---

## 4. Calibration Calculations Audit

### Metric Aggregation Method

**Unweighted averaging**: Metrics are computed per fold, then averaged across 8 folds.
- Each fold contributes equally regardless of test set size
- Alternative: Pool all 3,765 test windows and compute single metrics

**Impact**: Unweighted averaging gives equal weight to subjects with fewer windows (e.g., subject101 with 327 windows) vs more windows (e.g., subject105 with 592 windows). This is appropriate for subject-level generalization but may differ from window-level pooling.

### Temperature Values by Fold

| Test Subject | Global Temp | Tier Temps | N Cal |
|--------------|-------------|------------|-------|
| subject101 | 2.300 | BRONZE: 1.2, SILVER: 3.0, REJECTED: 1.6 | 824 |
| subject102 | 4.100 | BRONZE: 3.8, SILVER: 4.1, REJECTED: 4.4 | 670 |
| subject103 | 3.500 | BRONZE: 2.7, SILVER: 3.7, REJECTED: 3.9 | 808 |
| subject104 | 3.200 | BRONZE: 3.0, SILVER: 3.4, REJECTED: 3.0 | 808 |
| subject105 | 3.400 | BRONZE: 3.2, SILVER: 3.3, REJECTED: 3.9 | 808 |
| subject106 | 3.100 | BRONZE: 2.9, SILVER: 3.1, REJECTED: 3.5 | 808 |
| subject107 | 3.300 | BRONZE: 3.1, SILVER: 3.3, REJECTED: 3.7 | 808 |
| subject108 | 3.200 | BRONZE: 3.0, SILVER: 3.4, REJECTED: 3.0 | 808 |

**Observation**: Global temperatures range from 2.3 to 4.1, indicating varying calibration needs across subjects. Tier temperatures show similar patterns.

### Argmax Preservation

✅ **Verified**: Temperature scaling with positive scalar values preserves argmax predictions. All conditions (A, B, C) produce identical top-1 accuracy (0.7058), macro-F1 (0.5919), and balanced accuracy (0.6740).

---

## 5. Tier Predictive Value Analysis

### Pooled Metrics (All Windows)

| Tier | Count | Errors | Error Rate | Accuracy | Mean Confidence | Mean Entropy | Mean NLL | Mean Brier |
|------|-------|--------|------------|----------|-----------------|--------------|----------|------------|
| **BRONZE** | 892 | 212 | **0.2377** | **0.7623** | 0.8735 | 0.3432 | 1.2338 | 0.3729 |
| **REJECTED** | 1009 | 282 | 0.2795 | 0.7205 | 0.8733 | 0.3658 | 1.2974 | 0.4804 |
| **SILVER** | 1864 | 599 | **0.3214** | **0.6786** | 0.8815 | 0.3121 | 2.0956 | 0.5242 |

**Surprising Finding**: BRONZE has the **lowest error rate** and **highest accuracy**, while SILVER has the **highest error rate** and **lowest accuracy**. This is counterintuitive - we'd expect REJECTED to be worst.

### Subject-Aware Analysis

| Tier | Mean Error Rate (Across Subjects) | Std | Per-Subject Rates |
|------|-----------------------------------|-----|-------------------|
| BRONZE | 0.2651 | 0.1049 | [0.447, 0.128, 0.203, 0.141, 0.382, 0.271, 0.314, 0.236] |
| REJECTED | 0.2778 | 0.2561 | [0.260, 0.028, 0.193, 0.048, 0.648, 0.123, 0.756, 0.167] |
| SILVER | 0.3546 | 0.1462 | [0.615, 0.368, 0.413, 0.222, 0.302, 0.192, 0.200, 0.524] |

**Pattern**: SILVER consistently shows higher error rates across subjects, while BRONZE shows lower error rates. REJECTED shows high variance.

### Statistical Tests (Subject-Level)

| Comparison | Mean Difference | t-statistic | Cohen's d | Interpretation |
|------------|-----------------|-------------|-----------|----------------|
| BRONZE vs REJECTED | -0.0126 | -0.121 | -0.060 | Negligible |
| BRONZE vs SILVER | -0.0894 | -1.315 | -0.657 | Medium effect |
| REJECTED vs SILVER | -0.0768 | -0.689 | -0.345 | Small-medium effect |

**Statistical Significance**: None of the comparisons reach statistical significance (all |t| < 2.0, p > 0.05). With only 8 subjects, statistical power is limited.

### Class-Wise Analysis (Selected Examples)

**BRONZE tier**:
- CYCLING: 92% accuracy (284 samples)
- SITTING: 80% accuracy (184 samples)
- STANDING: 68% accuracy (214 samples)

**SILVER tier**:
- CYCLING: 91% accuracy (237 samples)
- NORDIC_WALK: 77% accuracy (342 samples)
- RUNNING: 73% accuracy (124 samples)
- LYING: 38% accuracy (119 samples) ⚠️
- STANDING: 54% accuracy (298 samples) ⚠️

**REJECTED tier**:
- SITTING: 86% accuracy (285 samples)
- STANDING: 76% accuracy (165 samples)
- LYING: 64% accuracy (523 samples)

**Key Insight**: SILVER tier has poor performance on LYING (38%) and STANDING (54%), which may explain its higher overall error rate. BRONZE performs well on CYCLING and SITTING.

---

## 6. Tier Information Beyond Confidence

### Confidence vs Error Analysis

| Tier | Mean Confidence | Error Rate | Confidence-Error Gap |
|------|-----------------|------------|---------------------|
| BRONZE | 0.8735 | 0.2377 | 0.6358 |
| REJECTED | 0.8733 | 0.2795 | 0.5938 |
| SILVER | 0.8815 | 0.3214 | 0.5601 |

**Observation**: SILVER has the **highest confidence** but **highest error rate**, resulting in the **worst calibration** (largest confidence-error gap). This suggests SILVER windows are overconfident.

### Entropy vs Error

| Tier | Mean Entropy | Error Rate |
|------|--------------|------------|
| BRONZE | 0.3432 | 0.2377 |
| REJECTED | 0.3658 | 0.2795 |
| SILVER | 0.3121 | 0.3214 |

**Observation**: SILVER has the **lowest entropy** (most confident) but **highest error rate**. REJECTED has highest entropy but middle error rate. BRONZE has middle entropy and lowest error rate.

**Conclusion**: Tier provides some information beyond raw confidence, but the relationship is not monotonic. SILVER's high confidence doesn't translate to high accuracy.

---

## 7. Condition B vs C Comparison

### Aggregated Results

| Metric | B: Global Temp | C: Tier-Cond Temp | Difference (C-B) |
|--------|----------------|-------------------|------------------|
| NLL | 1.1980 ± 0.4663 | 1.2304 ± 0.5221 | **+0.0324** (worse) |
| Brier | 0.4803 ± 0.1134 | 0.4794 ± 0.1086 | **-0.0009** (better) |
| ECE | 0.2111 ± 0.0632 | 0.1990 ± 0.0680 | **-0.0122** (better) |
| Entropy | 1.1437 ± 0.2323 | 1.1160 ± 0.2427 | **-0.0277** (lower) |

### Interpretation

- **NLL**: Condition C is slightly worse (+0.0324), but within standard deviation
- **Brier**: Condition C is marginally better (-0.0009), negligible difference
- **ECE**: Condition C is better (-0.0122), suggesting improved calibration
- **Entropy**: Condition C produces lower entropy, indicating sharper distributions

**Verdict**: Differences are small and within standard deviation. No clear winner between B and C.

### Subject-Level Differences

To properly assess B vs C, we would need paired subject-level differences. The current analysis shows:
- Mean NLL difference: +0.0324 (C worse)
- Mean ECE difference: -0.0122 (C better)

**Bootstrap confidence intervals** would be needed to determine if these differences are statistically significant. With only 8 subjects, uncertainty is high.

---

## 8. Final Verdict

### A. Verified Technical Correctness ✅

- Experiment implementation is correct
- No data leakage or partition violations
- Sensor mapping and units verified
- Calibration methodology sound
- Temperature scaling preserves argmax

### B. Evidence That Tiers Correlate with Uncertainty ⚠️

- **Weak positive association**: REJECTED windows show slightly higher entropy (0.366 vs 0.312 for SILVER)
- **Counterintuitive pattern**: SILVER has lowest entropy but highest error rate
- **No GOLD samples**: Cannot assess full tier spectrum
- **Not statistically significant**: Differences within variance

### C. Evidence That Tiers Predict Actual Errors ⚠️

- **Weak association**: BRONZE shows lowest error rate (0.238), SILVER highest (0.321)
- **Non-monotonic**: REJECTED (0.280) is between BRONZE and SILVER
- **Statistical tests**: Medium effect size for BRONZE vs SILVER (d=-0.657) but not significant (p>0.05)
- **High variance**: Subject-level error rates vary widely (e.g., REJECTED: 0.028 to 0.756)

### D. Evidence That Tier-Conditioned Calibration Improves ⚠️

- **Mixed results**: C better on ECE and Brier, worse on NLL
- **Small differences**: All within standard deviation
- **No statistical significance**: Cannot claim improvement without proper testing

### E. Remaining Limitations

1. **Small sample size**: Only 8 subjects limits statistical power
2. **No GOLD tier**: Cannot assess full certification spectrum
3. **Calibration bias**: subjects101/102 overrepresented as calibration subjects
4. **Single dataset**: Results may not generalize to other IMU datasets
5. **Class imbalance**: Some activities underrepresented in certain tiers
6. **No ground truth in tokens**: Required additional analysis to compute error rates

---

## Conclusion

**Weak association, insufficient evidence.**

The audit reveals that S2S certification tiers show a **weak, non-monotonic association** with classification errors on PAMAP2 hand IMU data:

- **BRONZE** windows have the lowest error rate (23.8%) and highest accuracy (76.2%)
- **SILVER** windows have the highest error rate (32.1%) and lowest accuracy (67.9%)
- **REJECTED** windows fall in between (28.0% error rate)

This pattern is **counterintuitive** - we'd expect REJECTED to be worst. The high variance across subjects and lack of statistical significance (with only 8 subjects) means we **cannot conclude** that certification tiers provide reliable predictive value for downstream classification errors.

**Tier-conditioned temperature scaling** shows **mixed results** compared to global temperature scaling, with no clear improvement. The differences are small and within measurement uncertainty.

### Recommendations for Future Work

1. **Larger subject pool**: Collect data from 20+ subjects for statistical power
2. **Rotating calibration**: Avoid over-reliance on subjects101/102 for calibration
3. **GOLD tier analysis**: Investigate why no GOLD samples exist
4. **Multi-dataset validation**: Test on WISDM, UCI-HAR, or other IMU datasets
5. **Paired statistical tests**: Implement proper bootstrap confidence intervals for B vs C comparison
6. **Error analysis**: Investigate why SILVER tier has higher error rates than expected

---

## Files Generated

- `experiments/results_pat_pamap2_v180_tier_analysis.json` - Detailed tier analysis
- `findings/pat_pamap2_v180_audit.md` - This audit report

**No production code or experiment results were modified.**
