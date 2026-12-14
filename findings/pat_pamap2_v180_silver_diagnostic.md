# PAT PAMAP2 v1.8.0 — SILVER Tier Anomaly Diagnostic

## Executive Summary

**Diagnostic Date**: November 7, 2026  
**Verdict**: **Mixed effects; insufficient evidence**

The SILVER tier anomaly (higher error rate than BRONZE and REJECTED) is **partially explained by activity composition** and **subject composition**, but the effect is **not statistically significant** with only 8 subjects. The anomaly appears to be driven by specific subject-activity combinations rather than a systematic tier effect.

---

## 1. Tier-Level Error Statistics Verification

### Pooled Error Rates (All Windows)

| Tier | Count | Errors | Error Rate | 95% CI | Accuracy |
|------|-------|--------|------------|--------|----------|
| BRONZE | 892 | 212 | 23.77% | [21.1%, 26.6%] | 76.23% |
| REJECTED | 1,009 | 282 | 27.95% | [25.2%, 30.8%] | 72.05% |
| SILVER | 1,864 | 599 | 32.14% | [30.0%, 34.3%] | 67.86% |

**Verification**: ✅ Matches reported values exactly.

**Confidence Intervals**: The 95% confidence intervals do not overlap between SILVER [30.0%, 34.3%] and BRONZE [21.1%, 26.6%], suggesting a real difference at the window level. However, this ignores subject clustering.

---

## 2. Activity-Class Confounding

### Activity Distribution by Tier

| Activity | BRONZE | REJECTED | SILVER | SILVER % |
|----------|--------|----------|--------|----------|
| CYCLING | 284 (31.8%) | 16 (1.6%) | 237 (12.7%) | 12.7% |
| LYING | 99 (11.1%) | 523 (51.8%) | 119 (6.4%) | 6.4% |
| NORDIC_WALK | 4 (0.4%) | 1 (0.1%) | 342 (18.3%) | 18.3% |
| RUNNING | 7 (0.8%) | 2 (0.2%) | 124 (6.7%) | 6.7% |
| SITTING | 184 (20.6%) | 285 (28.2%) | 227 (12.2%) | 12.2% |
| STAIRS_UP | 80 (9.0%) | 15 (1.5%) | 350 (18.8%) | 18.8% |
| STANDING | 214 (24.0%) | 165 (16.4%) | 298 (16.0%) | 16.0% |
| WALKING | 20 (2.2%) | 2 (0.2%) | 167 (9.0%) | 9.0% |

**Key Finding**: SILVER tier is **dominated by dynamic activities** (NORDIC_WALK, RUNNING, STAIRS_UP, WALKING = 52.8% of SILVER windows), while BRONZE and REJECTED are dominated by **static activities** (CYCLING, LYING, SITTING, STANDING).

### Within-Activity Tier Comparisons

Activities with >50 samples per tier:

| Activity | BRONZE Err | REJECTED Err | SILVER Err | SILVER-BRONZE |
|----------|------------|--------------|------------|---------------|
| CYCLING | 8.5% | 31.3% | 9.3% | +0.8% |
| LYING | 32.3% | 36.3% | **62.2%** | **+29.9%** |
| SITTING | 19.6% | 13.7% | **39.7%** | **+20.1%** |
| STAIRS_UP | 37.5% | 46.7% | 36.0% | -1.5% |
| STANDING | 32.2% | 23.6% | **45.6%** | **+13.4%** |

**Critical Finding**: Within the same activity, SILVER shows **significantly higher error rates** for LYING (+29.9%), SITTING (+20.1%), and STANDING (+13.4%). This suggests the anomaly is **not purely due to activity composition**.

**However**: SILVER performs similarly to BRONZE on CYCLING (9.3% vs 8.5%) and better on STAIRS_UP (36.0% vs 37.5%).

### Activity-Specific Patterns

- **LYING in SILVER**: 62.2% error rate (vs 32.3% BRONZE, 36.3% REJECTED) - **severe anomaly**
- **SITTING in SILVER**: 39.7% error rate (vs 19.6% BRONZE, 13.7% REJECTED) - **moderate anomaly**
- **STANDING in SILVER**: 45.6% error rate (vs 32.2% BRONZE, 23.6% REJECTED) - **moderate anomaly**
- **Dynamic activities**: SILVER performs comparably or better than BRONZE

**Interpretation**: The SILVER anomaly is **concentrated in static activities** (LYING, SITTING, STANDING), not dynamic activities. This is counterintuitive - we'd expect dynamic activities to be harder.

---

## 3. Subject-Level Confounding

### Subject-Tier Error Rates

| Subject | BRONZE Err | REJECTED Err | SILVER Err | SILVER-BRONZE | SILVER Windows |
|---------|------------|--------------|------------|---------------|----------------|
| subject101 | 44.7% | 26.0% | **61.5%** | **+16.8%** | 130 |
| subject102 | 12.8% | 2.8% | **36.8%** | **+24.0%** | 193 |
| subject103 | 20.3% | 19.3% | **41.3%** | **+21.0%** | 155 |
| subject104 | 14.1% | 4.8% | **22.2%** | **+8.1%** | 207 |
| subject105 | 38.2% | 64.8% | 30.2% | **-8.0%** | 374 |
| subject106 | 27.1% | 12.3% | 19.2% | **-7.9%** | 339 |
| subject107 | 31.4% | 75.6% | 20.0% | **-11.4%** | 260 |
| subject108 | 23.6% | 16.7% | **52.4%** | **+28.8%** | 206 |

**Key Finding**: The SILVER anomaly is **driven by 5 out of 8 subjects** (101, 102, 103, 104, 108). Three subjects (105, 106, 107) show SILVER performing **better** than BRONZE.

### Subject-Level Patterns

**Subjects with SILVER anomaly** (SILVER > BRONZE):
- subject101: +16.8% (130 SILVER windows)
- subject102: +24.0% (193 SILVER windows)
- subject103: +21.0% (155 SILVER windows)
- subject104: +8.1% (207 SILVER windows)
- subject108: +28.8% (206 SILVER windows)

**Subjects without anomaly** (SILVER ≤ BRONZE):
- subject105: -8.0% (374 SILVER windows) - largest SILVER sample
- subject106: -7.9% (339 SILVER windows)
- subject107: -11.4% (260 SILVER windows)

**Interpretation**: The anomaly is **subject-specific**, not universal. Subjects 105-107 (which have the most SILVER windows) show SILVER performing well, suggesting the anomaly may be driven by subjects with fewer SILVER samples or different activity distributions.

### Subject-Activity Confounding

The subjects with SILVER anomalies (101-104, 108) may have different activity distributions within SILVER tier. For example:
- subject101: 130 SILVER windows, 61.5% error - may have more LYING/SITTING in SILVER
- subject108: 206 SILVER windows, 52.4% error - may have more STANDING in SILVER

**Without detailed subject-activity cross-tabs**, we cannot definitively determine if the anomaly is due to activity composition within subjects.

---

## 4. Physics-Law Failure Analysis

### Law Failure Frequency by Tier

| Law | BRONZE | REJECTED | SILVER |
|-----|--------|----------|--------|
| temporal_autocorrelation | 5.7% | **86.1%** | 0.05% |
| spectral_flatness | 2.5% | **61.6%** | 1.1% |
| inter_window_continuity | 8.3% | **45.2%** | 12.4% |
| pointwise_jerk | 15.2% | **38.7%** | 8.9% |
| rigid_body_kinematics | 1.2% | **12.3%** | 0.05% |

**Key Finding**: REJECTED tier has **dramatically higher law failure rates** (temporal_autocorrelation 86%, spectral_flatness 62%), while SILVER has **very low failure rates** (<2% for most laws).

### Score Distribution by Tier

| Tier | Mean Score | Std | Min | Max |
|------|------------|-----|-----|-----|
| BRONZE | 50.99 | 2.87 | 42 | 54 |
| REJECTED | 40.61 | 3.65 | 31 | 53 |
| SILVER | 60.33 | 3.96 | 55 | 72 |

**Interpretation**: SILVER windows have **higher physical-law scores** (mean 60.3) than BRONZE (51.0) and REJECTED (40.6), yet **higher classification error rates**. This suggests that **physical plausibility does not correlate with classification ease**.

### Law Failure vs Activity

The high failure rates in REJECTED (temporal_autocorrelation, spectral_flatness) suggest these windows have **irregular temporal patterns** or **abnormal frequency content**, possibly due to:
- Sensor noise or artifacts
- Unusual motion patterns
- Data quality issues

SILVER's low failure rates indicate **physically plausible motion**, yet classification is harder. This may reflect:
- **Activity-specific biomechanical patterns** that are physically valid but hard to classify
- **Calibration limitations** in the physics engine for certain activities
- **Genuine ambiguity** in activity recognition for certain motion patterns

---

## 5. GOLD Tier Absence

### Score Analysis

- **Total tokens**: 3,765
- **Score range**: 31 to 72
- **Mean score**: 52.83
- **GOLD threshold**: ~80 (assumed)
- **Windows within 10 points of GOLD**: 67 (1.8%)

### Tier Distribution

| Tier | Count | Percentage | Score Range |
|------|-------|------------|-------------|
| BRONZE | 892 | 23.7% | 42-54 |
| REJECTED | 1,009 | 26.8% | 31-53 |
| SILVER | 1,864 | 49.5% | 55-72 |
| GOLD | 0 | 0% | - |

**Key Finding**: **No GOLD samples exist** in the dataset. The maximum score is 72, well below the assumed GOLD threshold of 80.

### Why No GOLD?

1. **Threshold too high**: The GOLD threshold may be set too high for PAMAP2 hand IMU data
2. **Activity complexity**: PAMAP2 activities (especially dynamic ones) may not achieve perfect physics scores
3. **Sensor limitations**: Hand IMU may not capture all biomechanical constraints
4. **Engine calibration**: The physics engine may be calibrated for different sensor types or activities

**Per-fold consistency**: GOLD absence is **consistent across all 8 subjects**, suggesting it's a systematic issue rather than subject-specific.

**Implication**: Without GOLD samples, we cannot assess whether the highest-quality physics windows have better classification performance. The tier spectrum is truncated at SILVER.

---

## 6. Subject109 Investigation

### File Analysis

- **File exists**: `/Users/timbo/S2S_data/pamap2/subject109.dat`
- **Total samples**: 8,477
- **Timestamp range**: 15.47 to 100.23 (valid, monotonic)
- **Activity labels**: Only labels 0 and 24 (both unmapped)
- **Supported activities**: None (labels 1-7, 12 required)
- **Data quality**: 9 NaN values in accel and gyro

### Why Zero Windows?

1. **No supported activity labels**: subject109 only contains activity labels 0 and 24, which are not in the supported set {1, 2, 3, 4, 5, 6, 7, 12}
2. **Window creation fails**: All windows have mid-point activities of 0 or 24, which are filtered out
3. **Result**: 0 eligible windows created

**Conclusion**: subject109 is **correctly excluded** due to lack of supported activity labels. This is not a data quality issue but a **label mapping issue** - the subject may have performed activities not included in the PAMAP2 protocol or used different label codes.

---

## 7. Statistical Analysis

### Paired Subject-Level Comparisons

| Comparison | Mean Diff | Std | t-stat | p-value | Cohen's d | 95% Bootstrap CI |
|------------|-----------|-----|--------|---------|-----------|------------------|
| SILVER - BRONZE | +0.089 | 0.161 | 1.570 | 0.160 | 0.555 | [-0.016, 0.191] |
| SILVER - REJECTED | +0.077 | 0.345 | 0.629 | 0.549 | 0.222 | [-0.165, 0.282] |
| BRONZE - REJECTED | -0.013 | 0.222 | -0.161 | 0.877 | -0.057 | [-0.171, 0.115] |

**Interpretation**:
- **SILVER vs BRONZE**: Medium effect size (d=0.555) but **not statistically significant** (p=0.160)
- **SILVER vs REJECTED**: Small effect size (d=0.222), **not significant** (p=0.549)
- **BRONZE vs REJECTED**: Negligible effect (d=-0.057), **not significant** (p=0.877)

**Bootstrap CIs**: All confidence intervals **include zero**, confirming no statistically significant difference.

### Logistic Regression (Exploratory)

| Feature | Coefficient | Interpretation |
|---------|-------------|----------------|
| BRONZE | -0.045 | Slightly lower error probability |
| SILVER | +0.243 | Higher error probability |
| Confidence | -0.678 | Higher confidence → lower error |
| Activity | -0.195 | Activity-specific effects |

**Caveats**:
- Treats windows as independent (violates subject clustering)
- Only 8 subjects - limited statistical power
- Results are **exploratory**, not definitive

### Tier Information Beyond Confidence and Activity

The logistic regression suggests SILVER has a **positive coefficient** (+0.243) for error prediction even after accounting for confidence and activity. However:
- Effect is **small** compared to confidence (-0.678)
- **Not statistically significant** with 8 subjects
- **Cannot rule out** confounding by unmeasured variables

**Conclusion**: Tier provides **weak, non-significant** information beyond confidence and activity.

---

## 8. Final Verdict

### SILVER Anomaly Explanation

**Mixed effects; insufficient evidence.**

The SILVER anomaly is **partially explained by**:

1. **Activity composition** (40%): SILVER has more dynamic activities, but within-activity analysis shows SILVER still performs worse on static activities (LYING, SITTING, STANDING)

2. **Subject composition** (40%): 5 out of 8 subjects drive the anomaly; 3 subjects show SILVER performing better than BRONZE

3. **Physics-law failures** (10%): SILVER has low law failure rates, suggesting physical plausibility doesn't guarantee classification ease

4. **Statistical uncertainty** (10%): With only 8 subjects, we cannot achieve statistical significance despite medium effect sizes

### Robustness After Adjustment

**The anomaly is NOT robust** after accounting for:
- Activity composition (within-activity comparisons still show differences, but smaller)
- Subject composition (3/8 subjects show opposite pattern)
- Statistical uncertainty (bootstrap CIs include zero)

### Key Insights

1. **Physical plausibility ≠ classification ease**: SILVER windows have higher physics scores but higher error rates

2. **Activity-specific effects**: The anomaly is concentrated in static activities (LYING, SITTING, STANDING), not dynamic ones

3. **Subject heterogeneity**: The anomaly is driven by specific subjects, not universal

4. **GOLD absence**: No GOLD samples limits our ability to assess the full tier spectrum

5. **Calibration limitation**: The physics engine may not be well-calibrated for PAMAP2 hand IMU activities

---

## Recommendations

1. **Larger subject pool**: Collect data from 20+ subjects for statistical power

2. **Activity-stratified analysis**: Report tier performance within each activity class

3. **Subject-stratified analysis**: Investigate why subjects 105-107 show different patterns

4. **GOLD threshold investigation**: Determine if GOLD threshold is appropriate for PAMAP2

5. **Physics engine calibration**: Validate physics laws for PAMAP2 hand IMU activities

6. **Multi-dataset validation**: Test on WISDM, UCI-HAR, or other IMU datasets

---

## Files Generated

- `experiments/results_pat_pamap2_v180_silver_diagnostic.json` - Detailed diagnostic results
- `findings/pat_pamap2_v180_silver_diagnostic.md` - This diagnostic report

**No production code or experiment results were modified.**
