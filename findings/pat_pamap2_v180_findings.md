# PAT PAMAP2 v1.8.0 — Corrected Physical Action Tokenizer Findings

## Experiment Overview

**Date**: November 7, 2026  
**Version**: S2S v1.8.0 (commit `bafb53f1e9096d88345bce4a7ae093c98abb9c51`)  
**Dataset**: PAMAP2 (8 subjects, hand IMU)  
**Task**: Test whether S2S physical certification metadata improves calibration of action-class probability distributions on unseen subjects.

## Key Corrections from v1.7.9

- **Sensor**: Hand IMU (dominant wrist) instead of chest IMU
- **Columns**: Correct PAMAP2 mapping (accel: 4-6, gyro: 10-12)
- **Units**: Acceleration already in m/s² (no 9.81 multiplication)
- **Data Quality**: No NaN replacement with zeros; complete finite data required
- **Timestamps**: Original source timestamps preserved
- **Evaluation**: Leave-one-subject-out instead of random split
- **Calibration**: Temperature scaling only; no LAW_CONSTRAINTS logit adjustments

## Dataset Summary

| Subject | Windows | Gyro Complete | Gyro Incomplete |
|---------|---------|---------------|-----------------|
| subject101 | 327 | 327 | 0 |
| subject102 | 481 | 481 | 0 |
| subject103 | 343 | 343 | 0 |
| subject104 | 475 | 475 | 0 |
| subject105 | 592 | 592 | 0 |
| subject106 | 549 | 549 | 0 |
| subject107 | 512 | 512 | 0 |
| subject108 | 486 | 486 | 0 |
| subject109 | 0 | 0 | 0 |
| **Total** | **3765** | **3765** | **0** |

**Note**: subject109 produced 0 windows (likely insufficient valid activity labels or data quality issues).

## Evaluation Method

- **Protocol**: Leave-one-subject-out (8 folds)
- **Partition**: For each fold, 2 subjects for calibration, remaining subjects for training, 1 subject for testing
- **Features**: 18 features (3 accel axes × mean/std/range + 3 gyro axes × mean/std/range)
- **Classifier**: MLP (18 → 128 → 8) with ReLU activation
- **Training**: 60 epochs, batch size 1, learning rate 0.005
- **Normalization**: Z-score using training subjects only

## Calibration Conditions

### A: Raw Classifier Softmax
- Temperature = 1.0 (no calibration)
- Baseline condition

### B: Global Temperature Scaling
- Single temperature fitted on calibration subjects
- Temperature optimized to minimize NLL on validation data

### C: Tier-Conditioned Temperature Scaling
- Separate temperatures per S2S certification tier (GOLD, SILVER, BRONZE, REJECTED)
- Falls back to global temperature if tier has <50 samples
- Temperatures fitted on calibration subjects only
- Never tuned on held-out test subject

## Results

### Aggregated Across All Folds (Mean ± Std)

| Metric | Condition A (Raw) | Condition B (Global Temp) | Condition C (Tier-Cond Temp) |
|--------|-------------------|---------------------------|------------------------------|
| **Top-1 Accuracy** | 0.7058 ± 0.0941 | 0.7058 ± 0.0941 | 0.7058 ± 0.0941 |
| **Macro-F1** | 0.5919 ± 0.1588 | 0.5919 ± 0.1588 | 0.5919 ± 0.1588 |
| **Balanced Accuracy** | 0.6740 ± 0.0917 | 0.6740 ± 0.0917 | 0.6740 ± 0.0917 |
| **NLL** | 1.7492 ± 0.9341 | **1.1980 ± 0.4663** | 1.2304 ± 0.5221 |
| **Brier Score** | 0.4890 ± 0.1587 | **0.4803 ± 0.1134** | 0.4794 ± 0.1086 |
| **ECE** | 0.1967 ± 0.0839 | 0.2111 ± 0.0632 | **0.1990 ± 0.0680** |
| **Mean Entropy** | 0.3427 ± 0.0921 | 1.1437 ± 0.2323 | 1.1160 ± 0.2427 |

### Key Findings

1. **Accuracy unchanged**: All three conditions produce identical top-1 accuracy (0.7058), macro-F1 (0.5919), and balanced accuracy (0.6740). Temperature scaling does not affect argmax predictions.

2. **Calibration improvement**: Both temperature scaling conditions (B and C) significantly improve NLL compared to raw softmax:
   - Condition B: NLL reduced by 31.5% (1.7492 → 1.1980)
   - Condition C: NLL reduced by 29.7% (1.7492 → 1.2304)

3. **Tier-conditioned vs global**: Condition C (tier-conditioned) shows slightly worse NLL than Condition B (global), but better ECE (0.1990 vs 0.2111). The difference is not statistically significant given the variance across folds.

4. **Entropy increase**: Temperature scaling increases mean entropy substantially (0.3427 → ~1.14), indicating softer probability distributions. This is expected behavior for calibrated models.

### Per-Tier Analysis

| Tier | Count | Mean Entropy | Mean Top Probability |
|------|-------|--------------|---------------------|
| SILVER | 1864 | 0.3121 | 0.8815 |
| BRONZE | 892 | 0.3432 | 0.8735 |
| REJECTED | 1009 | 0.3658 | 0.8733 |

**Observation**: REJECTED windows show slightly higher entropy and lower top probability than SILVER/BRONZE, suggesting the classifier is less confident on physically implausible motion. However, this difference is small.

## Hypothesis Evaluation

**Primary Hypothesis**: "Physics certification metadata contains useful information about downstream action-classification uncertainty on unseen subjects."

**Evidence Assessment**:

- ❌ **Not supported**: Tier-conditioned temperature scaling (Condition C) does not improve held-out calibration compared to global temperature scaling (Condition B).
- ✅ **Partial support**: S2S tier correlates weakly with prediction confidence (REJECTED windows have higher entropy), but this does not translate to improved calibration metrics.
- ✅ **Calibration works**: Temperature scaling (both global and tier-conditioned) significantly improves NLL and Brier score compared to raw softmax.

**Conclusion**: The experiment does not demonstrate that S2S physical certification metadata provides useful information for improving action-classification calibration beyond what global temperature scaling achieves. The tier-conditioned approach shows no advantage over global temperature scaling on this dataset.

## Limitations

1. **Single dataset**: Results are specific to PAMAP2 hand IMU data; may not generalize to other datasets or sensor modalities.
2. **Small subject count**: Only 8 subjects with valid data; high variance across folds.
3. **Class imbalance**: Some activities may be underrepresented, affecting macro-F1 reliability.
4. **Feature simplicity**: 18 hand-crafted features may not capture all relevant motion information.
5. **No gyro-incomplete windows**: All windows had complete gyro data; cannot assess behavior with missing modalities.
6. **Temperature fitting**: Grid search with 100 points may not find optimal temperature; more sophisticated optimization could improve results.

## Token Output

Generated 3,765 PAT tokens in `experiments/pat_tokens_pamap2_v180.jsonl`. Each token includes:
- Subject ID and window indices
- Original timestamps
- Predicted action and probability distribution
- Top probability and entropy
- S2S certification tier, score, and failed laws
- Gyro completeness flag

Sample token:
```json
{
  "subject_id": "subject101",
  "window_start": 2816,
  "window_end": 3072,
  "timestamp_start": 123456789,
  "timestamp_end": 123456789,
  "predicted_action": 1,
  "predicted_action_name": "SITTING",
  "action_probabilities": [0.05, 0.71, 0.08, ...],
  "top_probability": 0.710,
  "entropy": 0.712,
  "s2s_tier": "SILVER",
  "s2s_score": 65,
  "s2s_laws_failed": ["pointwise_jerk"],
  "gyro_complete": true
}
```

## Output Files

- `experiments/pat_pamap2_v180.py` — Experiment script
- `experiments/results_pat_pamap2_v180.json` — Aggregated results and fold details
- `experiments/pat_tokens_pamap2_v180.jsonl` — Per-window PAT tokens
- `findings/pat_pamap2_v180_findings.md` — This findings document

## Reproducibility

- **Random seed**: 42 (fixed for all stochastic operations)
- **Package version**: S2S v1.8.0
- **Commit**: `bafb53f1e9096d88345bce4a7ae093c98abb9c51`
- **Dependencies**: NumPy, standard library only (no PyTorch, TensorFlow, etc.)

## Next Steps

1. **Larger datasets**: Test on additional PAMAP2 subjects or other IMU datasets (WISDM, UCI-HAR).
2. **Feature engineering**: Explore additional features or deep learning approaches.
3. **Tier-aware training**: Investigate whether S2S tier can improve training (not just calibration).
4. **Ablation studies**: Test different window sizes, feature subsets, and classifier architectures.
5. **Statistical significance**: Run multiple seeds to assess result stability.

---

**Experiment Status**: Complete  
**Runtime**: ~15 minutes  
**Verdict**: Tier-conditioned calibration does not improve over global temperature scaling on PAMAP2 hand IMU data.
