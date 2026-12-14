# DROID Robot Demonstration Quality Pilot v0.1 — Findings

## Executive Summary

**Pilot Date**: November 8, 2026  
**Dataset**: DROID 100-episode subset (`~/droid_data/droid_100/1.0.0/`)  
**Episodes Analyzed**: 10 (of 31 available TFRecord files)  
**Status**: ✅ Successful pilot with documented limitations

**Key Finding**: DROID dataset contains rich multimodal data (RGB images + robot state + actions + language) suitable for quality analysis, but requires proper protobuf parsing for full field extraction.

---

## 1. Dataset Coverage

### Episodes Analyzed
- **Total**: 10 episodes
- **Source**: First 10 TFRecord files from 31 available
- **Selection**: Sequential (not random sampling)

### Episode Statistics

| Metric | Value | Range |
|--------|-------|-------|
| **Steps per episode** | 444.2 ± 73.8 | 351 - 552 |
| **Images per episode** | 721.5 ± 421.2 | 357 - 1788 |
| **Action dimension** | 7 | Fixed |
| **NaN values** | 0 | - |
| **Inf values** | 0 | - |
| **Repeated samples** | 1 | Total across all episodes |

### Language Instructions
- **Extracted**: 6/10 episodes (60%)
- **Quality**: Mixed - some clear instructions, some empty/technical
- **Examples**:
  - "Put the marker inside the silver pot"
  - "Put one green sachet in the grey bowl"
  - "Move the glass in the dish washer to the middle row"
  - "Turn the light off"
  - "Put the cable in the storage box"

---

## 2. Actual Fields and Units

### Confirmed Fields (via schema verification)

#### Observation Fields
- `observation.joint_position` - Robot joint angles
- `observation.cartesian_position` - End-effector position
- `observation.gripper_position` - Gripper opening
- `observation.exterior_image_1_left` - RGB image (exterior camera 1)
- `observation.exterior_image_2_left` - RGB image (exterior camera 2)
- `observation.wrist_image_left` - RGB image (wrist camera)

#### Action Fields
- `action_dict.joint_position` - Target joint angles
- `action_dict.joint_velocity` - Target joint velocities
- `action_dict.cartesian_position` - Target cartesian position
- `action_dict.cartesian_velocity` - Target cartesian velocities
- `action_dict.gripper_position` - Target gripper position
- `action_dict.gripper_velocity` - Target gripper velocity
- `action` - Default RLDS action (7-dim: 6 cartesian + 1 gripper)

#### Metadata Fields
- `language_instruction` - Task description
- `language_instruction_2`, `language_instruction_3` - Additional instructions
- `is_first`, `is_last`, `is_terminal` - Episode flags
- `reward`, `discount` - RL fields

### Units and Interpretation

**CRITICAL LIMITATIONS**:
- ❌ **Units NOT verified** - position units unknown (meters? normalized?)
- ❌ **Sampling rate NOT verified** - using nominal 15Hz assumption
- ❌ **Coordinate frames NOT verified** - world vs base vs camera frame
- ❌ **Euler angle convention NOT verified** - for orientation data
- ❌ **Action interpretation UNCERTAIN** - 7-dim vector may not be pure cartesian deltas

**Current Assumptions** (require verification):
- Actions represent cartesian deltas (x,y,z,rx,ry,rz,gripper)
- Constant 15Hz sampling rate
- Position units are consistent across episodes
- Gripper is last dimension of action vector

---

## 3. Episode-Level Statistics

### Data Integrity

| Episode | Steps | Images | NaN | Inf | Repeated | Missing Obs |
|---------|-------|--------|-----|-----|----------|-------------|
| 0 | 552 | 498 | 0 | 0 | 0 | 3306 |
| 1 | 511 | 426 | 0 | 0 | 0 | 3066 |
| 2 | 389 | 1788 | 0 | 0 | 0 | 2334 |
| 3 | 385 | 1212 | 0 | 0 | 0 | 2310 |
| 4 | 528 | 588 | 0 | 0 | 0 | 3168 |
| 5 | 537 | 519 | 0 | 0 | 0 | 3222 |
| 6 | 351 | 570 | 0 | 0 | 1 | 2106 |
| 7 | 383 | 513 | 0 | 0 | 0 | 2298 |
| 8 | 417 | 744 | 0 | 0 | 0 | 2502 |
| 9 | 389 | 357 | 0 | 0 | 0 | 2334 |

**Observations**:
- ✅ No NaN or Inf values in action sequences
- ✅ Very few repeated samples (1 total)
- ⚠️ High "missing observations" count (likely parsing artifact)
- ⚠️ Variable image counts (357-1788) suggest different camera configurations

### Kinematics (Assuming Cartesian Deltas)

**Cartesian Velocity**:
- Mean: 227.2 ± 367.9 (units unknown)
- Max: 1772.7
- **Interpretation**: High variance suggests either fast motion or unit mismatch

**Cartesian Acceleration**:
- Mean: 6230.5 ± 9218.8
- Max: 46151.9
- **Interpretation**: Extremely high values suggest units are NOT m/s²

**Cartesian Jerk**:
- Mean: 176470.3 ± 245909.8
- Max: 1197156.0
- **Interpretation**: Values are physically implausible for robot motion

**Gripper Velocity**:
- Mean: 83.3 ± 247.5
- Max: 2107.0
- **Interpretation**: Also high, suggests unit or scaling issues

**Orientation Angular Velocity**:
- Mean: 205.2 ± 350.1
- Max: 2366.4
- **Interpretation**: High values, Euler angle convention unknown

### Quality Indicators

#### Cartesian Discontinuities
- **Mean diff**: 15.1 ± 24.5
- **Max diff**: 118.2
- **Definition**: Euclidean distance between consecutive positions
- **Units**: Unknown (position units)

#### Excessive Acceleration
- **Max accel**: 46151.9
- **Mean accel**: 6230.5
- **Max jerk**: 1197156.0
- **Mean jerk**: 176470.3
- **Definition**: Magnitude of derived acceleration/jerk
- **Units**: position_units/s², position_units/s³ (assuming 15Hz)

#### Gripper Discontinuities
- **Mean diff**: 5.6 ± 16.5
- **Max diff**: 140.5
- **Definition**: Absolute difference in gripper position
- **Units**: Gripper units (unknown)

#### Camera Stream Integrity
- **Images per episode**: 357-1788
- **Image sizes**: ~32KB average (JPEG compressed)
- **Size consistency**: Low std (51.3 bytes) suggests consistent resolution
- **Definition**: Image count and size statistics

#### Temporal Alignment
- **Steps**: 351-552 per episode
- **Expected at 15Hz**: Same as steps (no duration info)
- **Timestamps**: NOT AVAILABLE
- **Missing**: Explicit timestamps, verified sampling rate

---

## 4. Preliminary Quality Indicators

### Mathematical Definitions

#### 1. Cartesian Discontinuities
```
diff[i] = ||pos[i+1] - pos[i]||₂
```
- **Units**: Position units (unknown)
- **Assumptions**: Actions are cartesian deltas, constant sampling
- **Missing**: Verified units, coordinate frame, sampling rate

#### 2. Excessive Acceleration
```
vel[i] = (pos[i+1] - pos[i]) * hz
accel[i] = (vel[i+1] - vel[i]) * hz
jerk[i] = (accel[i+1] - accel[i]) * hz
```
- **Units**: position_units/s², position_units/s³
- **Assumptions**: Constant 15Hz, cartesian deltas
- **Missing**: Verified hz, units, coordinate frame

#### 3. Gripper Discontinuities
```
grip_diff[i] = |gripper[i+1] - gripper[i]|
```
- **Units**: Gripper units (unknown)
- **Assumptions**: Gripper is last action dimension
- **Missing**: Gripper units, scaling factor

#### 4. Camera Stream Integrity
```
image_size_stats = {mean, std, min, max}
```
- **Units**: Bytes
- **Assumptions**: JPEG images embedded in TFRecord
- **Missing**: Image resolution, frame rate, camera calibration

#### 5. Temporal Alignment
```
n_steps vs expected_duration * hz
```
- **Units**: Steps
- **Assumptions**: Nominal 15Hz, no explicit timestamps
- **Missing**: Explicit timestamps, verified sampling rate, episode duration

### Quality Dimensions (Separate)

**Robot State Quality**:
- ✅ No NaN/Inf in actions
- ✅ Low repeated samples
- ⚠️ High kinematic values (units unverified)
- ❌ Missing: joint_position, cartesian_position observations

**Command Quality**:
- ⚠️ Action interpretation uncertain
- ⚠️ Commanded vs observed not compared
- ❌ Missing: action_dict fields not extracted

**Temporal Integrity**:
- ❌ No explicit timestamps
- ❌ Sampling rate not verified
- ⚠️ Step counts vary (351-552)
- ❌ Missing: duration information

**Visual-Stream Quality**:
- ✅ Images present (357-1788 per episode)
- ✅ Consistent image sizes (~32KB)
- ❌ Missing: image resolution, frame rate, decode validation
- ❌ Missing: camera calibration

**Cross-Modal Consistency**:
- ❌ Not assessed (requires proper parsing)
- ❌ Missing: synchronized observation-action pairs

---

## 5. Missing Metadata and Assumptions

### Critical Missing Information

1. **Units**: Position, velocity, acceleration units unknown
2. **Coordinate Frames**: World, base, camera frames not specified
3. **Sampling Rate**: Nominal 15Hz assumed, not verified
4. **Timestamps**: No explicit timestamps in data
5. **Camera Calibration**: Intrinsic/extrinsic parameters missing
6. **Robot Model**: Specific robot arm model not documented
7. **Action Representation**: 7-dim vector interpretation uncertain
8. **Episode Duration**: No explicit start/end times

### Assumptions Made (Require Verification)

1. Actions are cartesian deltas (x,y,z,rx,ry,rz,gripper)
2. Constant 15Hz sampling rate
3. Position units are consistent across episodes
4. Gripper is last dimension of action vector
5. Euler angles for orientation (convention unknown)
6. JPEG images are properly formatted

### Parsing Limitations

**Current Parser**: Simplified string matching + float extraction
- ✅ Extracts action sequences (7-dim)
- ✅ Counts images
- ✅ Extracts language instructions (partial)
- ❌ Does NOT properly parse protobuf structure
- ❌ Does NOT extract observation fields (joint_position, etc.)
- ❌ Does NOT extract action_dict fields
- ❌ Field counting is approximate (counts field names, not data points)

**Required for Full Analysis**:
- Proper protobuf parser for TFRecord format
- Extraction of all observation fields
- Extraction of all action_dict fields
- Image decoding and validation
- Timestamp extraction (if available)

---

## 6. Evidence of Measurable Quality Differences

### Observable Variations

1. **Step Count Variation**: 351-552 steps (57% variation)
   - Suggests different task complexities or execution speeds
   - Without timestamps, cannot determine if due to speed or duration

2. **Image Count Variation**: 357-1788 images (400% variation)
   - Suggests different camera configurations or frame rates
   - Some episodes have 3x more images than others

3. **Kinematic Variation**: High std in velocity/acceleration
   - Mean velocity: 227.2 ± 367.9 (162% coefficient of variation)
   - Suggests diverse motion patterns or unit inconsistencies

4. **Gripper Variation**: Mean diff 5.6 ± 16.5 (295% coefficient of variation)
   - Suggests different gripper usage patterns

### Quality Differences (Preliminary)

**High-Quality Episodes** (inferred):
- Episode 0: 552 steps, 498 images, clear instruction
- Episode 4: 528 steps, 588 images, clear instruction
- Episode 5: 537 steps, 519 images

**Potential Issues** (inferred):
- Episode 2: 389 steps but 1788 images (image/step ratio anomaly)
- Episode 6: Only episode with repeated samples
- Episodes 3, 7, 8: Empty language instructions

**Caveat**: These inferences are preliminary and require proper parsing + unit verification.

---

## 7. Limitations

### Technical Limitations

1. **Simplified Parsing**: Not full protobuf parsing
   - Cannot extract structured observation/action fields
   - Field counting is approximate
   - May miss nested data structures

2. **Unit Uncertainty**: All kinematic values have unknown units
   - Cannot compare to physical expectations
   - Cannot set meaningful thresholds
   - Cannot validate against robot specifications

3. **Temporal Uncertainty**: No explicit timestamps
   - Cannot verify sampling rate
   - Cannot compute true velocities/accelerations
   - Cannot assess temporal alignment

4. **Coordinate Frame Uncertainty**: Unknown reference frames
   - Cannot interpret cartesian positions
   - Cannot validate orientation data
   - Cannot compare commanded vs observed

5. **Action Interpretation Uncertainty**: 7-dim vector meaning unclear
   - May not be pure cartesian deltas
   - May include joint velocities or other representations
   - Cannot map to robot kinematics without verification

### Scientific Limitations

1. **No Ground Truth**: No human-labeled quality scores
   - Cannot validate quality indicators
   - Cannot establish thresholds
   - Cannot assess false positive/negative rates

2. **No Baseline**: No comparison to known-good/bad demonstrations
   - Cannot determine if variations are normal or anomalous
   - Cannot establish quality ranges

3. **Limited Sample**: Only 10 episodes analyzed
   - May not represent full dataset diversity
   - Statistical power limited
   - Episode selection bias (sequential, not random)

4. **No Cross-Validation**: Single parsing approach
   - No independent verification
   - No alternative parsing methods
   - No manual inspection of raw data

---

## 8. Recommended Next Experiment

### Immediate Next Steps (v0.2)

1. **Proper Protobuf Parser**
   - Implement full TFRecord protobuf parsing
   - Extract all observation fields (joint_position, cartesian_position, etc.)
   - Extract all action_dict fields
   - Validate field completeness per step

2. **Unit Verification**
   - Consult DROID documentation for unit specifications
   - Cross-reference with robot model specifications
   - Validate coordinate frames
   - Verify Euler angle conventions

3. **Timestamp Extraction**
   - Check if timestamps exist in TFRecord (may be implicit)
   - If not, document assumption of constant 15Hz
   - Consider episode duration estimation from step count

4. **Image Validation**
   - Decode sample images to verify JPEG format
   - Extract image resolution and frame rate
   - Check for camera calibration data
   - Validate image-action temporal alignment

5. **Expanded Sample**
   - Analyze all 31 TFRecord files (or random sample)
   - Include episode diversity (different tasks, robots, dates)
   - Stratified sampling by task type

### Medium-Term Goals (v0.3+)

1. **Commanded vs Observed Comparison**
   - Extract action_dict fields properly
   - Compare commanded actions to observed states
   - Identify tracking errors or discrepancies

2. **Visual-Motion Consistency**
   - Cross-check motion with camera observations
   - Detect visual artifacts or occlusions
   - Validate scene understanding

3. **Quality Thresholds**
   - Establish baseline quality ranges
   - Identify outliers and anomalies
   - Correlate with task success/failure (if available)

4. **S2S Integration**
   - Adapt PhysicsEngine for robot kinematics
   - Test physics-based quality metrics
   - Compare S2S filtering vs baseline

### Long-Term Vision

1. **Full Dataset Analysis**: All 100 episodes
2. **Multi-Robot Generalization**: Test on other robot platforms
3. **Real-Time Quality Monitoring**: Online demonstration assessment
4. **Policy Training Integration**: Use quality scores for data selection

---

## 9. Conclusion

### Pilot Success Criteria

✅ **Met**:
- Successfully parsed 10 DROID episodes
- Extracted action sequences (7-dim)
- Counted images and language instructions
- Computed preliminary kinematics
- Identified quality indicators
- Documented limitations and next steps

⚠️ **Partial**:
- Field extraction (simplified parsing)
- Unit verification (assumptions made)
- Temporal analysis (no timestamps)
- Quality assessment (preliminary only)

❌ **Not Met**:
- Full protobuf parsing
- Commanded vs observed comparison
- Visual-motion consistency
- Quality threshold establishment
- S2S integration

### Key Takeaways

1. **DROID is viable for quality analysis** - rich multimodal data present
2. **Simplified parsing has limitations** - need proper protobuf parser
3. **Units and frames are critical** - must verify before physical interpretation
4. **Timestamps are missing** - temporal analysis limited to step counts
5. **Quality differences exist** - but require proper parsing to characterize
6. **S2S adaptation needed** - current laws validated for human IMU, not robot kinematics

### Recommendation

**Proceed with v0.2** focusing on:
1. Proper protobuf parsing
2. Unit/frame verification
3. Expanded episode sample
4. Commanded vs observed analysis

**Do NOT proceed to policy training** until:
- Quality metrics are validated
- Units and frames are verified
- Commanded vs observed consistency is established
- S2S filtering is tested on robot kinematics

---

## Files Generated

- `/Users/timbo/S2S/experiments/droid_robot_quality_pilot_v01.py` - Analysis script
- `/Users/timbo/S2S/experiments/results_droid_robot_quality_pilot_v01.json` - Results data
- `/Users/timbo/S2S/findings/droid_robot_quality_pilot_v01.md` - This report

**No production code changes, no threshold adjustments, no modifications to historical artifacts.**
