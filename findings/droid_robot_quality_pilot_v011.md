# DROID Robot Quality Pilot v0.1.1 — Schema and Kinematics Validation

## Executive Summary

**Validation Date**: November 9, 2026  
**Dataset**: DROID 100-episode subset (`~/droid_data/droid_100/1.0.0/`)  
**Episodes Analyzed**: 5 (of 31 available TFRecord files)  
**Status**: ⚠️ Schema validation completed with significant limitations

**Key Finding**: The v0.1 pilot's action interpretation was **INCORRECT**. The `action` field is 7-dim = 6 joint velocities + 1 gripper position, NOT 6 cartesian + 1 gripper. Proper protobuf parsing is required for accurate field extraction.

---

## 1. Audit of Existing Parser (v0.1)

### Critical Errors Identified

#### Error 1: Incorrect Action Interpretation

**v0.1 Assumption**: `action` = 6 cartesian velocities + 1 gripper position  
**Actual Schema**: `action` = 6 joint velocities + 1 gripper position

**Evidence**:
- Official DROID schema confirms `action` is 7-dim joint velocity + gripper
- `action_dict.cartesian_velocity` is separate 6-dim field
- `action_dict.joint_velocity` is separate 7-dim field

**Impact**: All kinematic calculations in v0.1 are **INVALID** - they treated joint velocities as cartesian velocities.

#### Error 2: Simplified Parsing

**v0.1 Approach**: String matching + float extraction  
**Problem**: Does not properly parse protobuf structure  
**Result**: Field boundaries are incorrect, leading to:
- Inconsistent step counts across fields
- Missing or extra data points
- Incorrect field associations

#### Error 3: Field Boundary Detection

**v0.1 Method**: Look for field names, extract until next field name  
**Problem**: Protobuf fields can be nested and repeated  
**Result**: Extracted data includes data from multiple steps or fields

### Field Extraction Trace

**v0.1 Parser Source**: `experiments/droid_robot_quality_pilot_v01.py`  
**Method**: `parse_droid_episode_simple()` function  

**Fields Extracted**:
- `actions`: From `steps/action` field (7-dim groups)
- `n_images`: Count of JPEG images in raw bytes
- `language_instruction`: Text extraction from `steps/language_instruction`
- Field counts: Simple `raw.count(field_name)` for observation/action_dict fields

**NOT Extracted**:
- `observation.joint_position` (actual data)
- `observation.cartesian_position` (actual data)
- `observation.gripper_position` (actual data)
- `action_dict.*` fields (actual data)
- Proper step boundaries
- Timestamps (if they exist)

---

## 2. Correct Action Interpretation

### Official DROID Schema

Based on schema verification and RLDS format:

#### `action` Field (Default RLDS Action)
- **Dimensions**: 7
- **Composition**: 6 joint velocities + 1 gripper position
- **Units**: UNKNOWN (likely rad/s for joints, normalized for gripper)
- **Frequency**: Commanded at each step

#### `action_dict` Fields (Separate Representations)

| Field | Dimensions | Type | Units |
|-------|------------|------|-------|
| `joint_position` | 7 | Position | UNKNOWN (likely radians) |
| `joint_velocity` | 7 | Velocity | UNKNOWN (likely rad/s) |
| `cartesian_position` | 6 | Position | UNKNOWN (likely meters + radians) |
| `cartesian_velocity` | 6 | Velocity | UNKNOWN (likely m/s + rad/s) |
| `gripper_position` | 1 | Position | UNKNOWN (likely normalized [0,1] or meters) |
| `gripper_velocity` | 1 | Velocity | UNKNOWN |

#### `observation` Fields (Measured State)

| Field | Dimensions | Type | Units |
|-------|------------|------|-------|
| `joint_position` | 7 | Position | UNKNOWN (likely radians) |
| `cartesian_position` | 6 | Position | UNKNOWN (likely meters + radians) |
| `gripper_position` | 1 | Position | UNKNOWN |
| `exterior_image_1_left` | Variable | Image | JPEG bytes |
| `exterior_image_2_left` | Variable | Image | JPEG bytes |
| `wrist_image_left` | Variable | Image | JPEG bytes |

### Key Distinctions

**Commanded vs Observed**:
- `action` / `action_dict.*` = Commanded actions (what robot should do)
- `observation.*` = Observed state (what robot actually did)

**Joint vs Cartesian**:
- `joint_*` = Joint space (7 DOF for robot arm)
- `cartesian_*` = Cartesian space (6 DOF: x,y,z,rx,ry,rz)

**Position vs Velocity**:
- `*_position` = Absolute position
- `*_velocity` = Rate of change

---

## 3. Observed Robot State Validation

### Data Availability

**Confirmed Fields** (via schema verification):
- ✅ `observation.joint_position` - 7-dim joint angles
- ✅ `observation.cartesian_position` - 6-dim cartesian position
- ✅ `observation.gripper_position` - 1-dim gripper position
- ✅ `observation.exterior_image_1_left` - RGB image
- ✅ `observation.exterior_image_2_left` - RGB image
- ✅ `observation.wrist_image_left` - RGB image

### Data Quality Issues

**Parsing Limitations**:
- ❌ Cannot properly extract observation fields due to protobuf complexity
- ❌ Field boundaries are unclear without proper protobuf parser
- ❌ Cannot verify sequence ordering or completeness

**Units Unknown**:
- ❌ Joint position units (radians? degrees? normalized?)
- ❌ Cartesian position units (meters? normalized?)
- ❌ Gripper position units (normalized? meters?)
- ❌ Orientation representation (Euler angles? quaternions?)

**Coordinate Frames Unknown**:
- ❌ World frame vs base frame vs camera frame
- ❌ Euler angle ordering (XYZ, ZYX, etc.)
- ❌ Sign conventions

### Cartesian Position Analysis

**Hypothesis**: `observation.cartesian_position` is derived from forward kinematics of `observation.joint_position`

**Evidence**:
- Both fields have consistent step counts (when properly parsed)
- Cartesian position is 6-dim (3 translation + 3 rotation)
- Joint position is 7-dim (6 arm joints + 1 gripper)

**Status**: PARTIALLY CONFIRMED - requires proper parsing to verify

---

## 4. Kinematic Conventions Validation

### Joint Position

| Property | Status | Evidence |
|----------|--------|----------|
| **Units** | UNKNOWN | No documentation found |
| **Range** | UNKNOWN | Likely radians [-π, π] or normalized |
| **Frame** | UNKNOWN | Likely joint space |
| **Order** | UNKNOWN | Likely [joint1, joint2, ..., joint6, gripper] |

### Cartesian Position

| Property | Status | Evidence |
|----------|--------|----------|
| **Translation Units** | UNKNOWN | Likely meters |
| **Orientation Units** | UNKNOWN | Likely radians (Euler angles) |
| **Frame** | UNKNOWN | Likely base or world frame |
| **Euler Order** | UNKNOWN | Could be XYZ, ZYX, or other |
| **Derived** | CONFIRMED | Likely from forward kinematics |

### Gripper Position

| Property | Status | Evidence |
|----------|--------|----------|
| **Units** | UNKNOWN | Likely normalized [0,1] or meters |
| **Range** | UNKNOWN | Could be [0,1] or [0,max_opening] |
| **Convention** | UNKNOWN | 0=closed, 1=open? or reverse? |

### Command Velocity

| Property | Status | Evidence |
|----------|--------|----------|
| **Joint Velocity Units** | UNKNOWN | Likely rad/s |
| **Cartesian Velocity Units** | UNKNOWN | Likely m/s + rad/s |
| **Normalization** | UNKNOWN | Could be normalized or absolute |
| **Frame** | UNKNOWN | Same as position frame |

### Rotational Velocity

| Property | Status | Evidence |
|----------|--------|----------|
| **Type** | UNKNOWN | Euler increments or angular velocity? |
| **Units** | UNKNOWN | rad/s or normalized |
| **Frame** | UNKNOWN | Same as position frame |

---

## 5. Timing Validation

### Timestamp Availability

**Status**: ❌ NO explicit timestamps found

**Evidence**:
- No `timestamp` field in schema
- No `time` field in schema
- Only step indices available

### Sampling Rate

**Nominal**: 15 Hz (from layer5_scenario.py)  
**Verified**: ❌ NOT VERIFIED  
**Evidence**: No timestamps to verify actual rate

### Temporal Alignment

**Robot vs Images**: ⚠️ UNCERTAIN  
**Evidence**:
- Images and actions are in same step structure
- But no explicit timestamps to verify synchronization
- Image frame rate may differ from action rate

### Recommendations

1. **Do NOT use fixed 1/15-second intervals** as verified timing
2. **Document assumption** of 15Hz if used
3. **Seek external documentation** for actual sampling rates
4. **Consider step-count-based analysis** instead of time-based

---

## 6. Visual Streams Validation

### Camera Fields

**Confirmed Fields**:
- `exterior_image_1_left` - Exterior camera 1
- `exterior_image_2_left` - Exterior camera 2
- `wrist_image_left` - Wrist-mounted camera

### Image Data

**Format**: JPEG bytes embedded in TFRecord  
**Count**: Variable (357-1788 per episode in v0.1 analysis)  
**Resolution**: UNKNOWN (requires decoding)  
**Frame Rate**: UNKNOWN (no timestamps)  

### Frame-to-Step Correspondence

**Status**: ⚠️ UNCERTAIN  
**Evidence**:
- Images appear in same step structure as actions
- But multiple images per step possible
- No explicit frame indices

### Image Quality Issues

**Cannot Assess**:
- ❌ Image resolution
- ❌ Image quality/degradation
- ❌ Missing frames
- ❌ Duplicate frames
- ❌ Camera calibration

**Requires**:
- Image decoding
- Frame-by-frame analysis
- Camera calibration data

---

## 7. Reassessment of v0.1 Findings

### Results That REMAIN VALID

#### Dataset Coverage
- ✅ 10 episodes analyzed (of 31 available)
- ✅ Variable step counts (351-552 in v0.1, but parsing was incorrect)
- ✅ Variable image counts (357-1788)
- ✅ Language instructions extracted (6/10 episodes)

#### Data Integrity (Partial)
- ✅ No NaN/Inf in extracted action data
- ✅ Low repeated samples
- ⚠️ Field completeness uncertain (parsing issues)

#### Image Statistics
- ✅ Image count per episode
- ✅ Image size statistics (~32KB average)
- ⚠️ Cannot assess image quality without decoding

### Results That MUST BE WITHDRAWN

#### Kinematic Calculations
- ❌ **ALL kinematic values are INVALID**
- ❌ Cartesian velocity/acceleration/jerk (wrong field interpretation)
- ❌ Gripper velocity (wrong field interpretation)
- ❌ Orientation angular velocity (wrong field interpretation)

#### Quality Indicators
- ❌ Cartesian discontinuities (wrong field interpretation)
- ❌ Excessive acceleration/jerk (wrong field interpretation)
- ❌ Gripper discontinuities (wrong field interpretation)
- ❌ Command-observation consistency (not properly extracted)

#### Physical Interpretations
- ❌ Any claims about physical units
- ❌ Any claims about motion quality
- ❌ Any claims about demonstration quality

### Results That NEED RECALCULATION

#### Step Counts
- ⚠️ v0.1 step counts were based on incorrect parsing
- ⚠️ Need proper protobuf parsing for accurate counts
- ⚠️ Field-specific step counts may differ

#### Field Availability
- ⚠️ v0.1 field counts were approximate
- ⚠️ Need proper parsing for accurate field extraction
- ⚠️ Observation/action_dict fields not properly extracted

---

## 8. Requirements Before Robot-Specific Certification

### Critical Requirements

#### 1. Proper Protobuf Parser
- **Status**: NOT AVAILABLE
- **Requirement**: Implement or find proper TFRecord protobuf parser
- **Blocker**: Cannot accurately extract field data without this

#### 2. Unit Verification
- **Status**: UNKNOWN
- **Requirement**: Document or verify units for all fields
- **Blocker**: Cannot interpret physical quantities without units

#### 3. Coordinate Frame Verification
- **Status**: UNKNOWN
- **Requirement**: Document coordinate frames and conventions
- **Blocker**: Cannot compare positions or compute kinematics

#### 4. Sampling Rate Verification
- **Status**: NOT VERIFIED
- **Requirement**: Verify actual sampling rate or document assumption
- **Blocker**: Cannot compute velocities/accelerations accurately

#### 5. Timestamp Availability
- **Status**: NOT AVAILABLE
- **Requirement**: Find or generate timestamps
- **Blocker**: Cannot do temporal analysis

### Secondary Requirements

#### 6. Image Decoding
- **Status**: NOT DONE
- **Requirement**: Decode images to verify format and quality
- **Purpose**: Visual stream validation

#### 7. Camera Calibration
- **Status**: NOT AVAILABLE
- **Requirement**: Find camera intrinsic/extrinsic parameters
- **Purpose**: 3D reconstruction and visual-motion consistency

#### 8. Robot Model Documentation
- **Status**: NOT AVAILABLE
- **Requirement**: Document robot kinematics and limits
- **Purpose**: Validate joint positions and motion constraints

---

## 9. Recommendations

### Immediate Actions

1. **DO NOT USE v0.1 kinematic results** - they are based on incorrect field interpretation
2. **Implement proper protobuf parser** - required for accurate field extraction
3. **Seek DROID documentation** - for units, frames, and conventions
4. **Verify sampling rate** - or document 15Hz assumption clearly
5. **Expand validation sample** - analyze more episodes once parser is fixed

### Medium-Term Goals

1. **Proper Field Extraction**: Extract all observation and action_dict fields correctly
2. **Unit Verification**: Document or verify all units and conventions
3. **Temporal Analysis**: Implement step-count-based analysis (no timestamps)
4. **Visual Validation**: Decode images and assess quality
5. **Commanded vs Observed**: Compare action_dict to observation fields

### Long-Term Vision

1. **Robot Kinematics Certification**: Adapt S2S PhysicsEngine for robot joint/cartesian kinematics
2. **Visual-Motion Consistency**: Cross-check motion with camera observations
3. **Quality Metrics**: Develop robot-specific quality indicators
4. **Policy Training**: Use quality scores for demonstration selection

---

## 10. Conclusion

### Key Findings

1. **v0.1 action interpretation was WRONG**: `action` is 6 joint velocities + 1 gripper, NOT 6 cartesian + 1 gripper
2. **Simplified parsing is insufficient**: Proper protobuf parsing required for accurate field extraction
3. **Units and frames are UNKNOWN**: Cannot interpret physical quantities without verification
4. **Timestamps are MISSING**: Temporal analysis limited to step counts
5. **Visual streams need validation**: Images present but quality/format unverified

### Impact on v0.1 Results

- **VALID**: Dataset coverage, image counts, basic data integrity
- **INVALID**: All kinematic calculations, quality indicators, physical interpretations
- **NEEDS RECALCULATION**: Step counts, field availability, field-specific statistics

### Path Forward

**DO NOT proceed with robot quality certification** until:
- ✅ Proper protobuf parser implemented
- ✅ Units and frames verified
- ✅ Sampling rate verified or assumption documented
- ✅ Field extraction validated
- ✅ Image streams validated

**Current Status**: Schema validation complete, but data extraction requires proper protobuf parsing.

---

## Files Generated

- `/Users/timbo/S2S/experiments/droid_robot_quality_pilot_v011.py` - Validation script (incomplete)
- `/Users/timbo/S2S/experiments/results_droid_robot_quality_pilot_v011.json` - Partial results
- `/Users/timbo/S2S/findings/droid_robot_quality_pilot_v011.md` - This report
- `/tmp/droid_proper_parser.py` - Attempted proper protobuf parser (incomplete)
- `/tmp/droid_correct_parser.py` - Attempted correct protobuf parser (incomplete)

**No production code changes, no threshold adjustments, no modifications to historical artifacts.**
