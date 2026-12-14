import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M3D = ROOT / "experiments" / "cross_embodiment" / "milestone_3d"
CE = ROOT / "experiments" / "cross_embodiment"
for p in (str(M3D), str(CE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evidence_contract as ec
import assessment as ra
import droid_adapter
import quality_schema as qs


def _desc(role, required, tail, meaning):
    return {"role": role, "required": required, "expected_tail": tail, "units": "UNKNOWN",
            "semantics": meaning, "source": "TEST_PROFILE"}


def make_ev(n=20, ep=7, joint_dim=7, include_gripper=True, include_commands=True,
            acquisition_state="AVAILABLE", clock_names=None, modalities=None):
    ev = ec.base_evidence(episode_id=ep, available=acquisition_state != "RAW_UNAVAILABLE",
                          acquisition_state=acquisition_state, n_steps=n,
                          source={"adapter": "generic_test", "adapter_version": "1.0", "dataset_id": "generic_fixture",
                                  "path": "/tmp/generic.h5", "sha256": "a" * 64})
    ts = np.arange(n, dtype=np.int64) * 10_000_000
    clock_names = clock_names or ["state/read_end", "command/step_start", "camera/1_capture"]
    ev["observations"] = {
        "joint_positions": np.tile(np.arange(joint_dim, dtype=float), (n, 1)),
        "joint_velocities": np.ones((n, joint_dim)),
        "cartesian_position": np.tile(np.arange(6, dtype=float), (n, 1)),
        "motor_torques": np.ones((n, joint_dim)),
        "joint_torques": np.ones((n, joint_dim)),
    }
    if include_gripper:
        ev["observations"]["gripper_position"] = np.linspace(0, 1, n).reshape(n, 1)
    if include_commands:
        ev["commands"] = {
            "joint_position": np.tile(np.arange(joint_dim, dtype=float), (n, 1)),
            "joint_velocity": np.ones((n, joint_dim)),
            "cartesian_position": np.tile(np.arange(6, dtype=float), (n, 1)),
            "cartesian_velocity": np.ones((n, 6)),
        }
        if include_gripper:
            ev["commands"]["gripper_position"] = np.linspace(0, 1, n).reshape(n, 1)
            ev["commands"]["gripper_velocity"] = np.ones((n, 1))
    ev["controller_info"] = {"success": np.ones(n, dtype=bool)}
    ev["action_eligibility"] = {"skip_action": np.zeros(n, dtype=np.int64)}
    ev["timestamp_domains"] = {d: ts.copy() for d in clock_names}
    ev["camera_clock_domains"] = [d for d in clock_names if d.startswith("camera/")]
    ev["clock_domains"] = list(clock_names)
    ev["expected_steps"] = n
    ev["field_semantics"] = {"clock_domains": {d: {"units": "UNKNOWN", "source": "generic_fixture", "sync_mapping": "NONE_VERIFIED"} for d in clock_names}}
    ev["modality_availability"] = modalities or {}
    fd = {}
    for name in ("joint_positions", "joint_velocities", "cartesian_position") + (("gripper_position",) if include_gripper else ()):
        fd[name] = _desc("observation", True, joint_dim if "joint" in name else (6 if name == "cartesian_position" else 1), "reported_or_estimated_robot_state")
    for name in ("motor_torques", "joint_torques"):
        fd[name] = _desc("observation", False, joint_dim, "reported_or_estimated_robot_state")
    if include_commands:
        cmd_tail = {"joint_position": joint_dim, "joint_velocity": joint_dim, "cartesian_position": 6, "cartesian_velocity": 6,
                    "gripper_position": 1 if include_gripper else None, "gripper_velocity": 1 if include_gripper else None}
        for name, tail in cmd_tail.items():
            if name in ev["commands"]:
                fd[name] = _desc("command", False, tail, "command_derived")
    ev["field_descriptors"] = fd
    return ev


def assess(ev, ep=7):
    return ra.assess_evidence(ev, dataset_id="generic_fixture", modality_names=("source",), report_id=f"generic_ep{ep:03d}")


class StrictContractTests(unittest.TestCase):
    def test_valid_contracts_for_profiles(self):
        for ev in [make_ev(), make_ev(joint_dim=6), make_ev(include_gripper=False), make_ev(include_commands=False, modalities={"ros_log": "AVAILABLE", "robot_state": "PARTIAL", "camera": "RAW_UNAVAILABLE"})]:
            ec.validate_normalized_evidence(ev)

    def test_malformed_contracts_rejected(self):
        cases = []
        ev = make_ev(); ev["episode_id"] = True; cases.append(ev)
        ev = make_ev(); ev["available"] = "yes"; cases.append(ev)
        ev = make_ev(); ev["acquisition_state"] = "UNKNOWN"; cases.append(ev)
        ev = make_ev(); ev["n_steps"] = -1; cases.append(ev)
        ev = make_ev(); ev["source"] = "bad"; cases.append(ev)
        ev = make_ev(); ev["observations"] = []; cases.append(ev)
        ev = make_ev(); ev["camera_clock_domains"] = ["missing_clock"]; cases.append(ev)
        ev = make_ev(); ev["clock_domains"] = ["state/read_end"]; cases.append(ev)
        ev = make_ev(); ev["field_descriptors"]["joint_positions"]["required"] = "yes"; cases.append(ev)
        ev = make_ev(); ev["relationships"] = {"sequence_compatibility": {"source_modality": "hdf5"}}; cases.append(ev)
        ev = make_ev(); ev["modality_availability"] = {"ros": "UNKNOWN"}; cases.append(ev)
        ev = make_ev(acquisition_state="RAW_UNAVAILABLE"); ev["available"] = False; ev["n_steps"] = 5; ev["observations"] = {"joint_positions": np.zeros((5, 7))}; cases.append(ev)
        ev = make_ev(acquisition_state="RAW_UNAVAILABLE"); ev["available"] = True; cases.append(ev)
        ev = make_ev(n=0, acquisition_state="AVAILABLE"); ev["timestamp_domains"] = {}; ev["clock_domains"] = []; cases.append(ev)
        ev = make_ev(); ev["observations"]["joint_positions"] = np.zeros((19, 7)); cases.append(ev)
        for bad in cases:
            with self.assertRaises(ValueError):
                ec.validate_normalized_evidence(bad)

    def test_invalid_expected_steps_rejected(self):
        for bad in (-1, 1.0, "20", True, [20], {"x": 1}):
            ev = make_ev(); ev["expected_steps"] = bad
            with self.assertRaises(ValueError):
                ec.validate_normalized_evidence(ev)
        for good in (None, 0, 20):
            ev = make_ev(); ev["expected_steps"] = good
            ec.validate_normalized_evidence(ev)

    def test_malformed_sequence_policies_rejected(self):
        base = {"source_modality": "hdf5", "target_modality": "rlds", "allowed_deltas": [0, 1],
                "policy_source": "TEST", "justification": "test", "verified": True, "limitations": ["not sample alignment"]}
        bads = []
        for key, val in (("source_modality", ""), ("target_modality", 1), ("policy_source", ""),
                         ("justification", None), ("verified", "yes"), ("allowed_deltas", [True]),
                         ("allowed_deltas", [0.0]), ("limitations", "x")):
            p = dict(base); p[key] = val; ev = make_ev(); ev["relationships"] = {"sequence_compatibility": p}; bads.append(ev)
        p = dict(base); p["verified"] = True; p["allowed_deltas"] = []; ev = make_ev(); ev["relationships"] = {"sequence_compatibility": p}; bads.append(ev)
        p = dict(base); p["verified"] = False; p["allowed_deltas"] = []; ec.validate_normalized_evidence({**make_ev(), "relationships": {"sequence_compatibility": p}})
        for bad in bads:
            with self.assertRaises(ValueError):
                ec.validate_normalized_evidence(bad)
        ev = make_ev(); ev["relationships"] = {"sequence_compatibility": base}
        ec.validate_normalized_evidence(ev)

    def test_source_and_descriptor_validation(self):
        ev = make_ev(); ev["source"] = {}; 
        with self.assertRaises(ValueError): ec.validate_normalized_evidence(ev)
        for tail in (-1, True):
            ev = make_ev(); ev["field_descriptors"]["joint_positions"]["expected_tail"] = tail
            with self.assertRaises(ValueError): ec.validate_normalized_evidence(ev)
        ev = make_ev(); ev["field_descriptors"]["joint_positions"]["expected_tail"] = 7
        ec.validate_normalized_evidence(ev)


class GenericProfileTests(unittest.TestCase):
    def test_seven_joint_droid_like_profile(self):
        r = assess(make_ev())
        self.assertEqual(r.record.embodiment, "ROBOT")
        self.assertEqual(r.record.source_type, "ROBOT_MIXED_OBSERVATION_COMMAND")
        self.assertEqual(ra.episode_report_status(r), "PASS")
        self.assertFalse(any(c.status in {"WARNING", "FAIL"} for c in r.checks))

    def test_six_joint_robot_no_droid_dimension_assumption(self):
        r = assess(make_ev(joint_dim=6), ep=10)
        self.assertTrue(any(c.check_id == "ROBOT_SCHEMA_DIMENSIONS" and c.status == "PASS" for c in r.checks))
        self.assertFalse(any(c.check_id == "ROBOT_SCHEMA_DIMENSIONS" and c.status == "FAIL" for c in r.checks))

    def test_robot_without_gripper_not_warned(self):
        r = assess(make_ev(include_gripper=False), ep=11)
        self.assertTrue(any(c.check_id == "ROBOT_STATE_AVAILABILITY" and c.status == "PASS" for c in r.checks))
        self.assertFalse(any(c.check_id == "ROBOT_STATE_AVAILABILITY" and c.status == "WARNING" for c in r.checks))

    def test_mixed_modality_sources_and_source_type(self):
        modalities = {"ros_log": "AVAILABLE", "robot_state": "PARTIAL", "camera": "RAW_UNAVAILABLE"}
        r = assess(make_ev(modalities=modalities), ep=12)
        self.assertEqual(r.modality_availability, modalities)
        self.assertEqual(r.record.source_type, "ROBOT_MIXED_OBSERVATION_COMMAND")
        self.assertNotIn("rlds_h5_verified", r.metadata["correspondence"])

    def test_observation_only_source_type(self):
        r = assess(make_ev(include_commands=False), ep=13)
        self.assertEqual(r.record.source_type, "ROBOT_OBSERVATION_ONLY")

    def test_partial_acquisition_preserved(self):
        r = assess(make_ev(acquisition_state="PARTIAL"), ep=14)
        self.assertEqual(r.acquisition_availability, "PARTIAL")

    def test_non_droid_modality_and_clock_names(self):
        ev = make_ev(clock_names=["lidar/scan_stamp", "imu/gyro_ts", "camera/frame_stamp"], modalities={"ros_log": "AVAILABLE", "camera_stream": "PARTIAL", "robot_state": "AVAILABLE"})
        r = assess(ev, ep=15)
        clocks = {c.clock_domain for c in r.checks if c.clock_domain}
        self.assertEqual(clocks, {"lidar/scan_stamp", "imu/gyro_ts", "camera/frame_stamp"})
        self.assertTrue(any(c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY" and c.clock_domain == "camera/frame_stamp" for c in r.checks))

    def test_adapter_sequence_policy_required(self):
        ev = make_ev(); ev["expected_steps"] = 19
        r = assess(ev, ep=16)
        c = [c for c in r.checks if c.check_id == "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY"][0]
        self.assertEqual(c.status, "NOT_ASSESSED")
        ev["relationships"] = {"sequence_compatibility": {"source_modality": "hdf5", "target_modality": "rlds", "allowed_deltas": [0, 1], "policy_source": "TEST", "justification": "test", "verified": True, "limitations": ["not sample alignment"]}}
        r2 = assess(ev, ep=16)
        c2 = [c for c in r2.checks if c.check_id == "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY"][0]
        self.assertEqual(c2.status, "PASS")

    def test_generic_source_references(self):
        for source in (
            {"adapter": "generic_test", "adapter_version": "1.0", "dataset_id": "generic_fixture", "path": "/tmp/a.h5", "sha256": "b" * 64},
            {"adapter": "generic_test", "adapter_version": "1.0", "dataset_id": "generic_fixture", "uri": "s3://bucket/episode.rosbag"},
            {"adapter": "generic_test", "adapter_version": "1.0", "dataset_id": "generic_fixture", "source_id": "stream-episode-7"},
        ):
            ev = make_ev(); ev["source"] = source
            r = assess(ev, ep=17)
            refs = [ref for c in r.checks for ref in c.evidence_refs]
            self.assertTrue(refs)
            self.assertTrue(all("h5_path" not in ref and ref.get("path") != "" and ref.get("sha256") != "" for ref in refs))
            self.assertTrue(any(k in ref for ref in refs for k in ("path", "uri", "source_id")))

    def test_reversed_timestamp_and_descriptor_order_deterministic(self):
        ev1 = make_ev(); ev2 = make_ev()
        ev2["timestamp_domains"] = dict(reversed(list(ev1["timestamp_domains"].items())))
        ev2["field_descriptors"] = dict(reversed(list(ev1["field_descriptors"].items())))
        ev2["camera_clock_domains"] = list(reversed(ev1["camera_clock_domains"]))
        ev2["clock_domains"] = list(reversed(ev1["clock_domains"]))
        self.assertEqual(assess(ev1, ep=18).to_json(), assess(ev2, ep=18).to_json())

    def test_droid_source_normalized_downstream(self):
        ev = droid_adapter.normalize_droid_evidence(DROIDAdapterTests()._droid_ev(), episode_id=3, h5_path="/tmp/d.h5", sha256="d" * 64,
                                                    expected_rlds_steps=4, rlds_available=True, rlds_correspondence_verified=True)
        self.assertIn("path", ev["source"]); self.assertNotIn("h5_path", ev["source"])
        r = ra.assess_evidence(ev, dataset_id="droid_raw_pilot", modality_names=("hdf5", "rlds"))
        refs = [ref for c in r.checks for ref in c.evidence_refs]
        self.assertTrue(any(ref.get("path") == "/tmp/d.h5" and "h5_path" not in ref for ref in refs))

    def test_serialization_and_insertion_order_determinism(self):
        ev1 = make_ev(); ev2 = dict(reversed(list(ev1.items())))
        ev2["observations"] = dict(reversed(list(ev1["observations"].items())))
        ev2["commands"] = dict(reversed(list(ev1["commands"].items())))
        r1 = assess(ev1); r2 = assess(ev2, ep=7)
        self.assertEqual(r1.to_json(), r2.to_json())
        self.assertEqual(qs.AssessmentReport.from_json(r1.to_json()).to_dict(), r1.to_dict())


class DROIDAdapterTests(unittest.TestCase):
    def _droid_ev(self):
        n = 4; ts = np.arange(n, dtype=np.int64) * 10_000_000
        return {"available": True, "n_steps": n,
                "datasets": {
                    "observation/robot_state/joint_positions": np.tile(np.arange(7, dtype=float), (n, 1)),
                    "observation/robot_state/joint_velocities": np.ones((n, 7)),
                    "observation/robot_state/cartesian_position": np.tile(np.arange(6, dtype=float), (n, 1)),
                    "observation/robot_state/gripper_position": np.linspace(0, 1, n).reshape(n, 1),
                    "action/joint_position": np.tile(np.arange(7, dtype=float), (n, 1)),
                    "action/gripper_position": np.linspace(0, 1, n).reshape(n, 1),
                    "observation/controller_info/success": np.ones(n, dtype=bool),
                    "observation/timestamp/skip_action": np.zeros(n, dtype=np.int64),
                },
                "timestamp_domains": {"robot_state/read_end": ts.copy(), "cameras/1_estimated_capture": ts.copy()},
                "camera_timestamp_domains": {"cameras/1_estimated_capture": ts.copy()},
                "clock_domains": ["robot_state/read_end", "cameras/1_estimated_capture"]}

    def test_droid_field_names_confined_to_adapter(self):
        ev = droid_adapter.normalize_droid_evidence(self._droid_ev(), episode_id=3, h5_path="/tmp/d.h5", sha256="d" * 64,
                                                    expected_rlds_steps=4, rlds_available=True, rlds_correspondence_verified=True)
        self.assertIn("joint_positions", ev["observations"]); self.assertIn("joint_position", ev["commands"])
        self.assertIn("skip_action", ev["action_eligibility"]); self.assertIn("controller_success", ev["controller_info"])
        self.assertEqual(ev["camera_clock_domains"], ["cameras/1_estimated_capture"])
        self.assertEqual(ev["field_descriptors"]["joint_positions"]["expected_tail"], 7)
        self.assertTrue(ev["field_descriptors"]["joint_positions"]["required"])
        self.assertFalse(ev["field_descriptors"]["joint_position"]["required"])
        self.assertEqual(ev["relationships"]["sequence_compatibility"]["allowed_deltas"], [0, 1])
        self.assertTrue(ev["relationships"]["rlds_h5_correspondence"]["verified"])
        self.assertEqual(ev["modality_availability"], {"hdf5": "AVAILABLE", "rlds": "AVAILABLE"})
        r = ra.assess_evidence(ev, dataset_id="droid_raw_pilot", modality_names=("hdf5", "rlds"))
        self.assertEqual(r.modality_availability["hdf5"], "AVAILABLE"); self.assertEqual(r.modality_availability["rlds"], "AVAILABLE")
        self.assertTrue(any(c.clock_domain == "cameras/1_estimated_capture" and c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY" for c in r.checks))

    def test_droid_raw_unavailable_declared_vs_observed(self):
        ev = droid_adapter.normalize_droid_evidence({"available": False, "error": "bad", "n_steps": 0}, episode_id=4,
                                                    h5_path="/bad", rlds_available=True, rlds_correspondence_verified=False)
        self.assertEqual(ev["acquisition_state"], "RAW_UNAVAILABLE")
        self.assertEqual(ev["observations"], {}); self.assertEqual(ev["field_semantics"]["_observed_generic_fields"], [])
        self.assertTrue(ev["field_semantics"]["_declared_droid_schema"])
        self.assertEqual(ev["modality_availability"], {"hdf5": "RAW_UNAVAILABLE", "rlds": "AVAILABLE"})
        self.assertFalse(ev["relationships"]["rlds_h5_correspondence"]["verified"])
        r = ra.assess_evidence(ev, dataset_id="droid_raw_pilot", modality_names=("hdf5", "rlds"))
        self.assertEqual(r.acquisition_availability, "RAW_UNAVAILABLE")
        self.assertEqual(r.modality_availability["hdf5"], "RAW_UNAVAILABLE"); self.assertEqual(r.modality_availability["rlds"], "AVAILABLE")


class ContractHardeningTests(unittest.TestCase):
    GOOD_SOURCE = {"adapter": "generic_test", "adapter_version": "1.0",
                   "dataset_id": "generic_fixture", "path": "/tmp/g.h5"}

    def _ev_with_source(self, **over):
        ev = make_ev()
        src = dict(self.GOOD_SOURCE); src.update(over)
        ev["source"] = src
        return ev

    def _zero_partial_ev(self):
        ev = make_ev(n=0, acquisition_state="PARTIAL")
        ev["timestamp_domains"] = {}; ev["camera_clock_domains"] = []
        ev["clock_domains"] = []; ev["expected_steps"] = None
        return ev

    def test_whitespace_only_source_strings_rejected(self):
        for key in ("adapter", "adapter_version", "dataset_id"):
            for bad in ("", "   ", "\t \n"):
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    ec.validate_normalized_evidence(self._ev_with_source(**{key: bad}))
        for loc in ("path", "uri", "source_id"):
            for bad in ("", "   "):
                ev = make_ev()
                ev["source"] = {"adapter": "a", "adapter_version": "1", "dataset_id": "d", loc: bad}
                with self.assertRaises(ValueError, msg=f"{loc}={bad!r}"):
                    ec.validate_normalized_evidence(ev)
        ev = make_ev()
        ev["source"] = {"adapter": "a", "adapter_version": "1", "dataset_id": "d",
                        "path": "  ", "uri": "  ", "source_id": "  "}
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        ev = self._ev_with_source(adapter=" padded ")
        ec.validate_normalized_evidence(ev)

    def test_whitespace_only_sequence_policy_strings_rejected(self):
        base = {"source_modality": "hdf5", "target_modality": "rlds", "allowed_deltas": [0, 1],
                "policy_source": "TEST", "justification": "test", "verified": True,
                "limitations": ["not sample alignment"]}
        for key in ("source_modality", "target_modality", "policy_source", "justification"):
            for bad in ("", "   ", "\n\t"):
                p = dict(base); p[key] = bad
                ev = make_ev(); ev["relationships"] = {"sequence_compatibility": p}
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    ec.validate_normalized_evidence(ev)
        ev = make_ev(); ev["relationships"] = {"sequence_compatibility": base}
        ec.validate_normalized_evidence(ev)

    def test_whitespace_only_descriptor_and_modality_names_rejected(self):
        for key in ("units", "semantics", "source"):
            for bad in ("", "   "):
                ev = make_ev(); ev["field_descriptors"]["joint_positions"][key] = bad
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    ec.validate_normalized_evidence(ev)
        ev = make_ev()
        ev["field_descriptors"]["   "] = dict(ev["field_descriptors"]["joint_positions"])
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        for bad_key in ("", "   ", 3, None):
            ev = make_ev(); ev["modality_availability"] = {bad_key: "AVAILABLE"}
            with self.assertRaises(ValueError, msg=f"key={bad_key!r}"):
                ec.validate_normalized_evidence(ev)

    def test_zero_sample_partial_rejects_nonzero_sample_aligned_rows(self):
        ev = self._zero_partial_ev()
        ev["observations"]["joint_positions"] = np.zeros((5, 7))
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        ev = self._zero_partial_ev()
        ev["controller_info"]["steps_seen"] = np.zeros(5)
        ev["field_descriptors"]["steps_seen"] = {"role": "controller_info", "required": False,
                                                "units": "UNKNOWN", "semantics": "per_step_count",
                                                "source": "TEST", "sample_aligned": True}
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        ev = self._zero_partial_ev()
        ev["commands"]["window"] = np.zeros((5, 7))
        ev["field_descriptors"]["window"] = {"role": "command", "required": False, "units": "UNKNOWN",
                                            "semantics": "per_step_window", "source": "TEST",
                                            "expected_shape": ["n_steps", 7]}
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)

    def test_episode_level_metadata_allowed_at_zero_and_nonzero_samples(self):
        desc_meta = {"role": "metadata", "required": False, "units": "UNKNOWN",
                     "semantics": "episode_level_counts", "source": "TEST",
                     "sample_aligned": False, "expected_shape": [5]}
        ev = self._zero_partial_ev()
        ev["controller_info"]["episode_meta"] = np.zeros(5)
        ev["field_descriptors"]["episode_meta"] = dict(desc_meta)
        ec.validate_normalized_evidence(ev)
        desc_fixed = {"role": "metadata", "required": False, "units": "UNKNOWN",
                      "semantics": "fixed_size_metadata", "source": "TEST",
                      "expected_shape": [5, 3]}
        for n in (0, 20):
            ev = make_ev(n=n, acquisition_state="PARTIAL" if n == 0 else "AVAILABLE")
            if n == 0:
                ev["timestamp_domains"] = {}; ev["camera_clock_domains"] = []
                ev["clock_domains"] = []; ev["expected_steps"] = None
            ev["observations"]["episode_tags"] = np.zeros((5, 3))
            ev["field_descriptors"]["episode_tags"] = dict(desc_fixed)
            ec.validate_normalized_evidence(ev)

    def test_base_evidence_rejects_malformed_inputs(self):
        src = {"adapter": "a", "adapter_version": "1", "dataset_id": "d", "path": "/x"}
        good = dict(episode_id=3, available=True, acquisition_state="AVAILABLE", n_steps=4, source=src)
        bad_updates = [
            {"episode_id": True}, {"episode_id": "3"}, {"episode_id": "03"}, {"episode_id": -1},
            {"episode_id": 1.5}, {"episode_id": None},
            {"available": "true"}, {"available": 1}, {"available": None},
            {"n_steps": True}, {"n_steps": "4"}, {"n_steps": -1}, {"n_steps": 2.5}, {"n_steps": None},
            {"acquisition_state": ["AVAILABLE"]}, {"acquisition_state": {"s": "AVAILABLE"}},
            {"acquisition_state": "available"}, {"acquisition_state": 1}, {"acquisition_state": None},
            {"source": ["x"]}, {"source": "x"}, {"source": None},
        ]
        for upd in bad_updates:
            args = dict(good); args.update(upd)
            with self.assertRaises(ValueError, msg=repr(upd)):
                ec.base_evidence(**args)
        ok = ec.base_evidence(**good)
        self.assertEqual(ok["n_steps"], 4)
        self.assertEqual(ok["episode_id"], 3)
        self.assertEqual(ok["acquisition_state"], "AVAILABLE")

    def test_unhashable_membership_inputs_raise_value_error(self):
        for bad in (["AVAILABLE"], {"state": "AVAILABLE"}):
            ev = make_ev(); ev["acquisition_state"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                ec.validate_normalized_evidence(ev)
        for bad in (["observation"], {"r": "observation"}, 3):
            ev = make_ev(); ev["field_descriptors"]["joint_positions"]["role"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                ec.validate_normalized_evidence(ev)

    def test_expected_shape_n_steps_symbolic_dimension(self):
        desc = {"role": "observation", "required": False, "units": "UNKNOWN",
                "semantics": "per_step_window", "source": "TEST", "expected_shape": ["n_steps", 7]}
        ev = make_ev()
        ev["observations"]["windowed_state"] = np.zeros((20, 7))
        ev["field_descriptors"]["windowed_state"] = dict(desc)
        ec.validate_normalized_evidence(ev)
        r = assess(ev, ep=20)
        c = [c for c in r.checks if c.check_id == "ROBOT_SCHEMA_DIMENSIONS"][0]
        self.assertEqual(c.status, "PASS")
        ev_bad = make_ev()
        ev_bad["observations"]["windowed_state"] = np.zeros((20, 8))
        ev_bad["field_descriptors"]["windowed_state"] = dict(desc)
        ec.validate_normalized_evidence(ev_bad)
        r_bad = assess(ev_bad, ep=20)
        c_bad = [c for c in r_bad.checks if c.check_id == "ROBOT_SCHEMA_DIMENSIONS"][0]
        self.assertEqual(c_bad.status, "FAIL")
        ev_bad2 = make_ev()
        ev_bad2["observations"]["windowed_state"] = np.zeros((19, 7))
        ev_bad2["field_descriptors"]["windowed_state"] = dict(desc)
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev_bad2)

    def test_expected_shape_rejects_invalid_symbolic_usage(self):
        for bad in (["n_steps", "n_steps"], [7, "n_steps"], ["x", 7], "n_steps",
                    [True, 7], [-1, 7], [1.5, 7], [], ["n_steps", -1], ["n_steps", 1.5]):
            ev = make_ev()
            ev["field_descriptors"]["joint_positions"]["expected_shape"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                ec.validate_normalized_evidence(ev)
        ev = make_ev(); ev["field_descriptors"]["joint_positions"]["expected_shape"] = None
        ec.validate_normalized_evidence(ev)
        ev = make_ev(); ev["field_descriptors"]["joint_positions"]["expected_shape"] = [20, 7]
        ec.validate_normalized_evidence(ev)

    def test_modality_availability_value_types_validated(self):
        for bad in (["AVAILABLE"], {"state": "AVAILABLE"}, 1, 0.5, None, "UNKNOWN", "", "available"):
            ev = make_ev(); ev["modality_availability"] = {"ros_log": bad}
            with self.assertRaises(ValueError, msg=repr(bad)):
                ec.validate_normalized_evidence(ev)

    def test_clock_role_metadata_drives_sampling_interval_domains(self):
        ev = make_ev(clock_names=["lidar/scan_stamp", "imu/gyro_ts", "camera/frame_stamp"])
        ev["clock_roles"] = {"lidar/scan_stamp": "sampling", "imu/gyro_ts": "other",
                             "camera/frame_stamp": "camera"}
        r = assess(ev, ep=21)
        sampling = [c for c in r.checks if c.check_id == "ROBOT_SAMPLING_INTERVAL"]
        self.assertEqual({c.clock_domain for c in sampling}, {"lidar/scan_stamp"})
        self.assertTrue(all(c.status == "NOT_ASSESSED" for c in sampling))
        ev2 = make_ev(clock_names=["motor/encoder_ts", "aux/log_ts"])
        ev2["field_semantics"]["clock_domains"]["motor/encoder_ts"]["role"] = "robot_state"
        ev2["field_semantics"]["clock_domains"]["aux/log_ts"]["role"] = "other"
        r2 = assess(ev2, ep=22)
        domains2 = {c.clock_domain for c in r2.checks if c.check_id == "ROBOT_SAMPLING_INTERVAL"}
        self.assertEqual(domains2, {"motor/encoder_ts"})
        ev3 = make_ev(clock_names=["robot_state/legacy_ts"])
        ev3["clock_roles"] = {"robot_state/legacy_ts": "other"}
        r3 = assess(ev3, ep=23)
        self.assertFalse(any(c.check_id == "ROBOT_SAMPLING_INTERVAL"
                             and c.clock_domain == "robot_state/legacy_ts" for c in r3.checks))

    def test_clock_identifiers_reject_empty_and_whitespace(self):
        for bad in ("", "   ", "\t"):
            ev = make_ev()
            ev["timestamp_domains"][bad] = np.arange(20, dtype=np.int64)
            ev["clock_domains"].append(bad)
            with self.assertRaises(ValueError, msg=f"ts key {bad!r}"):
                ec.validate_normalized_evidence(ev)
            ev = make_ev()
            ev["clock_domains"].append(bad)
            with self.assertRaises(ValueError, msg=f"clock_domains {bad!r}"):
                ec.validate_normalized_evidence(ev)
            ev = make_ev()
            ev["camera_clock_domains"].append(bad)
            with self.assertRaises(ValueError, msg=f"camera_clock_domains {bad!r}"):
                ec.validate_normalized_evidence(ev)
        ev = make_ev()
        ec.validate_normalized_evidence(ev)

    def test_clock_roles_mapping_validation(self):
        ev = make_ev()
        ev["clock_roles"] = {"state/read_end": "robot_state", "camera/1_capture": "camera"}
        ec.validate_normalized_evidence(ev)
        for bad in ("not_a_dict", ["state/read_end"], 5, "robot_state"):
            ev = make_ev(); ev["clock_roles"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                ec.validate_normalized_evidence(ev)
        for key, val in (("   ", "robot_state"), ("state/read_end", "   "),
                         ("state/read_end", ""), ("state/read_end", ["robot_state"]),
                         ("state/read_end", {"r": "robot_state"}), ("state/read_end", 1),
                         ("nonexistent/domain", "robot_state"), ("", "robot_state")):
            ev = make_ev(); ev["clock_roles"] = {key: val}
            with self.assertRaises(ValueError, msg=f"{key!r}:{val!r}"):
                ec.validate_normalized_evidence(ev)

    def test_field_semantics_clock_domains_role_validation(self):
        ev = make_ev()
        ev["field_semantics"]["clock_domains"] = ["state/read_end"]
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        for meta in ("robot_state", 5, ["robot_state"], None):
            ev = make_ev()
            ev["field_semantics"]["clock_domains"]["state/read_end"] = meta
            with self.assertRaises(ValueError, msg=repr(meta)):
                ec.validate_normalized_evidence(ev)
        for bad_role in ("", "   ", ["robot_state"], {"r": "x"}, 1):
            ev = make_ev()
            ev["field_semantics"]["clock_domains"]["state/read_end"]["role"] = bad_role
            with self.assertRaises(ValueError, msg=repr(bad_role)):
                ec.validate_normalized_evidence(ev)
        ev = make_ev()
        ev["field_semantics"]["clock_domains"]["state/read_end"]["role"] = "sampling"
        ec.validate_normalized_evidence(ev)
        ev = make_ev()
        ev["clock_roles"] = {"robot_state/read_end": ["malformed"]}
        ev["timestamp_domains"]["robot_state/read_end"] = np.arange(20, dtype=np.int64)
        ev["clock_domains"].append("robot_state/read_end")
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)

    def test_controller_info_and_action_eligibility_dimensions_checked(self):
        ev = make_ev()
        ev["controller_info"]["success"] = np.ones((20, 2), dtype=bool)
        ev["field_descriptors"]["success"] = {"role": "controller_info", "required": False,
                                             "units": "UNKNOWN", "semantics": "ctrl_flags",
                                             "source": "TEST", "expected_shape": ["n_steps", 2]}
        ec.validate_normalized_evidence(ev)
        r = assess(ev, ep=24)
        c = [c for c in r.checks if c.check_id == "ROBOT_SCHEMA_DIMENSIONS"][0]
        self.assertEqual(c.status, "PASS")
        ev_bad = make_ev()
        ev_bad["controller_info"]["success"] = np.ones((20, 2), dtype=bool)
        ev_bad["field_descriptors"]["success"] = {"role": "controller_info", "required": False,
                                                "units": "UNKNOWN", "semantics": "ctrl_flags",
                                                "source": "TEST", "expected_shape": ["n_steps", 3]}
        ec.validate_normalized_evidence(ev_bad)
        r_bad = assess(ev_bad, ep=24)
        c_bad = [c for c in r_bad.checks if c.check_id == "ROBOT_SCHEMA_DIMENSIONS"][0]
        self.assertEqual(c_bad.status, "FAIL")
        for tail, ok in ((1, False), (2, True)):
            ev = make_ev()
            ev["action_eligibility"]["skip_action"] = np.zeros((20, 2), dtype=np.int64)
            ev["field_descriptors"]["skip_action"] = {"role": "action_eligibility", "required": False,
                                                     "units": "UNKNOWN", "semantics": "eligibility",
                                                     "source": "TEST", "expected_tail": tail}
            ec.validate_normalized_evidence(ev)
            r = assess(ev, ep=25)
            c = [c for c in r.checks if c.check_id == "ROBOT_SCHEMA_DIMENSIONS"][0]
            self.assertEqual(c.status, "PASS" if ok else "FAIL", msg=f"tail={tail}")

    def test_unknown_dimensions_remain_not_assessed(self):
        ev = make_ev()
        for d in ev["field_descriptors"].values():
            d.pop("expected_tail", None); d.pop("expected_shape", None)
        ec.validate_normalized_evidence(ev)
        r = assess(ev, ep=26)
        c = [c for c in r.checks if c.check_id == "ROBOT_SCHEMA_DIMENSIONS"][0]
        self.assertEqual(c.status, "NOT_ASSESSED")
        self.assertEqual(c.not_assessed_reason, "NO_INSPECTED_SCHEMA_FIELDS")


if __name__ == "__main__":
    unittest.main()
