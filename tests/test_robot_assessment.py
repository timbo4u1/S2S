import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M3C = ROOT / "experiments" / "cross_embodiment" / "milestone_3c"
sys.path.insert(0, str(M3C))
sys.path.insert(0, str(ROOT / "experiments" / "cross_embodiment"))

import quality_schema as qs
import robot_assessment as ra


def make_ev(n=20):
    ts = np.arange(n, dtype=np.int64) * 10_000_000
    return {
        "available": True,
        "n_steps": n,
        "datasets": {
            "observation/robot_state/joint_positions": np.tile(np.arange(7, dtype=float), (n, 1)),
            "observation/robot_state/joint_velocities": np.ones((n, 7)),
            "observation/robot_state/cartesian_position": np.tile(np.arange(6, dtype=float), (n, 1)),
            "observation/robot_state/gripper_position": np.linspace(0, 1, n).reshape(n, 1),
            "observation/robot_state/motor_torques_measured": np.ones((n, 7)),
            "action/joint_position": np.tile(np.arange(7, dtype=float), (n, 1)),
            "action/cartesian_position": np.tile(np.arange(6, dtype=float), (n, 1)),
            "action/gripper_position": np.linspace(0, 1, n).reshape(n, 1),
        },
        "timestamp_domains": {"robot_state/read_end": ts.copy(), "control/step_start": ts.copy(), "cameras/1_estimated_capture": ts.copy()},
        "camera_timestamp_domains": {"cameras/1_estimated_capture": ts.copy()},
        "clock_domains": ["robot_state/read_end", "control/step_start", "cameras/1_estimated_capture"],
    }


def assess(ev, ep=7, expected=20):
    return ra.assess_episode(ev, episode_id=ep, h5_path="/tmp/test.h5", sha256="abc", expected_rlds_steps=expected)


class RobotAssessmentTests(unittest.TestCase):
    def test_clean_valid_episode_passes_without_warning_fail(self):
        r = assess(make_ev())
        self.assertEqual(r.record.embodiment, "ROBOT")
        self.assertEqual(r.acquisition_availability, "AVAILABLE")
        self.assertEqual(ra.episode_report_status(r), "PASS")
        self.assertFalse(any(c.status in {"WARNING", "FAIL"} for c in r.checks))
        self.assertTrue(any(c.status == "PASS" for c in r.checks))
        self.assertTrue(any(c.check_id == "ROBOT_JOINT_CARTESIAN_CONTINUITY" and c.status == "NOT_ASSESSED" for c in r.checks))
        self.assertTrue(any(c.check_id == "ROBOT_SAMPLING_INTERVAL" and c.status == "NOT_ASSESSED" for c in r.checks))

    def test_missing_required_joint_positions_not_assessed_freeze(self):
        ev = make_ev(); ev["datasets"].pop("observation/robot_state/joint_positions")
        r = assess(ev)
        plateau = [c for c in r.checks if c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU"]
        self.assertTrue(plateau and all(c.status == "NOT_ASSESSED" for c in plateau))
        self.assertTrue(any(c.check_id == "ROBOT_STATE_AVAILABILITY" and c.status == "WARNING" for c in r.checks))

    def test_nan_inf_numeric_fail_and_guards(self):
        ev = make_ev(); ev["datasets"]["observation/robot_state/joint_positions"][3, 0] = np.nan
        r = assess(ev)
        self.assertTrue(any(c.check_id == "ROBOT_NUMERIC_FINITE" and c.status == "FAIL" for c in r.checks))
        self.assertTrue(any(c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and c.status == "NOT_ASSESSED" for c in r.checks))
        self.assertTrue(any(c.check_id == "ROBOT_JOINT_CARTESIAN_CONTINUITY" and c.status == "NOT_ASSESSED" for c in r.checks))

    def test_timestamp_boundaries_and_clock_domains(self):
        for vals, expected_status in [([np.iinfo(np.uint64).max - 1, np.iinfo(np.uint64).max], "PASS"), ([np.iinfo(np.uint64).max, np.iinfo(np.uint64).max - 1], "FAIL")]:
            ev = make_ev(2); ev["timestamp_domains"] = {"robot_state/read_end": np.array(vals, dtype=np.uint64)}; ev["clock_domains"] = ["robot_state/read_end"]
            r = assess(ev, expected=2)
            c = [c for c in r.checks if c.check_id == "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY" and c.clock_domain == "robot_state/read_end"][0]
            self.assertEqual(c.status, expected_status)
            self.assertEqual(c.domain, "ROBOT")
            self.assertIn("robot_state/read_end", r.record.clock_domains)

    def test_missing_camera_timestamps_no_camera_findings(self):
        ev = make_ev(); ev["timestamp_domains"].pop("cameras/1_estimated_capture"); ev["camera_timestamp_domains"] = {}; ev["clock_domains"] = ["robot_state/read_end", "control/step_start"]
        r = assess(ev)
        self.assertFalse(any((c.clock_domain or "").startswith("cameras/") for c in r.checks))

    def test_sequence_length_compatibility_not_sample_alignment(self):
        ev = make_ev(); ev["expected_rlds_steps"] = 19
        r = assess(ev, expected=19)
        c = [c for c in r.checks if c.check_id == "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY"][0]
        self.assertEqual(c.status, "PASS")
        self.assertTrue(any("sample-level" in x or "NOT_ASSESSED" in x for x in c.limitations))

    def test_corroborrated_joint_state_segment_plateau_warning(self):
        ev = make_ev(20)
        jp = np.vstack([np.tile(np.arange(8, dtype=float)[:, None], (1, 7)), np.full((8, 7), 100.0), np.tile((np.arange(20, 24, dtype=float)[:, None] + 100.0), (1, 7))])
        ev["datasets"]["observation/robot_state/joint_positions"] = jp
        ev["datasets"]["action/joint_position"] = np.tile(np.arange(20, dtype=float)[:, None], (1, 7))
        r = assess(ev)
        warns = [c for c in r.checks if c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and c.status == "WARNING"]
        self.assertTrue(warns)
        self.assertTrue(all(c.scope == "SEGMENT" and c.subject.get("segment_id") for c in warns))
        self.assertEqual(ra.episode_report_status(r), "WARNING")

    def test_invalid_joint_position_shapes_not_assessed(self):
        for bad in [np.empty((0, 7)), np.zeros((5,)), np.zeros((5, 7, 1))]:
            ev = make_ev(); ev["datasets"]["observation/robot_state/joint_positions"] = bad
            r = assess(ev)
            self.assertTrue(all(c.status == "NOT_ASSESSED" for c in r.checks if c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU"))

    def test_raw_unavailable_not_quality_failure(self):
        r = ra.assess_episode({"available": False, "error": "bad h5", "n_steps": 0}, episode_id=6, h5_path="/bad", expected_rlds_steps=100)
        self.assertEqual(r.acquisition_availability, "RAW_UNAVAILABLE")
        self.assertEqual(ra.episode_report_status(r), "RAW_UNAVAILABLE")
        self.assertTrue(all(c.status == "NOT_ASSESSED" for c in r.checks))

    def test_serialization_round_trip_and_provenance(self):
        r = assess(make_ev())
        text = r.to_json()
        r2 = qs.AssessmentReport.from_json(text)
        self.assertEqual(r2.to_dict(), r.to_dict())
        self.assertEqual(r.record.provenance["h5_path"], "/tmp/test.h5")
        self.assertEqual(r.record.provenance["sha256"], "abc")
        self.assertTrue(all(c.evidence_refs and c.evidence_refs[0].get("episode_id") == "7" for c in r.checks))

    def test_human_domain_check_rejected_for_robot_report(self):
        r = assess(make_ev())
        human_check = qs.CheckResult(check_id="HUMAN_LAW", check_version="x", domain="HUMAN", scope="EPISODE", status="PASS", reason_code="PASS", explanation="human", threshold_source="NOT_APPLICABLE", subject={"episode_id": "7"})
        with self.assertRaises(qs.SchemaValidationError):
            qs.AssessmentReport(report_id="bad", record=r.record, profile_name="x", profile_version="x", adapter_name="x", adapter_version="x", acquisition_availability="AVAILABLE", checks=(human_check,))


    def _freeze_ev(self, n, jp, action_jp):
        ev = make_ev(n)
        ev["datasets"]["observation/robot_state/joint_positions"] = jp
        ev["datasets"]["action/joint_position"] = action_jp
        return ev

    def test_two_corroborated_plateau_segments_preserved(self):
        n = 40
        jp = np.vstack([
            np.tile(np.arange(10, dtype=float)[:, None], (1, 7)),
            np.full((10, 7), 100.0),
            np.tile(np.arange(20, 30, dtype=float)[:, None], (1, 7)),
            np.full((10, 7), 200.0),
        ])
        action = np.tile(np.arange(n, dtype=float)[:, None], (1, 7))
        r = assess(self._freeze_ev(n, jp, action), expected=n)
        warns = [c for c in r.checks if c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and c.status == "WARNING"]
        self.assertEqual({c.subject["segment_id"] for c in warns}, {"steps_10_19", "steps_30_39"})

    def test_corroborated_and_uncorroborated_plateau_segments(self):
        n = 40
        jp = np.vstack([
            np.tile(np.arange(10, dtype=float)[:, None], (1, 7)),
            np.full((10, 7), 100.0),
            np.tile(np.arange(20, 30, dtype=float)[:, None], (1, 7)),
            np.full((10, 7), 200.0),
        ])
        action = np.vstack([np.tile(np.arange(20, dtype=float)[:, None], (1, 7)), np.full((20, 7), 1000.0)])
        r = assess(self._freeze_ev(n, jp, action), expected=n)
        seg = {c.subject.get("segment_id"): c.status for c in r.checks if c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and c.scope == "SEGMENT"}
        self.assertEqual(seg.get("steps_10_19"), "WARNING")
        self.assertEqual(seg.get("steps_30_39"), "NOT_ASSESSED")

    def test_two_camera_timestamp_plateau_segments_preserved(self):
        ev = make_ev(8)
        ev["timestamp_domains"]["cameras/1_estimated_capture"] = np.array([0, 10, 10, 20, 30, 30, 40, 50], dtype=np.int64) * 1_000_000
        r = assess(ev, expected=8)
        cam = [c for c in r.checks if c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY" and c.status == "WARNING"]
        self.assertEqual({c.subject["segment_id"] for c in cam}, {"steps_1_2", "steps_4_5"})
        self.assertTrue(all(c.clock_domain == "cameras/1_estimated_capture" for c in cam))

    def test_segment_finding_without_locator_not_assessed(self):
        finding = {"check_id": "ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "status": "WARNING", "scope": "SEGMENT",
                   "evidence": {}, "limitations": ["corroborated plateau"], "clock_domain": None}
        checks = ra._check_result(finding, episode_id=1, h5_path="/tmp/x.h5", sha256="", expected_rlds_steps=None)
        self.assertEqual(len(checks), 1)
        c = checks[0]
        self.assertEqual(c.status, "NOT_ASSESSED")
        self.assertEqual(c.scope, "EPISODE")
        self.assertNotIn("segment_id", c.subject)
        self.assertEqual(c.not_assessed_reason, "UNRESOLVED_SEGMENT_LOCATOR")

    def test_empty_available_h5_not_pass(self):
        ev = {"available": True, "n_steps": 0, "datasets": {}, "timestamp_domains": {}, "camera_timestamp_domains": {}, "clock_domains": []}
        r = assess(ev, expected=None)
        self.assertTrue(all(c.status == "NOT_ASSESSED" for c in r.checks if c.check_id != "ROBOT_CONTAINER_INTEGRITY"))
        self.assertEqual(ra.episode_report_status(r), "NOT_ASSESSED")

    def test_empty_numeric_and_schema_collections_not_assessed(self):
        ev = make_ev(); ev["datasets"] = {}
        r = assess(ev)
        self.assertTrue(all(c.status == "NOT_ASSESSED" for c in r.checks if c.check_id in {"ROBOT_NUMERIC_FINITE", "ROBOT_SCHEMA_DIMENSIONS"}))
        self.assertEqual(ra.episode_report_status(r), "NOT_ASSESSED")

    def test_single_timestamp_sample_not_assessed_multiple_pass(self):
        ev1 = make_ev(1)
        r1 = assess(ev1, expected=1)
        ts1 = [c for c in r1.checks if c.check_id == "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"]
        self.assertTrue(ts1 and all(c.status == "NOT_ASSESSED" for c in ts1))
        r2 = assess(make_ev(2), expected=2)
        ts2 = [c for c in r2.checks if c.check_id == "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"]
        self.assertTrue(ts2 and all(c.status == "PASS" for c in ts2))

    def test_only_container_pass_not_reported_pass(self):
        ev = {"available": True, "n_steps": 0, "datasets": {}, "timestamp_domains": {}, "camera_timestamp_domains": {}, "clock_domains": []}
        r = assess(ev, expected=None)
        self.assertEqual([c.check_id for c in r.checks if c.status == "PASS"], ["ROBOT_CONTAINER_INTEGRITY"])
        self.assertEqual(ra.episode_report_status(r), "NOT_ASSESSED")


    def test_mixed_source_provenance_and_field_semantics(self):
        r = assess(make_ev())
        self.assertEqual(r.record.source_type, "ROBOT_MIXED_OBSERVATION_COMMAND")
        fs = r.record.provenance["field_semantics"]
        self.assertIn("observation/robot_state/*", fs)
        self.assertIn("action/*", fs)
        self.assertIn("observation/timestamp/*", fs)
        self.assertIn("cameras/*", fs)
        self.assertEqual(r.record.provenance["rlds_correspondence_verified"], None)

    def test_plateau_segment_evidence_sources_and_isolation(self):
        ev = make_ev(20)
        jp = np.vstack([np.tile(np.arange(8, dtype=float)[:, None], (1, 7)), np.full((8, 7), 100.0), np.tile(np.arange(20, 24, dtype=float)[:, None], (1, 7))])
        ev["datasets"]["observation/robot_state/joint_positions"] = jp
        ev["datasets"]["action/joint_position"] = np.tile(np.arange(20, dtype=float)[:, None], (1, 7))
        ev["datasets"]["observation/robot_state/joint_velocities"] = np.arange(140, dtype=float).reshape(20, 7)
        r = assess(ev)
        warns = [c for c in r.checks if c.check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and c.status == "WARNING"]
        self.assertTrue(warns)
        for c in warns:
            self.assertEqual(set(c.observed_value.keys()), {"segment_locator"})
            loc = c.observed_value["segment_locator"]
            seg = loc["segment"]
            self.assertEqual(seg["assessed_field"], "observation/robot_state/joint_positions")
            self.assertEqual(seg["command_field"], "action/joint_position")
            self.assertIn("observation/robot_state/joint_velocities", seg["independent_fields"])

    def test_modality_states_distinct_from_correspondence(self):
        r1 = ra.assess_episode({"available": False, "error": "bad", "n_steps": 0}, episode_id=1, h5_path="/bad",
                               rlds_available=True, rlds_correspondence_verified=False)
        self.assertEqual(r1.modality_availability["hdf5"], "RAW_UNAVAILABLE")
        self.assertEqual(r1.modality_availability["rlds"], "AVAILABLE")
        ev = make_ev()
        r2 = assess(ev, expected=None)
        r2 = ra.assess_episode(ev, episode_id=2, h5_path="/tmp/test.h5", sha256="abc", expected_rlds_steps=None,
                               rlds_available=True, rlds_correspondence_verified=False)
        self.assertEqual(r2.modality_availability["hdf5"], "AVAILABLE")
        self.assertEqual(r2.modality_availability["rlds"], "AVAILABLE")
        self.assertTrue(r2.metadata["correspondence"]["unresolved_correspondence"])
        r3 = ra.assess_episode(make_ev(), episode_id=3, h5_path="/tmp/test.h5", sha256="abc", expected_rlds_steps=20,
                               rlds_available=True, rlds_correspondence_verified=True)
        self.assertEqual(r3.modality_availability["hdf5"], "AVAILABLE")
        self.assertEqual(r3.modality_availability["rlds"], "AVAILABLE")
        self.assertTrue(r3.metadata["correspondence"]["rlds_h5_verified"])


if __name__ == "__main__":
    unittest.main()
