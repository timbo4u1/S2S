import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "cross_embodiment" / "milestone_3b"))

import corruptions
import evaluation as evl
import robot_probes as rp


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


def finding(check_id, status, domain=None):
    return {"check_id": check_id, "status": status, "scope": "EPISODE", "clock_domain": domain, "evidence": {}, "limitations": [], "units": "UNKNOWN", "threshold_source": "NOT_ESTABLISHED"}


class TestbenchUnitTests(unittest.TestCase):
    def test_duplicate_timestamp_detected_as_warning_not_fail(self):
        ev = make_ev()
        self.assertTrue(all(f["status"] == "PASS" for f in rp.probe_timestamps(ev)))
        cev, _ = corruptions.corrupt(ev, "duplicate_timestamp", "medium", seed=1)
        findings = rp.probe_timestamps(cev)
        self.assertTrue(any(f["status"] == "WARNING" and f["clock_domain"] == "robot_state/read_end" for f in findings))
        self.assertFalse(any(f["status"] == "FAIL" for f in findings))

    def test_timestamp_reorder_detected_fail(self):
        ev = make_ev()
        cev, _ = corruptions.corrupt(ev, "timestamp_reorder", "high", seed=2)
        findings = rp.probe_timestamps(cev)
        self.assertTrue(any(f["status"] == "FAIL" for f in findings))

    def test_nan_detected_including_timestamp_domains(self):
        ev = make_ev()
        cev, _ = corruptions.corrupt(ev, "nan_inf", "low", seed=3)
        self.assertEqual(rp.probe_numeric_finite(cev)["status"], "FAIL")
        ev2 = make_ev()
        ev2["timestamp_domains"]["robot_state/read_end"] = ev2["timestamp_domains"]["robot_state/read_end"].astype(float)
        ev2["timestamp_domains"]["robot_state/read_end"][3] = np.nan
        self.assertEqual(rp.probe_numeric_finite(ev2)["status"], "FAIL")
        self.assertTrue(any(f["status"] == "FAIL" and f.get("clock_domain") == "robot_state/read_end" for f in rp.probe_timestamps(ev2)))
        ev3 = make_ev()
        ev3["timestamp_domains"]["control/step_start"] = ev3["timestamp_domains"]["control/step_start"].astype(float)
        ev3["timestamp_domains"]["control/step_start"][5] = np.inf
        self.assertEqual(rp.probe_numeric_finite(ev3)["status"], "FAIL")
        self.assertTrue(any(f["status"] == "FAIL" and f.get("clock_domain") == "control/step_start" for f in rp.probe_timestamps(ev3)))

    def test_missing_samples_change_step_count_and_sequence_warns(self):
        ev = make_ev(); ev["expected_rlds_steps"] = 20
        cev, _ = corruptions.corrupt(ev, "missing_samples", "medium", seed=4)
        self.assertLess(cev["n_steps"], ev["n_steps"])
        self.assertIn(rp.probe_sequence_alignment(cev)["status"], {"WARNING", "FAIL"})

    def test_stationary_state_is_inconclusive_not_freeze(self):
        ev = make_ev()
        ev["datasets"]["observation/robot_state/joint_positions"][:] = 0.0
        f = rp.probe_freeze_suspect(ev)
        self.assertIn(f["status"], {"INCONCLUSIVE", "PASS"})
        self.assertNotEqual(f["status"], "FAIL")

    def test_segment_freeze_with_command_change_warns(self):
        ev = make_ev(20)
        jp = np.vstack([
            np.tile(np.arange(8, dtype=float)[:, None], (1, 7)),
            np.full((8, 7), 100.0),
            np.tile((np.arange(20, 24, dtype=float)[:, None] + 100.0), (1, 7)),
        ])
        ev["datasets"]["observation/robot_state/joint_positions"] = jp
        ev["datasets"]["action/joint_position"] = np.tile(np.arange(20, dtype=float)[:, None], (1, 7))
        f = rp.probe_freeze_suspect(ev)
        self.assertEqual(f["status"], "WARNING")
        self.assertEqual(f["scope"], "SEGMENT")
        self.assertTrue(f["evidence"]["corroborated_segments"] >= 1)

    def test_per_clock_findings_preserved(self):
        findings = [finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "WARNING", "cameras/a"), finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "PASS", "robot_state/read_end")]
        details = evl.probe_details(findings, "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY")
        self.assertEqual(len(details), 2)
        self.assertEqual(evl.triggering_domains(findings, "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"), ["cameras/a"])
        self.assertEqual(evl.probe_map(findings)["ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"], "WARNING")
        self.assertTrue(evl.detected(findings, "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"))

    def test_paired_confusion_outcomes(self):
        clean = [finding("X", "PASS")]
        corr_warn = [finding("X", "WARNING")]
        corr_pass = [finding("X", "PASS")]
        corr_na = [finding("X", "NOT_ASSESSED")]
        self.assertEqual(evl.evaluate_fault_run(clean, corr_warn, "X")["corrupted_outcome"], "TP")
        self.assertEqual(evl.evaluate_fault_run(clean, corr_warn, "X")["clean_outcome"], "TN")
        self.assertEqual(evl.evaluate_fault_run(clean, corr_pass, "X")["corrupted_outcome"], "FN")
        self.assertEqual(evl.evaluate_fault_run(clean, corr_pass, "X")["clean_outcome"], "TN")
        self.assertEqual(evl.evaluate_fault_run(corr_warn, corr_warn, "X")["clean_outcome"], "FP")
        self.assertFalse(evl.evaluate_fault_run(clean, corr_na, "X")["scorable"])
        self.assertEqual(evl.evaluate_fault_run(clean, corr_na, "X")["corrupted_outcome"], "UNSCORABLE")
        self.assertEqual(evl.evaluate_fault_run(clean, corr_warn, None)["corrupted_outcome"], "UNSCORABLE")
        c = evl.confusion(tp=8, fp=1, tn=7, fn=2)
        self.assertAlmostEqual(c["precision"], 8 / 9)
        self.assertAlmostEqual(c["recall"], 8 / 10)
        self.assertAlmostEqual(c["specificity"], 7 / 8)
        self.assertTrue(0 <= c["recall_wilson"][0] <= c["recall"] <= c["recall_wilson"][1] <= 1)

    def test_descriptive_probes_not_assessed(self):
        ev = make_ev()
        self.assertEqual(rp.probe_sampling_intervals(ev)[0]["status"], "NOT_ASSESSED")
        self.assertEqual(rp.probe_joint_cartesian_continuity(ev)["status"], "NOT_ASSESSED")
        self.assertNotIn("min_ns", rp.probe_sampling_intervals(ev)[0]["evidence"])
        self.assertIn("min_delta", rp.probe_sampling_intervals(ev)[0]["evidence"])

    def test_scorable_requires_both_sides_assessed(self):
        corr_pass = [finding("X", "PASS")]
        clean_na = [finding("X", "NOT_ASSESSED")]
        self.assertFalse(evl.evaluate_fault_run(clean_na, corr_pass, "X")["scorable"])
        self.assertEqual(evl.evaluate_fault_run(clean_na, corr_pass, "X")["clean_outcome"], "UNSCORABLE")
        self.assertFalse(evl.evaluate_fault_run([finding("Y", "PASS")], corr_pass, "X")["scorable"])
        self.assertEqual(evl.evaluate_fault_run([finding("Y", "PASS")], corr_pass, "X")["clean_outcome"], "UNSCORABLE")

    def test_uint64_reversal_does_not_wrap(self):
        ev = make_ev(10)
        arr = np.array([np.iinfo(np.uint64).max - 5, 10, np.iinfo(np.uint64).max - 20], dtype=np.uint64)
        ev["timestamp_domains"] = {"robot_state/read_end": arr}
        findings = rp.probe_timestamps(ev)
        self.assertTrue(any(f["status"] == "FAIL" and f.get("clock_domain") == "robot_state/read_end" for f in findings))
        self.assertFalse(any(f["evidence"].get("max_delta", 0) == np.iinfo(np.uint64).max for f in findings))

    def test_int64_boundary_does_not_wrap(self):
        ev = make_ev(2)
        info = np.iinfo(np.int64)
        ev["timestamp_domains"] = {"robot_state/read_end": np.array([info.min, info.max], dtype=np.int64)}
        findings = rp.probe_timestamps(ev)
        self.assertTrue(all(np.isfinite(f["evidence"].get("max_delta") or 0) for f in findings))
        self.assertFalse(any(f["status"] == "FAIL" for f in findings if f.get("clock_domain") == "robot_state/read_end"))

    def test_continuity_not_assessed_on_nonfinite(self):
        ev = make_ev()
        ev["datasets"]["observation/robot_state/joint_positions"][3, 0] = np.nan
        f = rp.probe_joint_cartesian_continuity(ev)
        self.assertEqual(f["status"], "NOT_ASSESSED")
        self.assertEqual(rp.probe_numeric_finite(ev)["status"], "FAIL")

    def test_corruption_indices_not_truncated(self):
        ev = make_ev(2000)
        _, meta = corruptions.corrupt(ev, "missing_samples", "high", seed=9)
        self.assertEqual(len(meta["indices"]), 400)
        self.assertEqual(json.loads(json.dumps(meta["indices"])), meta["indices"])

    def test_freeze_probe_uses_precise_id_and_guards(self):
        ev = make_ev()
        ev["datasets"]["observation/robot_state/joint_positions"][:] = 0.0
        f = rp.probe_freeze_suspect(ev)
        self.assertEqual(f["check_id"], "ROBOT_JOINT_STATE_SEGMENT_PLATEAU")
        for bad in [np.empty((0, 7)), np.zeros((5,)), np.zeros((5, 7, 1))]:
            ev2 = make_ev(); ev2["datasets"]["observation/robot_state/joint_positions"] = bad
            self.assertEqual(rp.probe_freeze_suspect(ev2)["status"], "NOT_ASSESSED")
        ev2 = make_ev(); ev2["datasets"].pop("observation/robot_state/joint_positions")
        self.assertEqual(rp.probe_freeze_suspect(ev2)["status"], "NOT_ASSESSED")
        ev3 = make_ev(); ev3["datasets"]["observation/robot_state/joint_positions"][0, 0] = np.nan
        self.assertEqual(rp.probe_freeze_suspect(ev3)["status"], "NOT_ASSESSED")

    def test_timestamp_guards_empty_and_nx1(self):
        ev = make_ev(); ev["timestamp_domains"] = {"bad/empty": np.array([], dtype=np.int64), "bad/nx1": np.arange(10, dtype=np.int64).reshape(10, 1), "bad/str": np.array(["x"] * 5)}
        fs = rp.probe_timestamps(ev)
        self.assertTrue(all(f["status"] == "NOT_ASSESSED" for f in fs))
        self.assertEqual(len(fs), 3)
        self.assertTrue(all(f["status"] == "NOT_ASSESSED" for f in rp.probe_sampling_intervals(ev)))

    def test_exact_integer_timestamp_boundaries(self):
        cases = [
            (np.uint64, [np.iinfo(np.uint64).max - 1, np.iinfo(np.uint64).max], "PASS"),
            (np.uint64, [np.iinfo(np.uint64).max, np.iinfo(np.uint64).max - 1], "FAIL"),
            (np.int64, [np.iinfo(np.int64).max - 1, np.iinfo(np.int64).max], "PASS"),
            (np.int64, [np.iinfo(np.int64).max, np.iinfo(np.int64).max - 1], "FAIL"),
            (np.int64, [np.iinfo(np.int64).min, np.iinfo(np.int64).min + 1], "PASS"),
            (np.int64, [np.iinfo(np.int64).min + 1, np.iinfo(np.int64).min], "FAIL"),
        ]
        for dtype, vals, expected in cases:
            ev = make_ev(2); ev["timestamp_domains"] = {"robot_state/read_end": np.array(vals, dtype=dtype)}
            f = rp.probe_timestamps(ev)[0]
            self.assertEqual(f["status"], expected, (dtype, vals))
            if expected == "PASS":
                self.assertEqual(f["evidence"]["max_delta"], 1.0)
                self.assertEqual(f["evidence"]["min_delta"], 1.0)
            else:
                self.assertEqual(f["evidence"]["min_delta"], -1.0)

    def test_unknown_fault_rejected(self):
        with self.assertRaises(ValueError):
            corruptions.corrupt(make_ev(), "not_a_fault")


if __name__ == "__main__":
    unittest.main()
