import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CE = ROOT / "experiments" / "cross_embodiment"
M3D = CE / "milestone_3d"
M3E1 = CE / "milestone_3e1"
M3E2 = CE / "milestone_3e2"
for p in (str(CE), str(M3D), str(M3E2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import aloha_adapter as aa
import assessment as ra
import evidence_contract as ec
import quality_schema as qs

DOWNLOADS = M3E1 / "downloads"
DATA_PARQUET = DOWNLOADS / "data" / "chunk-000" / "file-000.parquet"
EPISODES_PARQUET = DOWNLOADS / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
SHA = "a" * 64


TEST_URI = ("https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/resolve/"
            "7a752b39f7e69de7e38aee485a6bab07528a061a/data/chunk-000/file-000.parquet")


def load_ev(eid=0, **kw):
    args = dict(episode_id=eid, parquet_sha256=SHA, parquet_uri=TEST_URI)
    args.update(kw)
    return aa.load_aloha_episode(DATA_PARQUET, **args)


def assess(ev, eid=0):
    return ra.assess_evidence(ev, dataset_id=aa.DATASET_ID,
                              modality_names=tuple(sorted(ev["modality_availability"])),
                              report_id=f"aloha_ep{eid:03d}")


class AlohaLoadingTests(unittest.TestCase):
    """A/B: local parquet loading and population reconciliation."""

    @classmethod
    def setUpClass(cls):
        import pandas as pd
        cls.df = pd.read_parquet(DATA_PARQUET, columns=["episode_index"])
        cls.episode_ids = sorted(int(e) for e in cls.df["episode_index"].unique())

    def test_verify_input_hashes(self):
        hashes = aa.verify_input_hashes(DOWNLOADS, ["data/chunk-000/file-000.parquet",
                                                    "meta/episodes/chunk-000/file-000.parquet",
                                                    "meta/info.json"])
        self.assertEqual(len(hashes), 3)
        self.assertEqual(len(hashes["data/chunk-000/file-000.parquet"]), 64)
        with self.assertRaises((ValueError, FileNotFoundError)):
            aa.verify_input_hashes(DOWNLOADS, ["data/chunk-000/file-000.parquet"],
                                   manifest_path=M3E1 / "nonexistent_manifest.json")

    def test_episode_and_frame_reconciliation(self):
        self.assertEqual(len(self.episode_ids), 85)
        self.assertEqual(int(self.df["episode_index"].nunique()), 85)
        self.assertEqual(len(self.df), 127500)
        counts = self.df["episode_index"].value_counts()
        self.assertTrue((counts == 1500).all())

    def test_load_single_episode(self):
        ev = load_ev(0)
        self.assertEqual(ev["n_steps"], 1500)
        self.assertEqual(ev["acquisition_state"], "AVAILABLE")
        self.assertEqual(ev["episode_id"], 0)
        self.assertEqual(ev["observations"]["joint_state"].shape, (1500, 14))
        self.assertEqual(ev["commands"]["action"].shape, (1500, 14))
        self.assertEqual(ev["observations"]["effort"].shape, (1500, 14))


class AlohaFieldMappingTests(unittest.TestCase):
    """C-F: dimensions, motor ordering, obs/action separation, UNKNOWN semantics."""

    def test_exact_14d_mappings(self):
        ev = load_ev(1)
        for name, arr in (("joint_state", ev["observations"]["joint_state"]),
                          ("effort", ev["observations"]["effort"]),
                          ("action", ev["commands"]["action"])):
            self.assertEqual(arr.shape, (1500, 14), name)
            self.assertEqual(arr.dtype, np.float32, name)
        self.assertEqual(ev["field_descriptors"]["joint_state"]["expected_tail"], 14)
        self.assertEqual(ev["field_descriptors"]["effort"]["expected_tail"], 14)
        self.assertEqual(ev["field_descriptors"]["action"]["expected_tail"], 14)

    def test_motor_ordering_preserved(self):
        ev = load_ev(2)
        names = ev["field_semantics"]["motor_channel_names"]
        self.assertEqual(names, aa.MOTOR_NAMES)
        self.assertEqual(names[0], "left_waist")
        self.assertEqual(names[6], "left_gripper")
        self.assertEqual(names[7], "right_waist")
        self.assertEqual(names[13], "right_gripper")
        self.assertEqual(ev["field_semantics"]["gripper_channel_indices"], [6, 13])
        self.assertEqual(ev["field_semantics"]["channel_layout"].count("left"), 1)

    def test_observation_action_separation(self):
        ev = load_ev(3)
        self.assertIn("joint_state", ev["observations"])
        self.assertIn("effort", ev["observations"])
        self.assertIn("action", ev["commands"])
        self.assertNotIn("action", ev["observations"])
        self.assertIsNot(ev["observations"]["joint_state"], ev["commands"]["action"])
        self.assertEqual(ev["field_descriptors"]["action"]["role"], "command")
        self.assertEqual(ev["field_descriptors"]["joint_state"]["role"], "observation")

    def test_unknown_units_and_semantics(self):
        ev = load_ev(4)
        for name in ("joint_state", "effort", "action", "next_done"):
            self.assertEqual(ev["field_descriptors"][name]["units"], "UNKNOWN", name)
        self.assertIn("unresolved", ev["field_semantics"]["observation.effort"]["meaning"])
        self.assertIn("unverified", ev["field_semantics"]["action"]["meaning"])
        self.assertEqual(ev["field_semantics"]["units"], "UNKNOWN")
        self.assertEqual(ev["field_semantics"]["observation.state"]["direct_sensor_measurement"],
                         "NOT_ASSUMED")


class AlohaClockAndModalityTests(unittest.TestCase):
    """G-K, M: timestamps, resets, camera modalities, partial acquisition."""

    def test_timestamp_monotonic_within_episodes(self):
        for eid in (0, 42, 84):
            ev = load_ev(eid)
            ts = ev["timestamp_domains"]["robot_state/episode_elapsed_s"]
            d = np.diff(np.asarray(ts, dtype=np.float64))
            self.assertTrue(bool((d > 0).all()), f"episode {eid}")
            self.assertAlmostEqual(float(ts[0]), 0.0, places=6)
            self.assertAlmostEqual(float(ts[-1]), 29.98, places=2)

    def test_timestamp_reset_between_episodes(self):
        firsts = []
        for eid in (0, 1, 2, 50, 84):
            ev = load_ev(eid)
            ts = np.asarray(ev["timestamp_domains"]["robot_state/episode_elapsed_s"])
            firsts.append(float(ts[0]))
        self.assertTrue(all(f == 0.0 for f in firsts))
        self.assertEqual(ev["clock_domains"], ["robot_state/episode_elapsed_s"])

    def test_three_independent_camera_modalities(self):
        ev = load_ev(5)
        cams = [k for k in ev["modality_availability"] if k.startswith("camera_")]
        self.assertEqual(len(cams), 3)
        for cam in aa.CAMERA_STREAMS:
            self.assertIn(f"camera_{cam}", ev["modality_availability"])
            self.assertEqual(ev["modality_availability"][f"camera_{cam}"], "RAW_UNAVAILABLE")
            self.assertEqual(ev["field_semantics"]["camera_streams"][cam]["clock"],
                             "independent_video_clock")
            self.assertEqual(ev["field_semantics"]["camera_streams"][cam]["dataset_level_availability"],
                             "PARTIAL")
            self.assertEqual(ev["field_semantics"]["camera_streams"][cam]["episode_level_availability"],
                             "RAW_UNAVAILABLE")
            self.assertEqual(ev["field_semantics"]["camera_streams"][cam]["sync_mapping_to_robot_clock"],
                             "NONE_VERIFIED")

    def test_partial_video_acquisition_not_overclaimed(self):
        ev = load_ev(6)
        self.assertEqual(ev["modality_availability"]["parquet_robot_state_action"], "AVAILABLE")
        self.assertTrue(all(v == "RAW_UNAVAILABLE" for k, v in ev["modality_availability"].items()
                            if k.startswith("camera_")))
        cov = ev["field_semantics"]["video_acquisition_coverage"]
        self.assertEqual(cov["dataset_level"], "PARTIAL")
        self.assertEqual(cov["declared_remote_video_files"], 6)
        self.assertEqual(cov["local_video_files"],
                         ["videos/observation.images.cam_left_wrist/chunk-000/file-001.mp4"])
        self.assertEqual(cov["episode_mapping"], "UNMAPPED")
        self.assertEqual(ev["camera_clock_domains"], [])
        r = assess(ev, 6)
        cam_checks = [c for c in r.checks if c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"]
        self.assertFalse(any(c.clock_domain for c in cam_checks))

    def test_camera_robot_alignment_not_assessed(self):
        ev = load_ev(7)
        r = assess(ev, 7)
        for c in r.checks:
            if c.check_id in {"ROBOT_CAMERA_TIMESTAMP_INTEGRITY", "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"}:
                self.assertNotIn("camera", str(c.clock_domain))
        self.assertFalse(any("cam_" in str(c.clock_domain) for c in r.checks))
        self.assertEqual(ev["field_semantics"]["camera_streams"]
                         ["observation.images.cam_high"]["sync_mapping_to_robot_clock"],
                         "NONE_VERIFIED")

    def test_explicit_camera_timestamp_not_assessed_finding(self):
        ev = load_ev(14)
        r = assess(ev, 14)
        r = aa.with_camera_timestamp_finding(r)
        cam = [c for c in r.checks if c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"]
        self.assertEqual(len(cam), 1)
        c = cam[0]
        self.assertEqual(c.status, "NOT_ASSESSED")
        self.assertEqual(c.domain, "ROBOT")
        self.assertEqual(c.scope, "EPISODE")
        self.assertIsNone(c.clock_domain)
        self.assertEqual(c.not_assessed_reason, "NO_EPISODE_MAPPED_CAMERA_TIMESTAMPS")
        self.assertIn("synchronization", c.explanation)
        self.assertEqual(ra.episode_report_status(r), "PASS")
        r2 = aa.with_camera_timestamp_finding(r)
        self.assertEqual(len([c for c in r2.checks
                              if c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"]), 1)
        rt = qs.AssessmentReport.from_json(r.to_json())
        self.assertEqual(rt.to_dict(), r.to_dict())

    def test_missing_episode_raw_unavailable(self):
        ev = aa.load_aloha_episode(DATA_PARQUET, episode_id=999, parquet_sha256=SHA)
        self.assertFalse(ev["available"])
        self.assertEqual(ev["acquisition_state"], "RAW_UNAVAILABLE")
        self.assertEqual(ev["n_steps"], 0)
        self.assertEqual(ev["modality_availability"]["parquet_robot_state_action"],
                         "RAW_UNAVAILABLE")
        self.assertTrue(all(v == "RAW_UNAVAILABLE" for k, v in ev["modality_availability"].items()
                            if k.startswith("camera_")))
        r = assess(ev, 999)
        self.assertEqual(ra.episode_report_status(r), "RAW_UNAVAILABLE")


class AlohaValidationAndSerializationTests(unittest.TestCase):
    """L, N, O: malformed inputs and deterministic output."""

    def test_malformed_descriptor_rejected(self):
        ev = load_ev(8)
        ev["field_descriptors"]["joint_state"]["expected_tail"] = -1
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        ev = load_ev(8)
        ev["field_descriptors"]["joint_state"]["units"] = "   "
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)
        ev = load_ev(8)
        del ev["observations"]["effort"]
        ec.validate_normalized_evidence(ev)

    def test_sample_aligned_shape_enforced(self):
        ev = load_ev(9)
        ev["observations"]["joint_state"] = np.zeros((1499, 14), dtype=np.float32)
        with self.assertRaises(ValueError):
            ec.validate_normalized_evidence(ev)

    def test_serialization_round_trip(self):
        ev = load_ev(10)
        r = assess(ev, 10)
        r2 = qs.AssessmentReport.from_json(r.to_json())
        self.assertEqual(r2.to_dict(), r.to_dict())

    def test_deterministic_output(self):
        ev1 = load_ev(11)
        ev2 = load_ev(11)
        ev2 = dict(reversed(list(ev2.items())))
        ev2["observations"] = dict(reversed(list(ev2["observations"].items())))
        self.assertEqual(assess(ev1, 11).to_json(), assess(ev2, 11).to_json())
        self.assertEqual(assess(load_ev(11), 11).to_json(), assess(load_ev(11), 11).to_json())

    def test_generic_diagnostics_classification(self):
        ev = load_ev(12)
        r = assess(ev, 12)
        statuses = {c.check_id: c.status for c in r.checks}
        self.assertEqual(statuses["ROBOT_CONTAINER_INTEGRITY"], "PASS")
        self.assertEqual(statuses["ROBOT_NUMERIC_FINITE"], "PASS")
        self.assertEqual(statuses["ROBOT_SCHEMA_DIMENSIONS"], "PASS")
        self.assertEqual(statuses["ROBOT_STATE_AVAILABILITY"], "PASS")
        self.assertEqual(statuses["ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"], "PASS")
        self.assertEqual(statuses["ROBOT_SEQUENCE_LENGTH_COMPATIBILITY"], "NOT_ASSESSED")
        self.assertEqual(statuses["ROBOT_JOINT_CARTESIAN_CONTINUITY"], "NOT_ASSESSED")
        self.assertEqual(statuses["ROBOT_JOINT_STATE_SEGMENT_PLATEAU"], "NOT_ASSESSED")
        self.assertEqual(statuses["ROBOT_SAMPLING_INTERVAL"], "NOT_ASSESSED")


class AlohaInputValidationTests(unittest.TestCase):
    """Strict normalize_aloha_evidence input validation."""

    def _base(self, **over):
        ev = {"available": True, "n_steps": 3,
              "datasets": {"timestamp": np.arange(3, dtype=np.float32)}}
        ev.update(over)
        return ev

    def test_non_dict_rejected(self):
        for bad in (None, [], "x", 5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                aa.normalize_aloha_evidence(bad, episode_id=0, parquet_path="p")

    def test_missing_required_keys_rejected(self):
        for missing in ("available", "n_steps"):
            ev = self._base(); del ev[missing]
            with self.assertRaises(ValueError, msg=missing):
                aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p")

    def test_available_type_strict(self):
        for bad in ("false", "true", 1, 0, None, "yes", [True]):
            ev = self._base(available=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p")

    def test_n_steps_type_strict(self):
        for bad in (True, False, "1500", "3", 1.5, 3.0, -1, None, [3], {"n": 3}):
            ev = self._base(n_steps=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p")

    def test_datasets_type_strict(self):
        for bad in ("x", [1], 5):
            ev = self._base(datasets=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p")

    def test_unavailable_payload_rejected(self):
        ev = {"available": False, "n_steps": 0,
              "datasets": {"timestamp": np.zeros(3)}}
        with self.assertRaises(ValueError):
            aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p")
        ev = {"available": False, "n_steps": 2}
        with self.assertRaises(ValueError):
            aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p")
        ev = {"available": False, "n_steps": 0, "error": "missing"}
        out = aa.normalize_aloha_evidence(ev, episode_id=0, parquet_path="p",
                                          parquet_sha256=SHA)
        self.assertEqual(out["acquisition_state"], "RAW_UNAVAILABLE")

    def test_valid_inputs_accepted(self):
        out = aa.normalize_aloha_evidence(self._base(), episode_id=0,
                                          parquet_path="data/chunk-000/file-000.parquet",
                                          parquet_sha256=SHA)
        self.assertEqual(out["n_steps"], 3)
        self.assertEqual(out["source"]["path"], "data/chunk-000/file-000.parquet")
        out = aa.normalize_aloha_evidence(
            {"available": True, "n_steps": 0, "datasets": {}}, episode_id=0,
            parquet_path="p", parquet_sha256=SHA)
        self.assertEqual(out["acquisition_state"], "PARTIAL")

    def test_source_provenance_portable(self):
        ev = load_ev(15)
        self.assertEqual(ev["source"]["path"], "data/chunk-000/file-000.parquet")
        self.assertNotIn("/Users/", ev["source"]["path"])
        self.assertIn("revision", ev["source"])
        self.assertTrue(ev["source"]["uri"].startswith("https://huggingface.co/"))
        self.assertEqual(len(ev["source"]["sha256"]), 64)
        ref = ev["locators"]["source_refs"][0]
        self.assertEqual(ref["path"], "data/chunk-000/file-000.parquet")
        self.assertIn("uri", ref)

    def test_droid_adapter_unchanged(self):
        import hashlib
        manifest = json.loads((M3D / "reproducibility_manifest.json").read_text())
        want = manifest["module_sha256"]["droid_adapter.py"]
        actual = hashlib.sha256((M3D / "droid_adapter.py").read_bytes()).hexdigest()
        self.assertEqual(actual, want)


class AlohaIndependenceTests(unittest.TestCase):
    """P: no DROID coupling in the ALOHA adapter."""

    def test_no_droid_references(self):
        src = (M3E2 / "aloha_adapter.py").read_text().lower()
        for forbidden in ("droid", "milestone_3b", "robot_probes", "h5_path", "hdf5",
                          "rlds"):
            self.assertNotIn(forbidden, src)
        self.assertNotIn("droid_adapter", src)

    def test_no_droid_field_names(self):
        ev = load_ev(13)
        blob = json.dumps({k: v for k, v in ev["field_semantics"].items()
                           if k != "camera_streams"}).lower()
        for name in ("joint_positions", "joint_velocities", "cartesian_position",
                     "motor_torques", "joint_torques", "controller_success",
                     "skip_action", "gripper_position"):
            self.assertNotIn(name, blob)
        self.assertIn("joint_state", ev["observations"])


if __name__ == "__main__":
    unittest.main()
