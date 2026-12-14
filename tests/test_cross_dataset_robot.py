"""Milestone 3E.3 cross-dataset validation tests (DROID + ALOHA + synthetic topology)."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CE = ROOT / "experiments" / "cross_embodiment"
M3D = CE / "milestone_3d"
M3E2 = CE / "milestone_3e2"
M3E3 = CE / "milestone_3e3"
for p in (str(CE), str(M3D), str(M3E2), str(M3E3)):
    if p not in sys.path:
        sys.path.insert(0, p)

import assessment as ra
import evidence_contract as ec
import quality_schema as qs
import droid_adapter
import aloha_adapter as aa

DROID_REPORTS = M3D / "outputs" / "reports"
ALOHA_REPORTS = M3E2 / "outputs" / "reports"
ALOHA_PARQUET = CE / "milestone_3e1" / "downloads" / "data" / "chunk-000" / "file-000.parquet"
SHA = "a" * 64


def _load_reports(d):
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("ep_*.json"))}


def make_third_topology_ev(n=30, ep=0):
    """Synthetic fixture: 5-dim topology unlike DROID(7) or ALOHA(14)."""
    ev = ec.base_evidence(
        episode_id=ep, available=True, acquisition_state="AVAILABLE", n_steps=n,
        source={"adapter": "synthetic_third", "adapter_version": "1.0",
                "dataset_id": "synthetic_fixture", "source_id": "syn-ep-0"})
    rng = np.random.RandomState(0)
    ev["observations"] = {"arm_state": rng.randn(n, 5).astype(np.float32)}
    ev["commands"] = {"arm_goal": rng.randn(n, 5).astype(np.float32)}
    ev["timestamp_domains"] = {"joint_bus/monotonic": np.arange(n, dtype=np.int64) * 20_000_000}
    ev["clock_domains"] = ["joint_bus/monotonic"]
    ev["clock_roles"] = {"joint_bus/monotonic": "robot_state"}
    ev["field_semantics"] = {"clock_domains": {"joint_bus/monotonic": {"units": "ns_inferred", "role": "robot_state"}}}
    ev["field_descriptors"] = {
        "arm_state": {"role": "observation", "required": True, "expected_tail": 5,
                      "units": "UNKNOWN", "semantics": "synthetic_state", "source": "SYNTH"},
        "arm_goal": {"role": "command", "required": False, "expected_tail": 5,
                     "units": "UNKNOWN", "semantics": "synthetic_goal", "source": "SYNTH"},
    }
    ev["modality_availability"] = {"synthetic_bus": "AVAILABLE"}
    return ev


class FrozenInfrastructureTests(unittest.TestCase):
    def test_shared_module_hashes(self):
        expected = {
            "evidence_contract.py": "cbc0e93eeb145843ad628c042eaf4705bdac0b1e631d856fc9bd353e47850956",
            "generic_checks.py": "9cc909e1df3b958ee0870b1ff51a177bfa8d6c2ad989ed7fa90c4a606a8d6d51",
            "assessment.py": "8663def21570e7beb325b4ae1614acaf6ad9176427f6c4bc4311c0bb66684166",
            "droid_adapter.py": "351cf2efdaac841966062d39037c9de18aaab89763d9e2c2e0f8b629b9b4c95d",
            "aloha_adapter.py": "ca1e48adbad29b205e0a56916e8efd0cbe82fedb94532c177fbe465208fdf2b1",
        }
        for rel, want in expected.items():
            p = M3D / rel if rel != "aloha_adapter.py" else M3E2 / rel
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(actual, want, rel)
        qs_hash = hashlib.sha256((CE / "quality_schema.py").read_bytes()).hexdigest()
        self.assertEqual(qs_hash, "2374fd94d7b43aa5b49d895cfc18628b5cb84688e40146ae0062de09b09758ca")

    def test_engine_has_no_dataset_adapter_imports(self):
        for mod in ("generic_checks.py", "assessment.py", "evidence_contract.py"):
            src = (M3D / mod).read_text()
            self.assertNotIn("droid_adapter", src)
            self.assertNotIn("aloha_adapter", src)
            self.assertNotIn("PhysicsEngine", src)
            self.assertNotIn("physics", src.lower())
        self.assertNotIn("score", (M3D / "assessment.py").read_text().lower().replace("not_assessed", ""))


class ReportSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.droid = _load_reports(DROID_REPORTS)
        cls.aloha = _load_reports(ALOHA_REPORTS)

    def test_droid_status_counts_and_warnings(self):
        from collections import Counter
        eps = {int(k[3:]): v for k, v in self.droid.items()}
        counts = Counter()
        warn = []
        for eid, rep in eps.items():
            st = rep["acquisition_availability"]
            if st == "RAW_UNAVAILABLE":
                counts["RAW_UNAVAILABLE"] += 1
            elif any(c["status"] == "FAIL" for c in rep["checks"]):
                counts["FAIL"] += 1
            elif any(c["status"] == "WARNING" for c in rep["checks"]):
                counts["WARNING"] += 1
            elif any(c["status"] == "PASS" and c["check_id"] != "ROBOT_CONTAINER_INTEGRITY"
                     for c in rep["checks"]):
                counts["PASS"] += 1
            else:
                counts["NOT_ASSESSED"] += 1
        self.assertEqual(dict(counts), {"PASS": 76, "WARNING": 4,
                                        "RAW_UNAVAILABLE": 20})
        summary = json.loads((M3D / "outputs" / "robot_assessment_summary.json").read_text())
        self.assertEqual(len(summary["warning_or_fail_findings"]), 8)

    def test_aloha_population_and_honesty(self):
        self.assertEqual(len(self.aloha), 85)
        rep = self.aloha["ep_000"]
        self.assertEqual(rep["record"]["sample_count"], 1500)
        self.assertEqual(rep["record"]["embodiment"], "ROBOT")
        mods = rep["modality_availability"]
        self.assertEqual(mods["parquet_robot_state_action"], "AVAILABLE")
        self.assertTrue(all(v == "RAW_UNAVAILABLE" for k, v in mods.items()
                            if k.startswith("camera_")))
        cam = [c for c in rep["checks"] if c["check_id"] == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"]
        self.assertEqual(len(cam), 1)
        self.assertEqual(cam[0]["status"], "NOT_ASSESSED")
        self.assertIsNone(cam[0]["clock_domain"])
        prov = rep["record"]["provenance"]
        self.assertEqual(prov["source"]["path"], "data/chunk-000/file-000.parquet")
        self.assertIn("revision", prov["source"])
        self.assertEqual(prov["field_descriptors"]["joint_state"]["units"], "UNKNOWN")

    def test_no_vacuous_pass(self):
        for name, rep in (list(self.droid.items())[:10] + list(self.aloha.items())[:10]):
            if rep["acquisition_availability"] == "RAW_UNAVAILABLE":
                continue
            self.assertTrue(any(c["status"] == "PASS" and c["check_id"] != "ROBOT_CONTAINER_INTEGRITY"
                                for c in rep["checks"]), name)
        # every report must contain at least one NOT_ASSESSED (nothing is fully assessed)
        for name, rep in self.aloha.items():
            self.assertTrue(any(c["status"] == "NOT_ASSESSED" for c in rep["checks"]), name)

    def test_report_round_trip_both_datasets(self):
        for rep in list(self.droid.values())[:5] + list(self.aloha.values())[:5]:
            r2 = qs.AssessmentReport.from_json(json.dumps(rep))
            self.assertEqual(r2.to_dict(), rep)


class CrossDatasetConsistencyTests(unittest.TestCase):
    def test_same_supported_diagnostics_pass_on_both(self):
        for eid in (0, 1):
            ev = aa.load_aloha_episode(ALOHA_PARQUET, episode_id=eid,
                                       parquet_sha256=SHA, parquet_uri="u")
            r = ra.assess_evidence(ev, dataset_id=aa.DATASET_ID)
            st = {c.check_id: c.status for c in r.checks}
            for cid in ("ROBOT_CONTAINER_INTEGRITY", "ROBOT_NUMERIC_FINITE",
                        "ROBOT_SCHEMA_DIMENSIONS", "ROBOT_STATE_AVAILABILITY",
                        "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"):
                self.assertEqual(st[cid], "PASS", (eid, cid))

    def test_missing_modality_and_acquisition_states(self):
        ev = aa.load_aloha_episode(ALOHA_PARQUET, episode_id=999, parquet_sha256=SHA)
        self.assertEqual(ev["acquisition_state"], "RAW_UNAVAILABLE")
        self.assertEqual(ev["modality_availability"]["parquet_robot_state_action"],
                         "RAW_UNAVAILABLE")
        ev2 = aa.load_aloha_episode(ALOHA_PARQUET, episode_id=0, parquet_sha256=SHA)
        self.assertEqual(ev2["acquisition_state"], "AVAILABLE")

    def test_deterministic_serialization_both(self):
        ev = aa.load_aloha_episode(ALOHA_PARQUET, episode_id=3, parquet_sha256=SHA)
        r1 = ra.assess_evidence(ev, dataset_id=aa.DATASET_ID, report_id="x")
        ev2 = aa.load_aloha_episode(ALOHA_PARQUET, episode_id=3, parquet_sha256=SHA)
        r2 = ra.assess_evidence(ev2, dataset_id=aa.DATASET_ID, report_id="x")
        self.assertEqual(r1.to_json(), r2.to_json())
        d = _load_reports(DROID_REPORTS)["ep_000"]
        r3 = qs.AssessmentReport.from_json(json.dumps(d))
        self.assertEqual(r3.to_json(), json.dumps(d, sort_keys=True))


class ThirdTopologyTests(unittest.TestCase):
    def test_synthetic_topology_assesses(self):
        ev = make_third_topology_ev()
        ec.validate_normalized_evidence(ev)
        r = ra.assess_evidence(ev, dataset_id="synthetic_fixture",
                               modality_names=("synthetic_bus",))
        st = {c.check_id: c.status for c in r.checks}
        self.assertEqual(st["ROBOT_CONTAINER_INTEGRITY"], "PASS")
        self.assertEqual(st["ROBOT_NUMERIC_FINITE"], "PASS")
        self.assertEqual(st["ROBOT_SCHEMA_DIMENSIONS"], "PASS")
        self.assertEqual(st["ROBOT_STATE_AVAILABILITY"], "PASS")
        self.assertEqual(st["ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"], "PASS")
        self.assertEqual(r.record.source_type, "ROBOT_MIXED_OBSERVATION_COMMAND")
        self.assertEqual(ra.episode_report_status(r), "PASS")
        # dimension check actually used the 5-dim descriptor, not a fixed assumption
        bad = make_third_topology_ev()
        bad["observations"]["arm_state"] = np.zeros((30, 6), dtype=np.float32)
        ec.validate_normalized_evidence(bad)  # first dim still matches n_steps
        rbad = ra.assess_evidence(bad, dataset_id="synthetic_fixture")
        stb = {c.check_id: c.status for c in rbad.checks}
        self.assertEqual(stb["ROBOT_SCHEMA_DIMENSIONS"], "FAIL")


if __name__ == "__main__":
    unittest.main()
