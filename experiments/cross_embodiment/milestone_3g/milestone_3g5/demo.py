"""Milestone 3G.5 — reproducible external-consumer demonstration.

Runs the full contract flow against a relocated copy of the package:
open+verify -> resolve segment -> passport -> verdict -> restrictions
-> permitted retrieval via relocated source fixture -> chronology ->
no supported transition. Prints a transcript; does not modify the
original package.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g5 import client

PKG_SRC = (REPO / "experiments" / "cross_embodiment" / "milestone_3g" /
           "milestone_3g4" / "s2s_foundation_package")
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"
SEG = "pamap2:subject101:hand:w00009"
UC = "inertial_movement_pretraining"


def main():
    # relocate package + subject109 source fixture outside the repo
    tmp = Path(tempfile.mkdtemp(prefix="s2s_demo_"))
    pkg = tmp / "pkg"
    shutil.copytree(PKG_SRC, pkg)
    srcdir = tmp / "sources"
    srcdir.mkdir()
    # resolver over an externally relocated fixture subset
    for name in ("subject101.dat", "subject109.dat"):
        shutil.copyfile(PAMAP2_DIR / name, srcdir / name)
    resolver = lambda name: srcdir / name  # noqa: E731

    print("== 3G.5 independent consumer demonstration ==")
    print(f"package: {pkg}  (outside repo: {not str(pkg).startswith(str(REPO))})")

    c = client.IndependentClient.open(pkg)
    print(f"[1] opened; contract={c.metadata()['package_contract_version']}")
    v = c.verify_integrity()
    print(f"[2] integrity: {v['n_artifacts']} artifacts sha256-verified")

    p = c.passport(SEG)
    print(f"[3] resolved passport {SEG} "
          f"(subject={p['scope']['participant']}, "
          f"device={p['scope']['device']})")
    verdict = c.use_case_verdict(SEG, UC)
    print(f"[4] {UC} verdict: {verdict['verdict']}")
    inc = c.inclusion_status(SEG, UC)
    print(f"[5] bucket={inc['bucket']} restrictions={inc['restrictions']}")
    r = c.permitted_data(SEG, UC, source_resolver=resolver)
    print(f"[6] permitted_data: verdict={r['verdict']}, "
          f"source={r['source_pointer']['status']}")
    nb = c.observed_neighbors(SEG)
    print(f"[7] observed neighbors: {len(nb['outgoing'])} out / "
          f"{len(nb['incoming'])} in "
          f"(chronology only: {nb['semantics'][:40]}...)")
    at = c.action_transitions(SEG)
    print(f"[8] supported_edges={len(at['supported_edges'])}, "
          f"candidates={len(at['transition_candidates'])} "
          f"(candidates are hypotheses, not edges)")
    print("demonstration complete; PhysicsEngine internals not required")


if __name__ == "__main__":
    main()
