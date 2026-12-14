"""Milestone 3C evidence loading for robot diagnostic assessment.

Reuses the validated Milestone 3B HDF5 loader; does not modify source data.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

M3B = Path(__file__).resolve().parents[1] / "milestone_3b"
if str(M3B) not in sys.path:
    sys.path.insert(0, str(M3B))

import robot_probes as m3b_probes  # noqa: E402


def load_episode_evidence(h5_path: str, expected_rlds_steps: Optional[int] = None, episode_id: Optional[int] = None) -> Dict[str, Any]:
    ev = m3b_probes.load_h5_episode(h5_path)
    if episode_id is not None:
        ev["episode_id"] = episode_id
    if expected_rlds_steps is not None:
        ev["expected_rlds_steps"] = expected_rlds_steps
    return ev
