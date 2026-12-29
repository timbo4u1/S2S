# Data Sources

| dataset | revision | contents used | licence |
|---|---|---|---|
| `lerobot/pusht_keypoints` (PushT, LeRobot v3.0) | commit `ace8c161a68bc025c21a5f29f85b86a9a2c5e64b` | `data/chunk-000/file-000.parquet` SHA-256 `8b4d978eeeb99254ddead01e79ee70d95a0416e27438ca9438c89a1682598ae0` + `meta/` (206 eps / 25,650 rows / 10 fps; state-only, **no videos**) | see dataset card |
| `s-choi/static_aloha_3_cams_lerobot_3.0` (ALOHA, LeRobot v3.0) | HF commit `31be47294e0d65f47290b2823c285b0e3265118f` | `data/chunk-000/file-000.parquet` SHA-256 `07837875cbfc560b45ddb981b5a00fd21d2202b0b8068b8221d8cf5e4f4477bc` + `meta/` (825 eps / 501,850 rows / 50 fps; **parquet only, no videos**) | **Apache-2.0** |

Retrieval: `https://huggingface.co/datasets/<name>/resolve/<commit>/<path>`

No dataset files or row excerpts are redistributed in this
repository. `scripts/extract_episode_708.py` extracts ALOHA episode
708 rows on the user's own machine after SHA-256 verification.

## Software

- `s2s-admission` 0.2.0rc1 — wheel SHA-256
  `eea52ac32d0814917ddf116c1e7baab809e095d4944eb7d1761b024e3eb3f4f3`.
  BUSL-1.1 (same licence as this repository). **Not redistributed**;
  see `REPRODUCIBILITY.md` for the source-build path.
- `gym-pusht` 0.1.8, `gymnasium` 1.4.0, `torch` 2.7.1 — see
  `requirements-lock.txt`.

## Attribution

PushT experiments used the LeRobot `pusht_keypoints` dataset;
ALOHA audit used `s-choi/static_aloha_3_cams_lerobot_3.0` (Apache-2.0,
© respective authors). S2S is (c) Timur Davkarayev, BSL-1.1.
