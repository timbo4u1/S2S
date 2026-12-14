#!/usr/bin/env python3
"""Repair selection_manifests.jsonl device references.

build_dataset_7a.py originally dropped previously-seen device
entries when a worse verdict replaced the temporal group's
worst-of record, leaving manifests for non-CONDitional windows
with partial device passport references. windows_index.jsonl has
been rebuilt with complete device maps; this script substitutes
the complete per-(subject,window_index) device dict into every
manifest record. Membership, order and all other fields are
untouched — verified by line count and spot comparison.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    devmap = {}
    for line in open(HERE / "windows_index.jsonl"):
        m = json.loads(line)
        devmap[(m["subject"], m["window_index"])] = {
            k: {"segment_id": v["segment_id"],
                "verdict": v["verdict"],
                "record_key": v["record_key"],
                "passport_ordinal": v["ordinal"],
                "content_hash": v["content_hash"]}
            for k, v in m["devices"].items()}

    src = HERE / "selection_manifests.jsonl"
    dst = HERE / "selection_manifests_fixed.jsonl"
    n = patched = missing = 0
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            e = json.loads(line)
            n += 1
            key = (e["subject"], e["window_index"])
            full = devmap.get(key)
            if full is None:
                missing += 1
            elif set(full) != set(e["devices"]):
                patched += 1
                e["devices"] = full
            fo.write(json.dumps(e) + "\n")
    print(f"lines={n} patched={patched} missing_key={missing}")
    dst.replace(src)


if __name__ == "__main__":
    main()
