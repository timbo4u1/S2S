#!/usr/bin/env python3
"""6B.6 — intra_window_splice detection-grid coverage audit.

Maps, for each supported window length, exactly which candidate
boundaries the v3/v4 evidence model can examine, and which splice
positions are unresolvable. Pure geometry — no detector runs on
holdout data.

Grid components (v3/v4, s2s_physics_v1_4_1/_v1_4_3):
  local scan : c in range(W, n-W+1, STRIDE), W=32, STRIDE=8
               -> needs c-W>=0 and c+W<=n  => c in [32, n-32]
  regime blk : BS=32 blocks at 0,32,64,... ; boundary block must
               have >=1 block strictly on each side
  jump scan  : c in range(48, n-48, STRIDE) -> jmp[c-1] evaluated
  local_at_jump: _local_score_at(c) needs c in [W, n-W]

Outputs splice_grid_coverage_6b6.json
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "splice_grid_coverage_6b6.json"
W, STRIDE, BS = 32, 8, 32


def grid(n):
    local_cs = list(range(W, n - W + 1, STRIDE))
    # regime: boundary block index bnd_block must have left_idx and
    # right_idx non-empty -> block index in [1, nblocks-1]
    blocks = list(range(0, n - BS + 1, BS))
    nblocks = len(blocks)
    regime_ok_blocks = list(range(1, nblocks)) if nblocks >= 3 else []
    # boundary 'c' maps to nearest block centre; approximate coverage
    # by the set of c whose nearest block centre is a valid block
    jump_cs = list(range(48, n - 48, STRIDE))
    return {
        "n": n,
        "n_blocks_32": nblocks,
        "local_scan_positions": local_cs,
        "local_scan_count": len(local_cs),
        "local_scan_min": local_cs[0] if local_cs else None,
        "local_scan_max": local_cs[-1] if local_cs else None,
        "regime_valid_block_centers":
            [blocks[b] + BS // 2 for b in regime_ok_blocks],
        "jump_scan_positions": jump_cs,
        "jump_scan_count": len(jump_cs),
        "min_n_for_any_local": 2 * W,
        "min_n_for_regime": 3 * BS - 1,   # need >=3 blocks -> n>=95? blocks=range(0,n-32+1,32): n=95->3 blocks? check
    }


def splice_position_coverage(n, splice_at):
    """Classify an injected splice boundary position."""
    g = grid(n)
    # local break needs a scan c within STRIDE/2 of splice_at AND
    # c in [W, n-W]
    local_cs = g["local_scan_positions"]
    nearest = min(local_cs, key=lambda c: abs(c - splice_at)) \
        if local_cs else None
    local_dist = abs(nearest - splice_at) if nearest is not None else None
    # regime: splice must fall in/near a boundary block with blocks
    # on both sides
    blocks = list(range(0, n - BS + 1, BS))
    nblocks = len(blocks)
    bidx = min(range(nblocks),
               key=lambda j: abs(blocks[j] + BS // 2 - splice_at)) \
        if nblocks else None
    regime_possible = (bidx is not None and 1 <= bidx <= nblocks - 2)
    # jump: needs a jump-scan centre whose +-24 window contains the
    # splice index and jmp index c-1 close enough to matter
    jump_cs = g["jump_scan_positions"]
    jump_covered = any(abs(c - splice_at) <= 24 for c in jump_cs)
    return {
        "splice_at": splice_at,
        "nearest_local_scan": nearest,
        "local_scan_distance": local_dist,
        "local_resolvable": local_dist is not None and local_dist <= STRIDE,
        "regime_boundary_possible": regime_possible,
        "boundary_block": bidx,
        "jump_scan_covered": jump_covered,
    }


def main():
    sizes = [64, 80, 96, 105, 112, 128, 150, 200, 256]
    report = {"grid_params": {"W": W, "STRIDE": STRIDE, "BS": BS},
              "window_sizes": {}}
    for n in sizes:
        g = grid(n)
        # mid-window splice at n//2
        cov = splice_position_coverage(n, n // 2)
        # scan every possible splice position 8..n-8 step 4
        positions = list(range(8, n - 7, 4))
        resolvable = sum(
            1 for p in positions
            if splice_position_coverage(n, p)["local_resolvable"])
        jump_cov = sum(
            1 for p in positions
            if splice_position_coverage(n, p)["jump_scan_covered"])
        report["window_sizes"][str(n)] = {
            **{k: v for k, v in g.items()
               if not isinstance(v, list)},
            "local_scan_count": g["local_scan_count"],
            "jump_scan_count": g["jump_scan_count"],
            "n_regime_boundary_blocks":
                len(g["regime_valid_block_centers"]),
            "mid_splice_coverage": cov,
            "splice_positions_tested": len(positions),
            "local_resolvable_fraction":
                resolvable / len(positions),
            "jump_covered_fraction": jump_cov / len(positions),
        }
    OUT.write_text(json.dumps(report, indent=1))
    for n, r in report["window_sizes"].items():
        print(f"n={int(n):4d} blocks={r['n_blocks_32']} "
              f"local_scan={r['local_scan_count']} "
              f"jump_scan={r['jump_scan_count']} "
              f"local_frac={r['local_resolvable_fraction']:.2f} "
              f"jump_frac={r['jump_covered_fraction']:.2f} "
              f"mid={r['mid_splice_coverage']}")


if __name__ == "__main__":
    main()
