#!/usr/bin/env python3
"""Consumer remediation 7A.1 — row_bounds_state contract fix.

ROOT CAUSE (proven in CONSUMER_ROW_BOUNDS_AUDIT_7A1.md):

The frozen selection producer (3g.2.selection.v3.2.2,
``_sample_coverage_v3_2_2``) classifies row-bound evidence into
{absent, null, partial, present, invalid}. ``present`` is its
strongest state and — because ``coverage_ok`` requires zero
problems — ``present`` + ``coverage_ok=True`` +
``row_bounds_valid=True`` + ``coverage_basis=
sample_count_and_row_span`` means exactly what the 3g.4.3+
consumer contract calls ``row_bounds_state='valid'``.

The strict gate in consumer.py requires the literal string
``"valid"``, a value NO v3.2.x producer ever emits. Producer and
consumer test suites each passed against disjoint assumptions
(producer tests assert "present"; consumer tests inject
synthetic "valid"), so exact-row retrieval has been impossible
for every record in every 3g.4.3+ package.

This module is a BACKWARD-COMPATIBLE successor consumer. It
changes exactly one check: the row_bounds_state requirement now
accepts the producer's real validated state ``"present"`` (and
keeps accepting ``"valid"`` for forward compatibility) WHILE
still requiring literal-True coverage_ok, row_bounds_valid,
row_index_basis_valid, coverage_basis
'sample_count_and_row_span' and row_index_basis
'parsed_row_index'. Every other field, every other gate
(verdicts, restrictions, member authorization, integrity,
source-hash verification, row extraction) is inherited
unchanged. Fail-closed semantics are preserved: absent, null,
partial, invalid, unknown or non-Boolean values still deny.

Dispatch is explicit: FoundationPackage.open() on any package
still yields the ORIGINAL consumer (3G.4.6 byte-for-byte
behavior preserved); callers opt into this remediation by
instantiating FoundationPackageRowBoundsFix.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consumer import (  # noqa: E402
    FoundationPackage, PackageError)

CONSUMER_REVISION = "3g.4.7-rowbounds-fix"
PACKAGE_CONTRACT_SUCCESSOR = "3g.4.7"
ACCEPTED_BOUNDS_STATES = ("present", "valid")

# Documented row_bounds_state semantics (producer contract
# 3g.2.selection.v3.2.x, _sample_coverage_v3_2_2):
#   absent   — neither row_start nor row_end_exclusive present
#   null     — both keys present with explicit null values
#   partial  — exactly one bound present
#   present  — both bounds present AND all consistency checks
#              passed when coverage_ok=True (integer, >=0,
#              end>start, span==n_samples); may coexist with
#              problems only when coverage_ok=False, which the
#              gate rejects earlier
#   invalid  — bounds present but malformed (null/non-integer)
#   valid    — reserved/forward-compatible label for the same
#              validated evidence (no v3.2.x producer emits it)
# This consumer accepts {"present","valid"} ONLY in combination
# with literal coverage_ok=True, row_bounds_valid=True,
# coverage_basis="sample_count_and_row_span",
# row_index_basis="parsed_row_index" and
# row_index_basis_valid=True. Every other state denies.


class FoundationPackageRowBoundsFix(FoundationPackage):
    """3G.4.6 consumer with the row_bounds_state enum corrected
    to the producer's actual validated state."""

    CONSUMER_REVISION = CONSUMER_REVISION

    @staticmethod
    def _coverage_retrieval_gate_strict(
            coverage) -> "object":
        """Same fail-closed gate as consumer.py, with the
        row_bounds_state check corrected for the real producer
        enum. 'present' is accepted ONLY because every other
        required field is still demanded literally."""
        detail = {"coverage_basis": coverage.get("coverage_basis"),
                  "coverage_ok": coverage.get("coverage_ok"),
                  "row_bounds_state":
                      coverage.get("row_bounds_state"),
                  "row_bounds_valid":
                      coverage.get("row_bounds_valid"),
                  "row_index_basis":
                      coverage.get("row_index_basis"),
                  "row_index_basis_valid":
                      coverage.get("row_index_basis_valid")}

        def err(code, msg):
            return FoundationPackage._retrieval_error(
                code, msg, detail=detail)

        basis = coverage.get("coverage_basis")
        if basis is None:
            return err("COVERAGE_BASIS_MISSING",
                       "coverage_basis absent; exact retrieval "
                       "denied (fail closed)")
        if basis == "sample_count_only":
            return err("ROW_SPAN_UNAVAILABLE",
                       "coverage_basis is sample_count_only: valid "
                       "sample count but row bounds unavailable; "
                       "exact row retrieval impossible")
        if basis == "invalid":
            return err("COVERAGE_INVALID",
                       "coverage evidence is invalid; exact "
                       "retrieval denied")
        if basis != "sample_count_and_row_span":
            return err("COVERAGE_BASIS_UNKNOWN",
                       f"unknown coverage_basis {basis!r}; exact "
                       "retrieval denied (fail closed)")
        if coverage.get("coverage_ok") is not True:
            return err("COVERAGE_INVALID",
                       "coverage_ok is not literal True; exact "
                       "retrieval denied")
        if coverage.get("row_bounds_valid") is not True:
            return err("ROW_BOUNDS_UNAVAILABLE",
                       "row_bounds_valid is not literal True "
                       f"({coverage.get('row_bounds_valid')!r}); "
                       "exact row-span retrieval impossible")
        rbs = coverage.get("row_bounds_state")
        if rbs not in ACCEPTED_BOUNDS_STATES:
            return err("ROW_BOUNDS_UNAVAILABLE",
                       f"row_bounds_state {rbs!r} is not a "
                       "validated state "
                       f"{ACCEPTED_BOUNDS_STATES}; exact "
                       "retrieval denied")
        rib = coverage.get("row_index_basis")
        if rib != "parsed_row_index":
            return err("ROW_INDEX_BASIS_UNSUPPORTED",
                       f"row_index_basis {rib!r} unsupported; "
                       "exact retrieval undefined")
        if coverage.get("row_index_basis_valid") is not True:
            return err("ROW_INDEX_BASIS_UNSUPPORTED",
                       "row_index_basis_valid is not literal True; "
                       "exact retrieval denied")
        return None


def open_rowbounds_fixed(path, verify: bool = True
                         ) -> FoundationPackageRowBoundsFix:
    """Explicit opt-in opener for the remediated consumer.
    ``open`` is a classmethod, so calling it on the subclass
    binds ``cls`` correctly and runs identical manifest,
    schema, source-pointer and integrity validation."""
    return FoundationPackageRowBoundsFix.open(path, verify=verify)
