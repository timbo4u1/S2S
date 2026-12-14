# S2S Hardening — Phase 1 Report: Package Safety and Data Integrity

Scope: Priority-1 audit findings only (package construction, path
traversal/symlink protection, verification state, SOURCE_POINTERS
pinning, absolute-path export hygiene, false-positive path test).
Phases 2–4 not started. Branch `feat/cross-embodiment-mmfit-3f2b` @
`07bf577fa`; no Git actions taken.

## 1. Defects corrected

### A. Unsafe package construction — `milestone_3g4/builder.py`

Before: `build_package(dest)` executed `shutil.rmtree(dest)` on any
caller-supplied path that existed — arbitrary recursive deletion.

After:
- Explicit permitted output root: `ALLOWED_OUTPUT_ROOT` = the
  `milestone_3g4/` module directory (overridable via `allowed_root`
  for tests). `_validate_dest` resolves the destination and requires
  it to be **strictly inside** that root; symlink destinations and
  symlinked ancestors are rejected (`UNSAFE_DESTINATION`,
  `DESTINATION_OUTSIDE_ROOT`, `DESTINATION_PARENT_MISSING`) **before
  any filesystem mutation**.
- Build now happens in a `tempfile.mkdtemp` sibling directory; the
  finished package is fully verified (consumer `open(verify=True)` +
  `export.find_absolute_paths` audit) before publishing.
- Publishing is rename-based: an existing destination is first
  renamed to a `.replaced-N` sibling backup, the verified temp
  package is renamed into place, re-verified, and only then is the
  backup removed. On any failure the backup is restored — a failed
  replacement can never destroy the last good package.
- Overwrite is explicit: `overwrite=False` (default) raises
  `PACKAGE_EXISTS` on an existing destination.
- No code path recursively deletes a caller-supplied directory; the
  only `rmtree` calls target directories this module created.

### B. Path traversal / symlink protection — `consumer.py`, `client.py`

Before: `_safe_join`/`_safe_path` rejected absolute paths and `..`
but did not check containment after resolution or symlink components;
a symlinked artifact inside the package could escape the root.

After (both consumers, identical policy):
- Reject absolute paths and `..` components (`UNSAFE_PATH`).
- `_reject_symlink_components` walks each path component with
  `is_symlink()` **before** resolution — unsafe symlinks are never
  followed.
- Resolved path must equal the root or be inside it
  (`UNSAFE_PATH` otherwise) — defense in depth against exotic
  escapes.
- `verify_integrity` additionally rejects symlinked artifacts
  outright.
- Source pointers: artifact locators must be bare filenames
  (`SOURCE_POINTER_INVALID` otherwise); symlinked source candidates
  under consumer-supplied directories are rejected as
  `SOURCE_UNAVAILABLE` (never verified).

### C. Verification state — `consumer.py`, `client.py`

Policy chosen: **explicit integrity state**. `open(verify=False)`
remains available for diagnostic inspection only.

- `_verified` flag set only by a fully successful
  `verify_integrity()`.
- All data retrieval — `permitted_data`, `resolve_source_pointer`
  (consumer) / `source_pointer` (client) — raises
  `PACKAGE_UNVERIFIED` / `ContractError("PACKAGE_UNVERIFIED")` until
  verification succeeds.
- Every inspection result (`passport`, `use_case_verdict`,
  `inclusion_status`, `physical_evidence`, `temporal_evidence`,
  `observed_neighbors`, `action_transitions`, `gap_node`, `resolve`)
  now carries `package_integrity: "VERIFIED" | "UNVERIFIED"`.

### D. SOURCE_POINTERS.json hash-pinned — `builder.py`, both consumers

- Builder writes `SOURCE_POINTERS.json` and appends it to the
  manifest `artifacts` list with its own sha256
  (`schema: 3g.4.0/source_pointers_v1`) → 11 artifacts total.
  `manifest.json` itself is not hashed (no self-reference).
- Both consumers now **require** `SOURCE_POINTERS.json` to exist
  (`SOURCE_POINTERS_MISSING`) and to be a pinned manifest artifact
  (`MANIFEST_INCOMPLETE`), and structurally validate it at open:
  dataset_id, subjects list, unique subject_ids, bare-filename
  artifact locators, 64-hex sha256, non-negative `n_rows_valid`
  (`SOURCE_POINTERS_INVALID`).

### E. Absolute paths removed from exports — new `export.py`

- New module `milestone_3g4/export.py`: `sanitize_record` deep-copies
  records replacing whole-string absolute paths (POSIX `/…`, macOS,
  Windows `C:\…`/`C:/…`, UNC) with their basename;
  `export_passports` streams `passports_v2.jsonl.gz` through it;
  `find_absolute_paths` audits every serialized string in a package
  tree (JSON/JSONL/.jsonl.gz) for embedded absolute-path tokens.
- Audit of the 10 pre-existing artifacts showed absolute paths only
  in `passports_v2.jsonl.gz` (191,106 occurrences across
  `source.artifact_path` and
  `dimensions.provenance.details.artifact`). The rebuilt package
  contains **zero** hits; `source.artifact` (stable filename) and
  `sha256` are retained, so provenance is unchanged. Verified
  field-by-field that no scientific content differs.
- 3G.1/3G.2 source artifacts are byte-identical (see §5).

### F. `validate.py` false-positive repair

- Removed `... or True` unconditional pass. The portability report
  now uses `export.find_absolute_paths(pkg_path)` — a real recursive
  audit of every serialized artifact — for
  `no_absolute_paths_in_package`.
- Added `abs_path_injection_detected` (injects
  `/Users/evil/injected/subject101.dat` into a passport copy →
  detected) and `abs_path_audit_clean_on_real_package` (→ True).
- `_negative_tests` now uses a verified client for retrieval
  operations (they require integrity) and an unverified client for
  inspection; added `unverified_permitted_data` /
  `unverified_source_pointer` → `PACKAGE_UNVERIFIED` and
  `unverified_inspection_label` → `UNVERIFIED`.

## 2. Files modified / created

- `milestone_3g/milestone_3g4/builder.py` — rewritten (safe build,
  sanitized export, pinned SOURCE_POINTERS, 11 artifacts)
- `milestone_3g/milestone_3g4/export.py` — **new**
- `milestone_3g/milestone_3g4/consumer.py` — safe join, verification
  state, pointer validation, integrity labels
- `milestone_3g/milestone_3g5/client.py` — same policy, self-contained
- `milestone_3g/milestone_3g5/validate.py` — real path audit +
  unverified-retrieval negatives; reports regenerated
- `milestone_3g/milestone_3g4/PACKAGE_CONTRACT.md` — integrity-state
  policy, new error codes, sanitized-export note
- `milestone_3g/milestone_3g4/s2s_foundation_package/` — rebuilt via
  hardened builder (44 MB, 11 hash-pinned artifacts)
- `tests/test_3g4_package.py` — mini-package fixture pins
  SOURCE_POINTERS; artifact count 10 → 11
- `tests/test_3g5_independent.py` — verified open where retrieval is
  exercised
- `tests/test_3g_hardening_p1.py` — **new**, 14 tests
- `milestone_3g/HARDENING_PHASE1_REPORT.md` — this file

## 3. Security behavior before → after

| Threat | Before | After |
|---|---|---|
| `build_package(dest=/)` | recursive delete of dest | rejected pre-mutation |
| symlink artifact → outside | followed silently | `UNSAFE_PATH` |
| `..`/absolute artifact path | rejected | rejected + post-resolve containment |
| `open(verify=False)` retrieval | allowed | `PACKAGE_UNVERIFIED` |
| SOURCE_POINTERS tamper | unverified file | hash-pinned + structural validation |
| abs paths in passports | leaked `/Users/…` | basenames only; audit = 0 hits |
| failed package replacement | old package destroyed first | backup + verify-before-publish |

## 4. Tests

- `tests/test_3g_hardening_p1.py`: **14/14 pass** — destination
  rejection (repo root, home, PAMAP2 dir, sibling, symlink, non-empty
  victim dir preserved), safe build/verify/replace, traversal +
  symlink rejection in both consumers, unverified denial + labels,
  SOURCE_POINTERS pinning/tamper/invalid-structure/bad-locator,
  absolute-path audit + injection detection, provenance preservation,
  byte-identity of source outputs.
- `tests/test_3g4_package.py`: 22/22 pass (fixture updated for pinned
  SOURCE_POINTERS).
- `tests/test_3g5_independent.py`: 8/8 pass.
- `tests/test_3g_passport.py`, `test_3g2_passport.py`,
  `test_3g3_graphs.py`: 52/52 pass — no regressions.
- `validate.py` re-run: 11 artifacts verified on relocated package,
  9/9 contract-comparison queries match 3G.4 consumer, all negative
  cases correctly classified including the two new unverified cases.

## 5. Hash / portability / preservation evidence

- Rebuilt package: `manifest.json` lists 11 artifacts; every artifact
  sha256-pinned; `verify_integrity` passes on the in-repo package and
  on a relocated copy outside the repository.
- `export.find_absolute_paths(s2s_foundation_package)` → `[]`.
- Source-side `outputs/v2/passports_v2.jsonl.gz` sha256 still equals
  the hash recorded in `reproducibility_manifest_v2.json`
  (`352fb6f2…`) — packaging did not modify 3G.2 outputs; v1 manifest
  likewise intact.
- `git status --short`: 87 entries (was 86); the only tracked
  modification remains the pre-existing
  `milestone_3f2a/verification/training_readiness_matrix.json`.
  All changes are untracked files under `milestone_3g/` and `tests/`.

## 6. Remaining limitations

- Restriction-enforcement semantics are unchanged (contractual, not
  cryptographic) — Phase 3 scope.
- `verify_integrity` re-hashes on demand; there is no continuous
  monitoring — a post-verification tamper is not detected until the
  next `verify_integrity()` call (documented contract behavior).
- `find_absolute_paths` audits serialized JSON artifacts; it does not
  scan opaque binary payloads (none exist in this package).
- The 3G.5 independent client duplicates the pointer-validation logic
  by design (zero S2S imports); the two implementations are kept
  semantically identical but are separate code.
- `permitted_data` still resolves a source *pointer*, not segment
  rows — actual segment retrieval is Phase 3 scope.

**Phase 1 complete. Awaiting review before Phase 2.**
