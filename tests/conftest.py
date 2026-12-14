"""Environment-gated test skips for the preservation PRs.

Several milestone test modules exercise the real frozen foundation
packages and the local PAMAP2 source tree under ``~/S2S_data``. The
multi-hundred-MB package views and the third-party datasets are
intentionally not committed to git (see
``docs/research/GITHUB_PRESERVATION_AND_PR_READINESS.md``), so those
integration tests cannot run in CI. They are skipped here only when
their required artifacts are absent; on a workstation that has the
frozen package views and ``~/S2S_data/pamap2`` they execute normally.
"""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home()

# nodeid -> repository-relative artifact paths that must all exist.
# "$HOME/..." entries are resolved against the user's home directory.
_GATED_PATHS = {
    "tests/test_3g47_row_bounds.py::test_all_three_devices_retrieve": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_blocked_denied": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_conditional_requires_acknowledgement": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_conditional_retrieval_returns_exact_rows": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_inadmissible_denied": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_no_source_dirs_denied": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_original_consumer_still_denies": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_source_hash_mismatch_denied": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_source_unavailable_denied": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_training_record_authorized_and_retrieved": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g47_row_bounds.py::test_training_record_denied_for_inadmissible": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_342_package_contract_and_hashes": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_345_parity_on_v322_ops": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_all_view_record_keys_in_index": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_authorization_result_fields": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_blocked_or_nonqualifying_denied": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_conditional_requires_literal_true": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_coverage_basis_preserved": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_legacy_341_package_still_supported": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_qualifying_member_authorized": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_record_references_match_index": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_relocated_package_behavior": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_sample_count_only_not_retrievable": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_selected_group_does_not_authorize_all_members": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_unverified_package_denies_v322_data": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4.py::test_valid_row_span_retrieval": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_2/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4_2.py::test_real_package_344_basics": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_4/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_4/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4_3.py::test_real_package_345_basics": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_5/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_5/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_correction4_4.py::test_real_package_346_basics": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v2.json", "experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6/views/corpus_views_v3_2_2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_admissible_retrieval_with_verified_source": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_blocked_denies_but_inspection_allowed": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_conditional_requires_acknowledgement": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_g_obs_g_act_separation": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_gap_node_resolution": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_observed_neighbors_chronology_only": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_package_opens_and_verifies": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_passport_resolution_and_verdicts": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_read_only_consumer_does_not_mutate": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_reopen_reproducibility": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_robot_use_case_blocked_everywhere": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_source_hash_mismatch_detected": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_source_pointer_unavailable_not_verified": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g4_package.py::test_unknown_use_case_and_record": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g5_independent.py::test_all_four_verdicts_enforced": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g5_independent.py::test_corruption_and_version_rejection": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g5_independent.py::test_determinism_across_openings": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g5_independent.py::test_negative_cases": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g5_independent.py::test_relocated_package_opens": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g5_independent.py::test_semantic_safeguards": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_builder_safe_build_verify_replace": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_client_rejects_traversal_and_symlink": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_client_unverified_denies_retrieval": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_consumer_rejects_traversal_and_symlink": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_source_pointer_rejects_bad_locator": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_source_pointers_hash_pinned": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_source_pointers_tamper_detected": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p1.py::test_unverified_package_denies_retrieval": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_blocked_and_inadmissible_verdicts": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[0]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[1.0]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[1]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[False]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[None]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[True]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[bad7]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[bad8]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[true]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_client_rejects_nonliteral_ack[yes]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[0]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[1.0]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[1]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[False]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[None]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[True]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[bad7]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[bad8]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[true]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_consumer_rejects_nonliteral_ack[yes]": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_full_parity_all_operations": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_legacy_340_package_still_readable": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_literal_true_accepted_both_consumers": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_optional_warning_does_not_restrict": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_restrictions_only_mandatory_warning_dims": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_retrieve_segment_cross_subject_isolation": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_retrieve_segment_exact_rows_and_order": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_retrieve_segment_malformed_needed_row": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_retrieve_segment_rejects_bad_source_hash": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_retrieve_segment_row_bounds_and_missing": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p3.py::test_retrieve_segment_unavailable_source": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_3g_hardening_p4.py::test_package_consumers_unaffected": ["experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package/views/corpus_views_v2.json", "$HOME/S2S_data/pamap2"],
    "tests/test_cross_dataset_robot.py::CrossDatasetConsistencyTests::test_same_supported_diagnostics_pass_on_both": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_cross_dataset_robot.py::CrossDatasetConsistencyTests::test_missing_modality_and_acquisition_states": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_cross_dataset_robot.py::CrossDatasetConsistencyTests::test_deterministic_serialization_both": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_3g_hardening_p1.py::test_builder_rejects_destinations_outside_root": ["$HOME/S2S_data/pamap2"],
    "tests/test_robot_aloha_adapter.py::AlohaLoadingTests::test_verify_input_hashes": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaLoadingTests::test_episode_and_frame_reconciliation": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaLoadingTests::test_load_single_episode": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaFieldMappingTests::test_exact_14d_mappings": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaFieldMappingTests::test_motor_ordering_preserved": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaFieldMappingTests::test_observation_action_separation": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaFieldMappingTests::test_unknown_units_and_semantics": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_timestamp_monotonic_within_episodes": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_timestamp_reset_between_episodes": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_three_independent_camera_modalities": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_partial_video_acquisition_not_overclaimed": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_camera_robot_alignment_not_assessed": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_explicit_camera_timestamp_not_assessed_finding": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaClockAndModalityTests::test_missing_episode_raw_unavailable": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaValidationAndSerializationTests::test_malformed_descriptor_rejected": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaValidationAndSerializationTests::test_sample_aligned_shape_enforced": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaValidationAndSerializationTests::test_serialization_round_trip": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaValidationAndSerializationTests::test_deterministic_output": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaValidationAndSerializationTests::test_generic_diagnostics_classification": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaInputValidationTests::test_source_provenance_portable": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
    "tests/test_robot_aloha_adapter.py::AlohaIndependenceTests::test_no_droid_field_names": ["experiments/cross_embodiment/milestone_3e1/downloads/data/chunk-000/file-000.parquet"],
}


def _missing(reqs):
    missing = []
    for r in reqs:
        p = Path(r.replace("$HOME", str(HOME)))
        if not p.is_absolute():
            p = REPO / p
        if not p.exists():
            missing.append(str(p))
    return missing


def pytest_collection_modifyitems(config, items):
    for item in items:
        reqs = _GATED_PATHS.get(item.nodeid)
        if not reqs:
            continue
        missing = _missing(reqs)
        if missing:
            item.add_marker(pytest.mark.skip(
                reason="environment-gated: missing " +
                ", ".join(missing)))
