# Failure-mode register

These are the ways a retrieval benchmark gives wrong or misleading answers, and how RetrievalBench prevents each one. Every row has at least one test whose name starts with its ID, so `grep -r test_E9_ tests/` finds the evidence for row E9. Browser tests (U rows) run with `pytest -m ui`.

## Evaluation validity

| ID | What goes wrong | Prevention | Tests |
|---|---|---|---|
| E1 | Labels are chunk IDs, so changing the chunker invalidates ground truth | Span-based gold labels with an overlap threshold | `test_E1_span_labels_survive_chunker_change` |
| E2 | The same answer text appears in several places, so correct retrieval is counted as a miss | Several gold spans per question, grouped by evidence id; any copy counts. Duplicate passages are detected and reported at ingest. | `test_E2_duplicate_passages_across_documents_are_reported`, `test_E2_any_copy_of_duplicated_evidence_is_a_full_hit` |
| E3 | Synthetic questions copy wording from the passage, inflating BM25 and dense scores | Prompt for paraphrase; measure lexical overlap; filter above a threshold; report scores by overlap bucket | `test_E3_questions_copying_the_passage_are_filtered`, `test_E3_overlap_measure` |
| E4 | Synthetic questions are unanswerable or ambiguous | Answerability check from the gold span only; manual review of a sample; rejection rate reported | `test_E4_unanswerable_questions_are_rejected`, `test_E4_review_accepts_rejects_and_edits` |
| E5 | Tuning on the same questions used for reporting overfits | Dev/test split by document; headline numbers on test only | `test_E5_split_is_by_document_and_seeded`, `test_E5_questions_on_one_document_share_a_split`, `test_E5_question_spanning_dev_and_test_documents_goes_to_dev` |
| E6 | A small sample makes noise look like a real difference | Bootstrap CIs, paired bootstrap, warning under 200 questions | `test_E6_paired_bootstrap_reports_difference_with_interval`, `test_E6_identical_runs_have_zero_difference`, `test_E6_warning_below_200_questions` |
| E7 | Fewer than k results returned (small corpus) | Metrics defined for short lists; the list is never padded or read past its end | `test_E7_short_result_list_is_not_padded_or_overrun`, `test_E7_match_ranking_never_returns_more_than_retrieved` |
| E8 | Division by zero (no relevant item, empty ideal DCG) | Explicit zero handling; property tests keep every metric in [0, 1] | `test_E8_all_metrics_stay_within_0_and_1`, `test_E8_zero_relevant_items_defined_without_division` |
| E9 | Several overlapping chunks cover one gold span and inflate precision | Each piece of evidence is credited once; MRR uses the first-hit rank | `test_E9_overlapping_chunks_on_one_span_credit_once` |
| E10 | Macro and micro averaging are confused | Macro by default and labelled; micro available and bootstrapped as a pooled ratio | `test_E10_macro_is_default_and_micro_differs_for_recall` |
| E11 | One easy question type hides weak performance on others | Breakdown by question type and by document is always computed | `test_E11_breakdown_by_question_type_is_always_present` |

## Ingest and chunking

| ID | What goes wrong | Prevention | Tests |
|---|---|---|---|
| C1 | Fixed character splits cut words and sentences | Token-based and sentence-aware chunkers; chunk edges trimmed to non-whitespace | `test_C1_sentence_chunker_never_cuts_inside_a_sentence`, `test_C1_fixed_token_chunks_start_and_end_on_word_edges` |
| C2 | Overlap greater than chunk size causes loops or duplicates | Config rejects overlap of half the size or more; packing always advances | `test_C2_zero_overlap_chunks_cover_all_non_whitespace`, `test_C2_overlap_must_be_below_half_of_size`, `test_C2_overlap_window_always_advances` |
| C3 | Empty or whitespace-only chunks | Filtered, counted and reported | `test_C3_whitespace_only_windows_are_dropped_and_counted` |
| C4 | Offsets drift after text cleaning | Canonical text; offsets only against it; invariant `text[start:end] == chunk.text` for every chunk | `test_C4_chunk_text_equals_document_slice`, `test_C4_every_chunk_matches_canonical_text`, `test_C4_offsets_found_in_canonical_text_stay_valid` |
| C5 | Tables, code blocks and lists are split mid-structure | Markdown chunker keeps atomic blocks whole when they fit | `test_C5_markdown_keeps_table_and_code_block_whole` |
| C6 | A chunk exceeds the embedding model's max length and is silently truncated | Every chunk checked against the model limit; warn with counts or fail | `test_C6_chunks_over_model_limit_are_reported_or_fatal` |
| C7 | Unicode differences (NFC vs NFD, Spanish accents, BOM, CRLF) break span matching | Normalize once at ingest; token offsets never split a code point | `test_C7_token_offsets_never_split_a_code_point`, `test_C7_canonical_text_is_nfc_with_lf_line_endings`, `test_C7_bom_is_removed`, `test_C7_nfc_and_nfd_files_give_the_same_document` |
| C8 | Duplicate documents skew results | Content-hash dedupe; duplicates reported | `test_C8_duplicate_documents_are_counted_once` |
| C9 | PDF extraction produces garbage or missing text | PDF is optional; characters-per-page check with a warning; plain text recommended | `test_C9_pdf_with_little_text_per_page_warns`, `test_C9_pdf_without_optional_dependency_is_skipped_cleanly` |

## Embedding and retrieval

| ID | What goes wrong | Prevention | Tests |
|---|---|---|---|
| M1 | A model needs special prefixes (E5 `query:`/`passage:`, BGE query instruction) and they are omitted | Model registry with prefixes; test that the registry entry is applied | `test_M1_registry_prefixes_are_applied_to_queries_and_passages` |
| M2 | Vectors are not normalized, so inner product is not cosine | Normalize per registry; assert unit norm | `test_M2_vectors_are_normalized_to_unit_length`, `test_M2_zero_vector_stays_zero_not_nan`, `test_M2_unnormalized_vectors_are_rejected` |
| M3 | The cache returns stale vectors after a model update | Cache key includes model revision, prefix and text hash | `test_M3_cache_key_includes_revision_and_prefix` |
| M4 | Out of memory on large corpora | Adaptive batching, streaming writes, memory check in `doctor` | `test_M4_out_of_memory_halves_the_batch_and_continues`, `test_M4_other_runtime_errors_are_not_swallowed` |
| M5 | API rate limits or timeouts | Exponential backoff with full jitter, one request at a time, resume from the embedding cache | `test_M5_rate_limits_are_retried_with_bounded_jittered_backoff`, `test_M5_non_retryable_error_stops_with_a_clear_message`, `test_M5_timeouts_give_up_after_max_retries` |
| M6 | Model download fails or runs offline | Pinned revisions; clear message; `doctor` verifies local availability | `test_M6_missing_local_model_says_how_to_download`, `test_M6_every_local_model_has_a_pinned_commit_revision` |
| M7 | An English model is used on Spanish documents | Language detection at ingest; warn on mismatch; a multilingual registry entry | `test_M7_language_mismatch_is_detected` |
| R1 | An approximate index lowers recall and the report blames the embedding | Exact search (faiss IndexFlatIP) only; no approximate index is offered | `test_R1_dense_search_is_exact` |
| R2 | Score ties give different results per run | Deterministic tie-break by chunk id | `test_R2_ties_are_broken_by_chunk_id`, `test_R2_tie_at_the_cutoff_is_resolved_the_same_way`, `test_R2_repeated_dense_searches_are_identical` |
| R3 | Hybrid score fusion breaks because BM25 and cosine scales differ | Reciprocal Rank Fusion; test with adversarial scales | `test_R3_rrf_ignores_score_scales` |
| R4 | BM25 tokenization ignores the language's accents and stopwords | Configurable analyzer per language | `test_R4_spanish_analyzer_folds_accents_and_drops_stopwords`, `test_R4_bm25_matches_across_accent_differences` |
| R5 | A reranker silently truncates long chunks | Truncation logged and reported as a metric | `test_R5_reranker_counts_truncated_pairs_and_reorders` |

## Operations, security and reproducibility

| ID | What goes wrong | Prevention | Tests |
|---|---|---|---|
| O1 | LLM cost explodes | `--budget-usd` hard cap checked against the worst case before every call, `--dry-run` estimate, response cache, one request at a time | `test_O1_paid_embedding_over_budget_stops_before_any_call`, `test_O1_budget_cap_stops_before_overspending`, `test_O1_cached_responses_are_free_and_replayed`, `test_O1_dry_run_estimate` |
| O2 | API keys leak into the repo, logs or manifest | Env vars only, `.env.example`, `.gitignore`, gitleaks pre-commit, redaction in the logger, test that the manifest has no key-like strings | `test_O2_redaction_masks_key_shapes_and_env_values`, `test_O2_logger_never_prints_keys`, `test_O2_manifest_contains_no_key_like_strings`, `test_O2_secrets_stay_out_of_the_repository` |
| O3 | Results cannot be reproduced | Seeds everywhere; manifest with git SHA, package versions, model revisions, config hash and dataset hash | `test_O3_two_runs_with_the_same_seed_give_identical_metrics` |
| O4 | A long run crashes and everything is lost | Stage checkpoints in SQLite; `--resume` | `test_O4_crash_mid_run_then_resume_completes_without_redoing_work` |
| O5 | Concurrent writes corrupt the cache | SQLite WAL and transactions; atomic file writes (temp file + rename) | `test_O5_database_uses_wal_and_rolls_back_failed_transactions`, `test_O5_two_connections_see_committed_rows`, `test_O5_atomic_write_leaves_no_partial_file` |
| O6 | OS path bugs (Windows, spaces, non-ASCII paths) | `pathlib` only; relative POSIX paths stored | `test_O6_unusual_paths_spaces_and_non_ascii` |
| O7 | Prompt injection inside documents manipulates the question-generating LLM | Documents passed as data in delimited blocks; strict JSON; schema validation; document content never executed | `test_O7_documents_are_delimited_data_and_injected_text_is_inert` |
| O8 | The LLM returns invalid JSON | Schema validation; retry with the validation error appended; capped retries; failures counted | `test_O8_invalid_json_is_retried_with_the_error_then_counted`, `test_O8_extra_fields_are_rejected` |
| O9 | The dashboard is exposed on the network | Binds to 127.0.0.1; CORS closed; path traversal tests on file endpoints | `test_O9_static_files_cannot_escape_their_folder`, `test_O9_no_cors_headers_and_localhost_only` |
| O10 | Huge result sets freeze the UI | Server-side pagination; virtualized tables | `test_O10_questions_are_paginated_filtered_and_sorted_on_the_server` |
| O11 | Corrupt or partial config files | Pydantic validation with line-level error messages | `test_O11_validation_errors_point_at_the_line`, `test_O11_broken_yaml_and_missing_file`, `test_O11_unknown_keys_are_rejected` |
| O12 | Dependency drift breaks the build | Lockfile committed; CI installs from the lock; Dependabot | `test_O12_lockfiles_are_committed_and_ci_installs_from_them` |
| O13 | Disk fills up with caches | Cache size report in `doctor`; `retrievalbench cache clean` | `test_O13_doctor_reports_cache_size_and_cache_clean_frees_it` |

## Interface

| ID | What goes wrong | Prevention | Tests |
|---|---|---|---|
| U1 | Misleading charts (truncated axis, no uncertainty) | Rate axes run from 0 to 1; error bars; n shown | `test_U1_rate_axes_span_zero_to_one_and_intervals_are_drawn` |
| U2 | Fonts fail to load and the layout jumps | Self-hosted fonts, `font-display: swap`, metric-compatible fallbacks | `test_U2_fonts_are_self_hosted` |
| U3 | Information encoded only by color | Markers, direct labels, colorblind-safe palette | `test_U3_each_series_has_its_own_marker_and_a_direct_label` |
| U4 | Low contrast or no keyboard access | AA contrast check in CI (axe), full keyboard navigation, visible 2px focus ring | `test_U4_U6_every_screen_renders_and_passes_axe`, `test_U4_keyboard_navigation_opens_a_question` |
| U5 | Layout breaks on narrow screens | Designed for 1024px and up, degrades to 768px; Playwright screenshot tests | `test_U5_layout_holds_at_768px` |
| U6 | Missing empty and error states | Required for every view; covered by screenshot tests | `test_U6_empty_states_explain_the_next_step`, `test_U6_server_errors_show_a_retry` |
