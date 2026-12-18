# Bad samples

Deliberately broken inputs; each one must make a named test fail if the code accepts it.

| File | Must be caught by |
|---|---|
| readme_unmarked_metric.md | tests/unit/test_check_results.py::test_bad_sample_unmarked_metric_fails |
| readme_wrong_value.md | tests/unit/test_check_results.py::test_bad_sample_wrong_value_fails |
| readme_missing_row.md | tests/unit/test_check_results.py::test_bad_sample_number_missing_from_results_fails |
| readme_unbacked_numbers.md | tests/unit/test_check_results.py::test_bad_sample_unbacked_numbers_fail |
| bad sample 1: one substituted word in a ten-word reference (built in the test) | tests/unit/test_bad_samples.py::test_bad_sample_1_one_substituted_word_in_ten_gives_wer_one_tenth_exactly; tests/unit/test_bad_samples.py::test_bad_sample_1_the_stored_row_value_is_one_tenth_too |
| bad sample 2: an empty hypothesis (built in the test) | tests/unit/test_bad_samples.py::test_bad_sample_2_an_empty_hypothesis_gives_wer_one_and_is_counted_not_skipped; tests/unit/test_bad_samples.py::test_bad_sample_2_the_report_keeps_the_empty_clip_and_says_so |
| bad sample 3: ids, references or rows shifted by one clip (built in the test from a fake run) | tests/unit/test_bad_samples.py::test_bad_sample_3_ids_shifted_by_one_are_refused_with_exit_2_not_averaged; tests/unit/test_bad_samples.py::test_bad_sample_3_a_hypothesis_file_shifted_against_the_committed_references |
