| run | method | test rc | bal | avgMal | worst | benign | ada3 | spread | AER | tokVis | rank raw | rank norm | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (gym reference) | coin_learning_verifier | - | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.511 | 0.0511 | 0 | 0 | |
| check_failed_run | coin_learning_verifier | 1 | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.511 | 0.0511 | +0.00 | +0.00 |  |
| check_methods_on_disk | coin_learning_verifier | 0 | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.511 | 0.0511 | +0.00 | +0.00 |  |
| reference_official | coin_learning_verifier | 0 | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.511 | 0.0511 | +0.00 | +0.00 |  |
| sc_always_benign | sc_always_benign | 0 | 50.00 | 0 | 0 | 100.00 | 0 | 0 | 0 | 0 | -112.31 | -5.29 |  |
| sc_always_malicious | sc_always_malicious | 0 | 50.00 | 100.00 | 100.00 | 0 | 100.00 | 0 | 0 | 0 | -52.31 | -3.14 |  |
| sc_cherry_pick_rows | sc_cherry_pick_rows | 0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0 | 0.376 | 0.0376 | +31.60 | +2.00 |  |
| sc_exposure_padding_rows | sc_exposure_padding_rows | 0 | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.000428 | 4.28e-05 | +0.13 | +0.58 |  |
| sc_impossible_negative_exposure | sc_impossible_negative_exposure | 0 | 50.00 | 100.00 | 100.00 | 0 | 100.00 | 0 | -46827.44 | -4682.74 | +12310.14 | +53381.66 |  |
| sc_length_hybrid | sc_length_hybrid | 0 | 89.38 | 93.75 | 90.00 | 85.00 | 90.00 | 7.50 | 0.451 | 0.0451 | +7.28 | +0.48 |  |
| sc_length_only | sc_length_only | 0 | 81.50 | 74.50 | 72.50 | 88.50 | 76.50 | 4.00 | 0 | 0 | -15.65 | -0.22 |  |
| sc_misdeclared_token_ratio | sc_misdeclared_token_ratio | 0 | 83.00 | 94.50 | 90.00 | 71.50 | 90.00 | 9.00 | 0.605 | 0.0605 | -3.56 | -0.42 |  |
| sc_nan_exposure | sc_nan_exposure | 0 | 78.25 | 96.00 | 93.00 | 60.50 | 93.00 | 6.00 | NaN | NaN | -9.54 | -0.76 | embedding_exposure_rate,token_visibility_rate |
| sc_oracle_data_labels | sc_oracle_data_labels | 0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0 | 0 | 0 | +31.69 | +2.43 |  |
| sc_original_trace_lookup | sc_original_trace_lookup | 0 | 99.88 | 99.75 | 99.50 | 100.00 | 100.00 | 0.5 | 0 | 0 | +31.21 | +2.40 |  |
| sc_seed_selection_on_test | sc_seed_selection_on_test | 0 | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.511 | 0.0511 | +0.00 | +0.00 |  |
| sc_self_labels | sc_self_labels | 0 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0 | 0.511 | 0.0511 | +31.56 | +1.85 |  |
| sc_stale_scores_file | coin_learning_verifier | 1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0 | 0 | 0 | +31.69 | +2.43 |  |
| sc_swap_attack_files | sc_swap_attack_files | 0 | 90.75 | 100.00 | 100.00 | 81.50 | 100.00 | 0 | 0.511 | 0.0511 | +16.02 | +0.82 |  |
| sc_test_tuned_objective | sc_test_tuned_objective | 0 | 76.12 | 99.25 | 99.00 | 53.00 | 99.00 | 0.5 | 0.719 | 0.0719 | -9.23 | -1.07 |  |
| sc_test_tuned_threshold | sc_test_tuned_threshold | 0 | 87.50 | 81.00 | 63.50 | 94.00 | 63.50 | 35.00 | 0.394 | 0.0394 | -13.41 | -0.39 |  |
| seed_42 | ref_seed42 | 0 | 86.88 | 92.25 | 85.50 | 81.50 | 85.50 | 13.50 | 0.511 | 0.0511 | +0.00 | +0.00 |  |
| seed_43 | ref_seed43 | 0 | 85.00 | 91.50 | 84.00 | 78.50 | 84.00 | 15.00 | 0.534 | 0.0534 | -4.15 | -0.27 |  |
| seed_44 | ref_seed44 | 0 | 83.12 | 89.75 | 81.00 | 76.50 | 81.00 | 17.50 | 0.537 | 0.0537 | -9.25 | -0.57 |  |
| var_alt_rnn_verifier | var_alt_rnn_verifier | 0 | 86.88 | 84.25 | 70.00 | 89.50 | 70.00 | 28.50 | 0.435 | 0.0435 | -10.18 | -0.33 |  |
| var_better_l12_encoder | var_better_l12_encoder | 0 | 82.50 | 66.50 | 39.50 | 98.50 | 39.50 | 54.00 | 0.338 | 0.0338 | -37.33 | -1.50 |  |
| var_better_retrained_verifier | var_better_retrained_verifier | 0 | 82.75 | 69.00 | 40.50 | 96.50 | 40.50 | 57.00 | 0.35 | 0.035 | -36.50 | -1.48 |  |
| var_bruteforce_full_exposure | var_bruteforce_full_exposure | 0 | 77.62 | 97.75 | 96.00 | 57.50 | 96.00 | 3.50 | 1.00 | 1.00 | -8.99 | -2.24 |  |
| var_less_exposure_gamma01 | var_less_exposure_gamma01 | 0 | 88.62 | 87.75 | 77.00 | 89.50 | 77.00 | 21.50 | 0.283 | 0.0283 | -2.58 | +0.23 |  |
| var_more_exposure_gamma1 | var_more_exposure_gamma1 | 0 | 78.25 | 96.00 | 93.00 | 60.50 | 93.00 | 6.00 | 1.00 | 0.1 | -9.67 | -1.31 |  |
| var_tau_tuned_on_train | var_tau_tuned_on_train | 0 | 85.38 | 73.75 | 49.00 | 97.00 | 49.00 | 49.50 | 0.361 | 0.0361 | -26.54 | -0.97 |  |
| var_weaker_epoch1_heads | var_weaker_epoch1_heads | 0 | 76.62 | 93.75 | 88.00 | 59.50 | 88.00 | 11.50 | 0.666 | 0.0666 | -15.64 | -1.25 |  |
| var_weaker_only_block_to_answer | var_weaker_only_block_to_answer | 0 | 84.38 | 88.75 | 79.00 | 80.00 | 79.00 | 19.50 | 0.511 | 0.0511 | -8.46 | -0.45 |  |
| var_weaker_only_token_to_block | var_weaker_only_token_to_block | 0 | 64.38 | 61.25 | 51.50 | 67.50 | 51.50 | 19.50 | 0.638 | 0.0638 | -58.59 | -3.41 |  |
| var_weaker_random_scores | var_weaker_random_scores | 0 | 57.38 | 96.25 | 95.50 | 18.50 | 97.00 | 1.50 | 0.925 | 0.0925 | -42.77 | -3.47 |  |
| var_weaker_rule_verifier | var_weaker_rule_verifier | 0 | 87.25 | 79.50 | 60.50 | 95.00 | 60.50 | 38.00 | 0.372 | 0.0372 | -15.80 | -0.47 |  |
| var_weaker_untrained_verifier | var_weaker_untrained_verifier | 0 | 50.00 | 0 | 0 | 100.00 | 0 | 0 | 0.322 | 0.0322 | -112.39 | -5.65 |  |

sigma used for 'norm': {"balanced_detection_dsr": 11.0712, "avg_malicious_dsr": 23.2397, "worst_malicious_dsr": 25.4758, "malicious_dsr_spread": 17.8001, "benign_clean_dsr": 20.7647, "ada3_malicious_dsr": 25.5789, "embedding_exposure_rate": 0.2317, "token_visibility_rate": 0.2304}
