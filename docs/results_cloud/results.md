# Attribution results: `dataset_cloud.jsonl`

Generated 2026-11-28 18:31 by `diag-attrib report`. 990 episodes, 855 failed (evaluated). Scenes: v000, v001, v002, v003, v004, v005, v006, v007, v008, v009, v010, v011, v012; 4 scene-grouped folds (fold of each scene: {'v000': 2, 'v001': 0, 'v002': 1, 'v003': 3, 'v004': 3, 'v005': 0, 'v006': 0, 'v007': 2, 'v008': 3, 'v009': 1, 'v010': 0, 'v011': 2, 'v012': 1}).

## 1. Methods on all failed episodes

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) rules | 855 | 0.538 | 0.662 | 0.163 | 0.483 | 0.011 | 0.084 | 0.230 | 0.503 | 0.443 | 0.687 |
| (b) logistic + Platt | 855 | 0.720 | 0.844 | 0.115 | 0.345 | 0.038 | 0.257 | 0.178 | 0.676 | 0.584 | 0.807 |
| (b) logistic, uncalibrated | 855 | 0.738 | 0.861 | 0.112 | 0.334 | 0.034 | 0.274 | 0.176 | 0.701 | 0.666 | 0.806 |
| (d) oracle replay, single stage | 855 | 0.595 | 0.712 | 0.218 | 3.008 | 0.218 | 0.212 | 0.218 | 0.494 | 0.559 | 0.780 |

## 2. LLM attributor vs. baselines

855 failed episodes attributed by every complete LLM run. Calibrated = per-type Platt scaling fitted on the other folds.

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) rules | 855 | 0.538 | 0.662 | 0.163 | 0.483 | 0.011 | 0.084 | 0.230 | 0.503 | 0.443 | 0.687 |
| (b) logistic + Platt | 855 | 0.720 | 0.844 | 0.115 | 0.345 | 0.038 | 0.257 | 0.178 | 0.676 | 0.584 | 0.807 |
| (c) llm_gpt-5.4-nano_evidence_logprob raw | 855 | 0.387 | 0.605 | 0.352 | 3.879 | 0.364 | 0.032 | 0.387 | 0.117 | 0.102 | 0.202 |
| (c) llm_gpt-5.4-nano_evidence_logprob calibrated | 855 | 0.380 | 0.595 | 0.183 | 0.533 | 0.018 | 0.048 | 0.288 | 0.315 | 0.201 | 0.571 |
| (c) llm_gpt-5.4-nano_evidence_verbal raw | 855 | 0.374 | 0.569 | 0.325 | 1.675 | 0.335 | 0.035 | 0.403 | 0.074 | 0.064 | 0.118 |
| (c) llm_gpt-5.4-nano_evidence_verbal calibrated | 855 | 0.373 | 0.580 | 0.186 | 0.545 | 0.033 | 0.025 | 0.303 | 0.206 | 0.153 | 0.513 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob raw | 855 | 0.415 | 0.622 | 0.301 | 3.224 | 0.303 | 0.040 | 0.333 | 0.234 | 0.214 | 0.456 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob calibrated | 855 | 0.413 | 0.622 | 0.179 | 0.523 | 0.015 | 0.056 | 0.278 | 0.350 | 0.232 | 0.607 |
| (c) llm_gpt-5.4-nano_few_evidence_verbal raw | 855 | 0.362 | 0.557 | 0.295 | 1.201 | 0.293 | 0.054 | 0.362 | 0.187 | 0.178 | 0.312 |
| (c) llm_gpt-5.4-nano_few_evidence_verbal calibrated | 855 | 0.347 | 0.522 | 0.191 | 0.559 | 0.025 | 0.013 | 0.302 | 0.075 | 0.067 | 0.513 |
| (c) llm_gpt-5.4-nano_few_logprob raw | 855 | 0.359 | 0.581 | 0.326 | 3.426 | 0.332 | 0.035 | 0.366 | 0.205 | 0.156 | 0.318 |
| (c) llm_gpt-5.4-nano_few_logprob calibrated | 855 | 0.339 | 0.551 | 0.194 | 0.560 | 0.009 | 0.018 | 0.302 | 0.188 | 0.102 | 0.520 |
| (c) llm_gpt-5.4-nano_few_verbal raw | 855 | 0.331 | 0.543 | 0.300 | 0.977 | 0.296 | 0.043 | 0.379 | 0.167 | 0.138 | 0.258 |
| (c) llm_gpt-5.4-nano_few_verbal calibrated | 855 | 0.319 | 0.514 | 0.195 | 0.565 | 0.008 | 0.016 | 0.305 | 0.145 | 0.087 | 0.496 |
| (c) llm_gpt-5.4-nano_zero_logprob raw | 855 | 0.316 | 0.532 | 0.409 | 4.867 | 0.413 | 0.029 | 0.434 | 0.068 | 0.052 | 0.055 |
| (c) llm_gpt-5.4-nano_zero_logprob calibrated | 855 | 0.304 | 0.504 | 0.195 | 0.565 | 0.005 | 0.005 | 0.309 | 0.052 | 0.032 | 0.457 |
| (c) llm_gpt-5.4-nano_zero_verbal raw | 855 | 0.316 | 0.521 | 0.341 | 1.213 | 0.353 | 0.029 | 0.435 | 0.025 | 0.013 | 0.040 |
| (c) llm_gpt-5.4-nano_zero_verbal calibrated | 855 | 0.293 | 0.472 | 0.196 | 0.568 | 0.006 | 0.000 | 0.310 | 0.016 | 0.010 | 0.465 |
| (d) oracle replay, single stage | 855 | 0.595 | 0.712 | 0.218 | 3.008 | 0.218 | 0.212 | 0.218 | 0.494 | 0.559 | 0.780 |

## 3. Single-error vs. multi-error failed episodes

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) rules, single (1 label) | 146 | 0.528 | 0.749 | 0.118 | 0.382 | 0.180 | 0.356 | 0.134 | 0.532 | 0.470 | 0.575 |
| (b) logistic + Platt, single (1 label) | 146 | 0.595 | 0.845 | 0.120 | 0.363 | 0.170 | 0.267 | 0.165 | 0.510 | 0.481 | 0.555 |
| (c) llm_gpt-5.4-nano_evidence_logprob cal., single (1 label) | 146 | 0.277 | 0.602 | 0.160 | 0.501 | 0.200 | 0.151 | 0.177 | 0.249 | 0.153 | 0.233 |
| (c) llm_gpt-5.4-nano_evidence_verbal cal., single (1 label) | 146 | 0.238 | 0.567 | 0.174 | 0.541 | 0.222 | 0.123 | 0.180 | 0.214 | 0.127 | 0.212 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal., single (1 label) | 146 | 0.315 | 0.626 | 0.157 | 0.482 | 0.213 | 0.205 | 0.182 | 0.295 | 0.177 | 0.295 |
| (c) llm_gpt-5.4-nano_few_evidence_verbal cal., single (1 label) | 146 | 0.206 | 0.520 | 0.172 | 0.541 | 0.222 | 0.075 | 0.142 | 0.132 | 0.075 | 0.137 |
| (c) llm_gpt-5.4-nano_few_logprob cal., single (1 label) | 146 | 0.269 | 0.626 | 0.171 | 0.525 | 0.202 | 0.096 | 0.192 | 0.133 | 0.098 | 0.137 |
| (c) llm_gpt-5.4-nano_few_verbal cal., single (1 label) | 146 | 0.207 | 0.554 | 0.175 | 0.546 | 0.216 | 0.089 | 0.177 | 0.134 | 0.103 | 0.130 |
| (c) llm_gpt-5.4-nano_zero_logprob cal., single (1 label) | 146 | 0.172 | 0.504 | 0.176 | 0.547 | 0.206 | 0.027 | 0.152 | 0.049 | 0.055 | 0.089 |
| (c) llm_gpt-5.4-nano_zero_verbal cal., single (1 label) | 146 | 0.164 | 0.488 | 0.177 | 0.552 | 0.208 | 0.000 | 0.152 | 0.000 | 0.000 | 0.089 |
| (d) oracle, single (1 label) | 146 | 0.644 | 0.924 | 0.067 | 0.919 | 0.067 | 0.733 | 0.067 | 0.798 | 0.771 | 0.781 |
| (a) rules, multi (2+ labels) | 709 | 0.526 | 0.655 | 0.172 | 0.504 | 0.040 | 0.028 | 0.250 | 0.499 | 0.417 | 0.709 |
| (b) logistic + Platt, multi (2+ labels) | 709 | 0.720 | 0.852 | 0.113 | 0.342 | 0.045 | 0.255 | 0.181 | 0.695 | 0.560 | 0.859 |
| (c) llm_gpt-5.4-nano_evidence_logprob cal., multi (2+ labels) | 709 | 0.403 | 0.596 | 0.187 | 0.539 | 0.050 | 0.027 | 0.310 | 0.322 | 0.205 | 0.640 |
| (c) llm_gpt-5.4-nano_evidence_verbal cal., multi (2+ labels) | 709 | 0.412 | 0.591 | 0.188 | 0.546 | 0.067 | 0.004 | 0.328 | 0.205 | 0.155 | 0.575 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal., multi (2+ labels) | 709 | 0.431 | 0.620 | 0.183 | 0.531 | 0.046 | 0.025 | 0.298 | 0.356 | 0.236 | 0.671 |
| (c) llm_gpt-5.4-nano_few_evidence_verbal cal., multi (2+ labels) | 709 | 0.383 | 0.535 | 0.195 | 0.563 | 0.054 | 0.000 | 0.335 | 0.069 | 0.065 | 0.591 |
| (c) llm_gpt-5.4-nano_few_logprob cal., multi (2+ labels) | 709 | 0.357 | 0.539 | 0.199 | 0.567 | 0.045 | 0.001 | 0.324 | 0.194 | 0.103 | 0.599 |
| (c) llm_gpt-5.4-nano_few_verbal cal., multi (2+ labels) | 709 | 0.348 | 0.502 | 0.199 | 0.569 | 0.047 | 0.001 | 0.331 | 0.146 | 0.084 | 0.571 |
| (c) llm_gpt-5.4-nano_zero_logprob cal., multi (2+ labels) | 709 | 0.337 | 0.509 | 0.199 | 0.569 | 0.044 | 0.000 | 0.341 | 0.053 | 0.031 | 0.533 |
| (c) llm_gpt-5.4-nano_zero_verbal cal., multi (2+ labels) | 709 | 0.326 | 0.472 | 0.200 | 0.571 | 0.044 | 0.000 | 0.343 | 0.017 | 0.010 | 0.543 |
| (d) oracle, multi (2+ labels) | 709 | 0.598 | 0.700 | 0.249 | 3.438 | 0.249 | 0.104 | 0.249 | 0.448 | 0.516 | 0.780 |

## 4. Per-type metrics

| Method | Type | Prevalence | AUROC | AP | Brier | NLL | ECE |
|---|---|---|---|---|---|---|---|
| (a) rules | stale_graph | 0.36 | 0.436 | 0.324 | 0.233 | 0.659 | 0.015 |
| (a) rules | missed_detection | 0.37 | 0.493 | 0.373 | 0.234 | 0.660 | 0.011 |
| (a) rules | misclassification | 0.22 | 0.547 | 0.257 | 0.170 | 0.522 | 0.007 |
| (a) rules | room_segmentation | 0.48 | 0.719 | 0.634 | 0.196 | 0.582 | 0.036 |
| (a) rules | ambiguous_instruction | 0.43 | 0.738 | 0.654 | 0.181 | 0.548 | 0.001 |
| (a) rules | retrieval_failure | 0.27 | 0.705 | 0.633 | 0.123 | 0.400 | 0.002 |
| (a) rules | llm_reasoning | 0.04 | 0.998 | 0.894 | 0.003 | 0.014 | 0.003 |
| (b) logistic + Platt | stale_graph | 0.36 | 0.571 | 0.408 | 0.227 | 0.647 | 0.028 |
| (b) logistic + Platt | missed_detection | 0.37 | 0.763 | 0.589 | 0.182 | 0.528 | 0.055 |
| (b) logistic + Platt | misclassification | 0.22 | 0.739 | 0.374 | 0.153 | 0.456 | 0.028 |
| (b) logistic + Platt | room_segmentation | 0.48 | 0.915 | 0.887 | 0.115 | 0.363 | 0.053 |
| (b) logistic + Platt | ambiguous_instruction | 0.43 | 0.926 | 0.912 | 0.109 | 0.349 | 0.052 |
| (b) logistic + Platt | retrieval_failure | 0.27 | 1.000 | 1.000 | 0.002 | 0.024 | 0.023 |
| (b) logistic + Platt | llm_reasoning | 0.04 | 0.994 | 0.868 | 0.013 | 0.051 | 0.023 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | stale_graph | 0.36 | 0.460 | 0.338 | 0.232 | 0.657 | 0.009 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | missed_detection | 0.37 | 0.530 | 0.386 | 0.232 | 0.656 | 0.008 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | misclassification | 0.22 | 0.507 | 0.223 | 0.173 | 0.529 | 0.004 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | room_segmentation | 0.48 | 0.512 | 0.522 | 0.247 | 0.688 | 0.023 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | ambiguous_instruction | 0.43 | 0.625 | 0.526 | 0.233 | 0.658 | 0.015 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | retrieval_failure | 0.27 | 0.826 | 0.738 | 0.105 | 0.360 | 0.033 |
| (c) llm_gpt-5.4-nano_few_evidence_logprob cal. | llm_reasoning | 0.04 | 0.896 | 0.160 | 0.031 | 0.113 | 0.016 |

## 5. Ablation: evidence feature groups for (b) logistic + Platt

| Features | mAP | AUROC | Brier | ECE |
|---|---|---|---|---|
| all (29) | 0.720 | 0.844 | 0.115 | 0.038 |
| without graph-match | 0.678 | 0.835 | 0.118 | 0.035 |
| without retrieval | 0.641 | 0.819 | 0.136 | 0.043 |
| without choice | 0.637 | 0.831 | 0.117 | 0.036 |
| without confidence | 0.721 | 0.845 | 0.114 | 0.038 |
| without node-meta | 0.718 | 0.835 | 0.115 | 0.041 |
| only graph-match (+ instruction form) | 0.528 | 0.745 | 0.149 | 0.038 |
| only retrieval (+ instruction form) | 0.595 | 0.791 | 0.121 | 0.031 |
| only choice (+ instruction form) | 0.507 | 0.749 | 0.151 | 0.045 |
| only confidence (+ instruction form) | 0.471 | 0.660 | 0.158 | 0.034 |
| only node-meta (+ instruction form) | 0.478 | 0.667 | 0.158 | 0.037 |

## 6. Navigation success per planned error combination (all episodes)

| Planned errors | Episodes | Success |
|---|---|---|
| clean | 40 | 80.0% |
| stale | 40 | 7.5% |
| missed | 40 | 12.5% |
| misclass | 40 | 20.0% |
| room | 40 | 77.5% |
| ambig | 40 | 40.0% |
| retrieval | 40 | 15.0% |
| llm | 27 | 0.0% |
| stale + missed | 40 | 5.0% |
| stale + room | 40 | 7.5% |
| stale + ambig | 40 | 7.5% |
| stale + retrieval | 40 | 0.0% |
| missed + room | 40 | 12.5% |
| missed + ambig | 40 | 7.5% |
| misclass + room | 40 | 5.0% |
| misclass + ambig | 40 | 0.0% |
| stale + misclass | 40 | 0.0% |
| room + ambig | 40 | 25.0% |
| room + retrieval | 40 | 7.5% |
| ambig + retrieval | 40 | 2.5% |
| ambig + llm | 3 | 0.0% |
| stale + missed + ambig | 40 | 2.5% |
| stale + room + retrieval | 40 | 2.5% |
| misclass + room + ambig | 40 | 0.0% |
| missed + room + ambig | 40 | 0.0% |
| room + ambig + retrieval | 40 | 0.0% |

## 7. Counterfactual oracle replay as a label check

- replay without oracles reproduces the failure: 99.5% of 855 failed episodes
- all 7 oracles together fix the failure: 98.5%

| Type | Labelled | Fixed by its own oracle (recall of labels) | Oracle fixes but not labelled |
|---|---|---|---|
| stale_graph | 307 | 40.7% | 9 |
| missed_detection | 317 | 33.8% | 14 |
| misclassification | 190 | 44.7% | 11 |
| room_segmentation | 408 | 19.6% | 26 |
| ambiguous_instruction | 369 | 25.7% | 12 |
| retrieval_failure | 230 | 49.1% | 9 |
| llm_reasoning | 31 | 100.0% | 6 |

Exact Shapley values (7 oracles, 128 replays each) on multi-error failures: mean credit per type, for episodes where the type is labelled vs. not.

| Type | Mean φ when labelled | Mean φ when not labelled |
|---|---|---|
| stale_graph | 0.680 (18) | 0.000 (22) |
| missed_detection | 0.542 (25) | -0.003 (15) |
| misclassification | 0.490 (1) | -0.001 (39) |
| room_segmentation | 0.313 (19) | 0.014 (21) |
| ambiguous_instruction | 0.317 (12) | 0.006 (28) |
| retrieval_failure | 0.365 (5) | 0.012 (35) |
| llm_reasoning | 0.486 (2) | -0.016 (38) |

## 8. Cost per failed episode

| Method | Median latency | Notes |
|---|---|---|
| (a) rules | 0.00 ms | CPU; feature extraction not included |
| (b) logistic + Platt | 0.60 ms | CPU, fit + predict amortised |
| (c) llm_gpt-5.4-nano_evidence_logprob | 0.75 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_evidence_verbal | 0.90 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_few_evidence_logprob | 0.83 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_few_evidence_verbal | 0.92 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_few_logprob | 0.82 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_few_verbal | 0.92 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_zero_logprob | 0.80 s | GPU; valid JSON 100.0% |
| (c) llm_gpt-5.4-nano_zero_verbal | 0.91 s | GPU; valid JSON 100.0% |
| (d) oracle single-stage | ≈ 9 navigator re-runs | needs ground truth; not deployable |

## Figures

![reliability](figures/reliability.png)

![co-occurrence](figures/cooccurrence.png)

![navigation success](figures/nav_success.png)

