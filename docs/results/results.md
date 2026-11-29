# Attribution results: `dataset_v2.jsonl`

Generated 2026-11-24 20:22 by `diag-attrib report`. 1037 episodes, 866 failed (evaluated). Scenes: v000, v001, v002, v003, v004, v005, v006, v007, v008, v009, v010, v011, v012; 4 scene-grouped folds (fold of each scene: {'v000': 2, 'v001': 0, 'v002': 1, 'v003': 3, 'v004': 3, 'v005': 0, 'v006': 0, 'v007': 2, 'v008': 3, 'v009': 1, 'v010': 0, 'v011': 2, 'v012': 1}).

## 1. Methods on all failed episodes

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) rules | 866 | 0.523 | 0.667 | 0.160 | 0.480 | 0.013 | 0.124 | 0.221 | 0.531 | 0.447 | 0.710 |
| (b) logistic + Platt | 866 | 0.740 | 0.869 | 0.111 | 0.338 | 0.045 | 0.264 | 0.170 | 0.687 | 0.608 | 0.856 |
| (b) logistic, uncalibrated | 866 | 0.746 | 0.871 | 0.109 | 0.326 | 0.033 | 0.253 | 0.169 | 0.701 | 0.670 | 0.846 |
| (d) oracle replay, single stage | 866 | 0.491 | 0.660 | 0.246 | 3.400 | 0.246 | 0.189 | 0.246 | 0.437 | 0.482 | 0.733 |

## 2. LLM attributor vs. baselines

866 failed episodes attributed by every complete LLM run. Calibrated = per-type Platt scaling fitted on the other folds. Incomplete runs (llm_llama3.2-1b_few_evidence_logprob: 678 episodes) are listed in section 2b on their own episodes.

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) rules | 866 | 0.523 | 0.667 | 0.160 | 0.480 | 0.013 | 0.124 | 0.221 | 0.531 | 0.447 | 0.710 |
| (b) logistic + Platt | 866 | 0.740 | 0.869 | 0.111 | 0.338 | 0.045 | 0.264 | 0.170 | 0.687 | 0.608 | 0.856 |
| (c) llm_llama3.2-1b_few_evidence_verbal raw | 866 | 0.307 | 0.496 | 0.320 | 1.069 | 0.306 | 0.020 | 0.365 | 0.185 | 0.175 | 0.288 |
| (c) llm_llama3.2-1b_few_evidence_verbal calibrated | 866 | 0.294 | 0.473 | 0.197 | 0.576 | 0.009 | 0.000 | 0.306 | 0.007 | 0.005 | 0.447 |
| (c) llm_llama3.2-3b_evidence_logprob raw | 866 | 0.357 | 0.559 | 0.290 | 0.819 | 0.245 | 0.017 | 0.450 | 0.182 | 0.150 | 0.140 |
| (c) llm_llama3.2-3b_evidence_logprob calibrated | 866 | 0.344 | 0.542 | 0.194 | 0.569 | 0.014 | 0.008 | 0.306 | 0.079 | 0.053 | 0.458 |
| (c) llm_llama3.2-3b_evidence_verbal raw | 866 | 0.307 | 0.505 | 0.266 | 0.979 | 0.220 | 0.000 | 0.307 | 0.003 | 0.008 | 0.201 |
| (c) llm_llama3.2-3b_evidence_verbal calibrated | 866 | 0.299 | 0.483 | 0.196 | 0.576 | 0.005 | 0.000 | 0.305 | 0.012 | 0.008 | 0.436 |
| (c) llm_llama3.2-3b_few_evidence_logprob raw | 866 | 0.368 | 0.561 | 0.269 | 0.895 | 0.250 | 0.021 | 0.370 | 0.190 | 0.172 | 0.283 |
| (c) llm_llama3.2-3b_few_evidence_logprob calibrated | 866 | 0.348 | 0.534 | 0.193 | 0.566 | 0.020 | 0.015 | 0.295 | 0.186 | 0.079 | 0.524 |
| (c) llm_llama3.2-3b_few_evidence_verbal raw | 866 | 0.311 | 0.520 | 0.331 | 1.309 | 0.320 | 0.018 | 0.384 | 0.213 | 0.188 | 0.282 |
| (c) llm_llama3.2-3b_few_evidence_verbal calibrated | 866 | 0.305 | 0.505 | 0.196 | 0.573 | 0.012 | 0.001 | 0.300 | 0.062 | 0.038 | 0.447 |
| (c) llm_llama3.2-3b_few_logprob raw | 866 | 0.383 | 0.572 | 0.255 | 0.809 | 0.227 | 0.036 | 0.365 | 0.214 | 0.169 | 0.318 |
| (c) llm_llama3.2-3b_few_logprob calibrated | 866 | 0.374 | 0.574 | 0.193 | 0.563 | 0.019 | 0.022 | 0.301 | 0.179 | 0.138 | 0.501 |
| (c) llm_llama3.2-3b_few_verbal raw | 866 | 0.304 | 0.499 | 0.352 | 1.146 | 0.350 | 0.007 | 0.436 | 0.208 | 0.193 | 0.249 |
| (c) llm_llama3.2-3b_few_verbal calibrated | 866 | 0.308 | 0.510 | 0.196 | 0.574 | 0.005 | 0.002 | 0.303 | 0.025 | 0.015 | 0.460 |
| (c) llm_llama3.2-3b_zero_logprob raw | 866 | 0.328 | 0.506 | 0.286 | 0.798 | 0.234 | 0.036 | 0.422 | 0.080 | 0.049 | 0.097 |
| (c) llm_llama3.2-3b_zero_logprob calibrated | 866 | 0.357 | 0.546 | 0.194 | 0.570 | 0.013 | 0.006 | 0.299 | 0.214 | 0.112 | 0.479 |
| (c) llm_llama3.2-3b_zero_verbal raw | 866 | 0.309 | 0.503 | 0.277 | 1.027 | 0.250 | 0.002 | 0.313 | 0.010 | 0.018 | 0.151 |
| (c) llm_llama3.2-3b_zero_verbal calibrated | 866 | 0.304 | 0.481 | 0.196 | 0.575 | 0.011 | 0.002 | 0.300 | 0.112 | 0.057 | 0.488 |
| (d) oracle replay, single stage | 866 | 0.491 | 0.660 | 0.246 | 3.400 | 0.246 | 0.189 | 0.246 | 0.437 | 0.482 | 0.733 |

### 2b. Incomplete LLM runs (own episodes only; not comparable row-to-row with section 2)

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (c) llm_llama3.2-1b_few_evidence_logprob raw | 678 | 0.272 | 0.501 | 0.220 | 0.665 | 0.149 | 0.021 | 0.295 | 0.092 | 0.074 | 0.264 |
| (c) llm_llama3.2-1b_few_evidence_logprob calibrated | 678 | 0.266 | 0.488 | 0.189 | 0.562 | 0.010 | 0.000 | 0.269 | 0.000 | 0.000 | 0.363 |

## 3. Single-error vs. multi-error failed episodes

| Method | n | mAP | AUROC | Brier | NLL | ECE | Subset acc. | Hamming | micro-F1 | macro-F1 | Top-1 hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) rules, single (1 label) | 166 | 0.482 | 0.741 | 0.115 | 0.376 | 0.185 | 0.373 | 0.129 | 0.581 | 0.492 | 0.627 |
| (b) logistic + Platt, single (1 label) | 166 | 0.627 | 0.895 | 0.100 | 0.320 | 0.159 | 0.398 | 0.128 | 0.609 | 0.529 | 0.687 |
| (c) llm_llama3.2-1b_few_evidence_logprob cal., single (1 label) | 166 | 0.150 | 0.483 | 0.152 | 0.489 | 0.159 | 0.000 | 0.143 | 0.000 | 0.000 | 0.127 |
| (c) llm_llama3.2-1b_few_evidence_verbal cal., single (1 label) | 166 | 0.126 | 0.424 | 0.173 | 0.538 | 0.202 | 0.000 | 0.148 | 0.000 | 0.000 | 0.090 |
| (c) llm_llama3.2-3b_evidence_logprob cal., single (1 label) | 166 | 0.236 | 0.559 | 0.168 | 0.521 | 0.199 | 0.042 | 0.161 | 0.070 | 0.055 | 0.127 |
| (c) llm_llama3.2-3b_evidence_verbal cal., single (1 label) | 166 | 0.143 | 0.463 | 0.173 | 0.537 | 0.204 | 0.000 | 0.150 | 0.000 | 0.000 | 0.096 |
| (c) llm_llama3.2-3b_few_evidence_logprob cal., single (1 label) | 166 | 0.219 | 0.544 | 0.166 | 0.519 | 0.194 | 0.078 | 0.164 | 0.120 | 0.054 | 0.127 |
| (c) llm_llama3.2-3b_few_evidence_verbal cal., single (1 label) | 166 | 0.181 | 0.499 | 0.170 | 0.527 | 0.199 | 0.000 | 0.145 | 0.034 | 0.043 | 0.084 |
| (c) llm_llama3.2-3b_few_logprob cal., single (1 label) | 166 | 0.234 | 0.585 | 0.164 | 0.509 | 0.197 | 0.102 | 0.174 | 0.179 | 0.123 | 0.163 |
| (c) llm_llama3.2-3b_few_verbal cal., single (1 label) | 166 | 0.162 | 0.488 | 0.172 | 0.533 | 0.202 | 0.012 | 0.147 | 0.023 | 0.020 | 0.084 |
| (c) llm_llama3.2-3b_zero_logprob cal., single (1 label) | 166 | 0.177 | 0.498 | 0.172 | 0.534 | 0.199 | 0.018 | 0.204 | 0.048 | 0.028 | 0.096 |
| (c) llm_llama3.2-3b_zero_verbal cal., single (1 label) | 166 | 0.149 | 0.447 | 0.172 | 0.535 | 0.202 | 0.006 | 0.170 | 0.010 | 0.007 | 0.120 |
| (d) oracle, single (1 label) | 166 | 0.488 | 0.895 | 0.137 | 1.890 | 0.137 | 0.717 | 0.137 | 0.661 | 0.641 | 0.753 |
| (a) rules, multi (2+ labels) | 700 | 0.540 | 0.664 | 0.171 | 0.504 | 0.046 | 0.064 | 0.242 | 0.524 | 0.429 | 0.730 |
| (b) logistic + Platt, multi (2+ labels) | 700 | 0.765 | 0.868 | 0.114 | 0.342 | 0.052 | 0.233 | 0.180 | 0.697 | 0.614 | 0.896 |
| (c) llm_llama3.2-1b_few_evidence_logprob cal., multi (2+ labels) | 512 | 0.307 | 0.488 | 0.201 | 0.586 | 0.051 | 0.000 | 0.310 | 0.000 | 0.000 | 0.439 |
| (c) llm_llama3.2-1b_few_evidence_verbal cal., multi (2+ labels) | 700 | 0.336 | 0.480 | 0.202 | 0.585 | 0.051 | 0.000 | 0.344 | 0.008 | 0.005 | 0.531 |
| (c) llm_llama3.2-3b_evidence_logprob cal., multi (2+ labels) | 700 | 0.375 | 0.535 | 0.200 | 0.580 | 0.048 | 0.000 | 0.341 | 0.080 | 0.050 | 0.537 |
| (c) llm_llama3.2-3b_evidence_verbal cal., multi (2+ labels) | 700 | 0.339 | 0.482 | 0.202 | 0.585 | 0.050 | 0.000 | 0.342 | 0.013 | 0.008 | 0.517 |
| (c) llm_llama3.2-3b_few_evidence_logprob cal., multi (2+ labels) | 700 | 0.381 | 0.531 | 0.199 | 0.577 | 0.054 | 0.000 | 0.326 | 0.194 | 0.082 | 0.619 |
| (c) llm_llama3.2-3b_few_evidence_verbal cal., multi (2+ labels) | 700 | 0.338 | 0.504 | 0.202 | 0.584 | 0.051 | 0.001 | 0.337 | 0.065 | 0.038 | 0.533 |
| (c) llm_llama3.2-3b_few_logprob cal., multi (2+ labels) | 700 | 0.408 | 0.574 | 0.200 | 0.576 | 0.050 | 0.003 | 0.331 | 0.179 | 0.134 | 0.581 |
| (c) llm_llama3.2-3b_few_verbal cal., multi (2+ labels) | 700 | 0.346 | 0.510 | 0.201 | 0.583 | 0.049 | 0.000 | 0.340 | 0.026 | 0.015 | 0.549 |
| (c) llm_llama3.2-3b_zero_logprob cal., multi (2+ labels) | 700 | 0.401 | 0.552 | 0.199 | 0.579 | 0.050 | 0.003 | 0.322 | 0.234 | 0.120 | 0.570 |
| (c) llm_llama3.2-3b_zero_verbal cal., multi (2+ labels) | 700 | 0.341 | 0.477 | 0.202 | 0.585 | 0.052 | 0.001 | 0.331 | 0.123 | 0.061 | 0.576 |
| (d) oracle, multi (2+ labels) | 700 | 0.500 | 0.635 | 0.272 | 3.758 | 0.272 | 0.064 | 0.272 | 0.389 | 0.426 | 0.729 |

## 4. Per-type metrics

| Method | Type | Prevalence | AUROC | AP | Brier | NLL | ECE |
|---|---|---|---|---|---|---|---|
| (a) rules | stale_graph | 0.33 | 0.514 | 0.338 | 0.222 | 0.636 | 0.003 |
| (a) rules | missed_detection | 0.35 | 0.527 | 0.398 | 0.217 | 0.626 | 0.005 |
| (a) rules | misclassification | 0.21 | 0.549 | 0.249 | 0.162 | 0.503 | 0.014 |
| (a) rules | room_segmentation | 0.45 | 0.725 | 0.628 | 0.188 | 0.563 | 0.055 |
| (a) rules | ambiguous_instruction | 0.46 | 0.688 | 0.632 | 0.203 | 0.597 | 0.002 |
| (a) rules | retrieval_failure | 0.23 | 0.676 | 0.547 | 0.120 | 0.397 | 0.003 |
| (a) rules | llm_reasoning | 0.09 | 0.993 | 0.866 | 0.010 | 0.037 | 0.009 |
| (b) logistic + Platt | stale_graph | 0.33 | 0.691 | 0.477 | 0.207 | 0.602 | 0.054 |
| (b) logistic + Platt | missed_detection | 0.35 | 0.790 | 0.586 | 0.175 | 0.509 | 0.045 |
| (b) logistic + Platt | misclassification | 0.21 | 0.771 | 0.369 | 0.141 | 0.427 | 0.044 |
| (b) logistic + Platt | room_segmentation | 0.45 | 0.934 | 0.901 | 0.103 | 0.327 | 0.058 |
| (b) logistic + Platt | ambiguous_instruction | 0.46 | 0.896 | 0.867 | 0.134 | 0.418 | 0.057 |
| (b) logistic + Platt | retrieval_failure | 0.23 | 1.000 | 1.000 | 0.004 | 0.031 | 0.026 |
| (b) logistic + Platt | llm_reasoning | 0.09 | 0.998 | 0.981 | 0.012 | 0.053 | 0.030 |
| (c) llm_llama3.2-3b_few_logprob cal. | stale_graph | 0.33 | 0.502 | 0.334 | 0.224 | 0.641 | 0.022 |
| (c) llm_llama3.2-3b_few_logprob cal. | missed_detection | 0.35 | 0.497 | 0.335 | 0.227 | 0.646 | 0.008 |
| (c) llm_llama3.2-3b_few_logprob cal. | misclassification | 0.21 | 0.536 | 0.218 | 0.165 | 0.511 | 0.007 |
| (c) llm_llama3.2-3b_few_logprob cal. | room_segmentation | 0.45 | 0.551 | 0.483 | 0.246 | 0.685 | 0.031 |
| (c) llm_llama3.2-3b_few_logprob cal. | ambiguous_instruction | 0.46 | 0.541 | 0.504 | 0.248 | 0.689 | 0.030 |
| (c) llm_llama3.2-3b_few_logprob cal. | retrieval_failure | 0.23 | 0.562 | 0.276 | 0.175 | 0.536 | 0.019 |
| (c) llm_llama3.2-3b_few_logprob cal. | llm_reasoning | 0.09 | 0.826 | 0.467 | 0.066 | 0.234 | 0.021 |

## 5. Ablation: evidence feature groups for (b) logistic + Platt

| Features | mAP | AUROC | Brier | ECE |
|---|---|---|---|---|
| all (29) | 0.740 | 0.869 | 0.111 | 0.045 |
| without graph-match | 0.716 | 0.848 | 0.118 | 0.041 |
| without retrieval | 0.627 | 0.818 | 0.139 | 0.046 |
| without choice | 0.710 | 0.854 | 0.118 | 0.046 |
| without confidence | 0.741 | 0.871 | 0.110 | 0.044 |
| without node-meta | 0.730 | 0.861 | 0.112 | 0.040 |
| only graph-match (+ instruction form) | 0.505 | 0.733 | 0.155 | 0.039 |
| only retrieval (+ instruction form) | 0.570 | 0.767 | 0.133 | 0.038 |
| only choice (+ instruction form) | 0.485 | 0.718 | 0.156 | 0.031 |
| only confidence (+ instruction form) | 0.466 | 0.693 | 0.165 | 0.046 |
| only node-meta (+ instruction form) | 0.454 | 0.668 | 0.165 | 0.039 |

## 6. Navigation success per planned error combination (all episodes)

| Planned errors | Episodes | Success |
|---|---|---|
| clean | 40 | 72.5% |
| stale | 40 | 25.0% |
| missed | 40 | 17.5% |
| misclass | 40 | 17.5% |
| room | 40 | 75.0% |
| ambig | 40 | 37.5% |
| retrieval | 40 | 30.0% |
| llm | 40 | 0.0% |
| stale + missed | 40 | 7.5% |
| stale + room | 40 | 7.5% |
| stale + ambig | 40 | 5.0% |
| stale + retrieval | 40 | 15.0% |
| missed + room | 40 | 12.5% |
| missed + ambig | 40 | 0.0% |
| misclass + room | 40 | 12.5% |
| misclass + ambig | 40 | 10.0% |
| stale + misclass | 40 | 7.5% |
| room + ambig | 40 | 20.0% |
| room + retrieval | 40 | 30.0% |
| ambig + retrieval | 40 | 15.0% |
| ambig + llm | 40 | 0.0% |
| stale + missed + ambig | 40 | 0.0% |
| stale + room + retrieval | 40 | 10.0% |
| misclass + room + ambig | 40 | 0.0% |
| missed + room + ambig | 40 | 0.0% |
| room + ambig + retrieval | 37 | 0.0% |

## 7. Counterfactual oracle replay as a label check

- replay without oracles reproduces the failure: 95.7% of 866 failed episodes
- all 7 oracles together fix the failure: 96.2%

| Type | Labelled | Fixed by its own oracle (recall of labels) | Oracle fixes but not labelled |
|---|---|---|---|
| stale_graph | 289 | 26.6% | 31 |
| missed_detection | 299 | 40.8% | 43 |
| misclassification | 181 | 42.5% | 37 |
| room_segmentation | 393 | 17.3% | 44 |
| ambiguous_instruction | 402 | 24.4% | 26 |
| retrieval_failure | 197 | 40.6% | 42 |
| llm_reasoning | 81 | 71.6% | 7 |

## 8. Cost per failed episode

| Method | Median latency | Notes |
|---|---|---|
| (a) rules | 0.00 ms | CPU; feature extraction not included |
| (b) logistic + Platt | 0.72 ms | CPU, fit + predict amortised |
| (c) llm_llama3.2-1b_few_evidence_logprob | 0.50 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-1b_few_evidence_verbal | 0.63 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_evidence_logprob | 0.44 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_evidence_verbal | 0.53 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_few_evidence_logprob | 0.70 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_few_evidence_verbal | 0.81 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_few_logprob | 0.64 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_few_verbal | 0.74 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_zero_logprob | 0.43 s | GPU; valid JSON 100.0% |
| (c) llm_llama3.2-3b_zero_verbal | 0.51 s | GPU; valid JSON 100.0% |
| (d) oracle single-stage | ≈ 9 navigator re-runs | needs ground truth; not deployable |

## Figures

![reliability](figures/reliability.png)

![co-occurrence](figures/cooccurrence.png)

![navigation success](figures/nav_success.png)

