# Recompute the training results

From the repository root, set `WORK` to an absolute directory outside the checkout. The analysis uses Python 3.10 or newer and the standard library.

```sh
python3 -I -B -S results/analyze.py --output-dir "$WORK/tables"
```

The command writes eight CSV tables and three JSON summaries. [The verifier](../verify.py) compares every output with the expected result. The input files contain endpoints and sufficient statistics. The [training guide](../training/README.md) explains how to collect new measurements.

| Input | Paper location | What the analysis checks |
|---|---|---|
| [Attention runs](attention_runs.json) | §3.1–3.2, Appendices B.2–B.3, C.1–C.3, C.5 | Training and validation gaps for 73 rows in 13 comparisons |
| [Calibration](attention_calibration.json) | Appendices B.1–B.2, C.2–C.3 | Query and key gradient distance ranges, software shifts and copy-error ratios |
| [Attention costs](attention_costs.json) | §3.3, Table 3, Appendix C.5 | Per-path medians, ratios and peaks, output retention and kernel recomputation |
| [TE gradient probe](te_gradient_probe.json) | §3.1, Appendix C.5 | Layer counts over eight held-out micro-batches at three checkpoints |
| [Weight-use probe](weight_use_probe.json) | §4.1, Appendix B.4 | Counts above the largest unconsumed-store control at two BF16 checkpoints |
| [Store endpoints](store_endpoints.csv) and [intervals](store_intervals.json) | §4.3, Appendix B.4 | Paired and pooled intervals for 26 contrasts at five and six bits |
| [Continuation states](continuation_states.json) | §4.3, Appendix B.4 | Paired jackknife intervals, gain drift and weight projections for 26 states |
| [Normalization probe](normalization_probe.json) | Appendix C.4 | Per-window signs, rounding error, control statistics and scaling across formats |
| [Compute summary](compute_summary.json) | Appendix B.5 | Run groups, parent prefixes, summed GPU-hours and the 390M median/range |

## Read the comparisons

Losses are in nats. Gaps subtract the matching reference within a comparison. The same run can appear as a reference more than once. Steps start at zero. The 390M forks count any excursion, including a recovered one. The from-scratch and 1.5B comparisons use a surviving excursion on a 100-step grid. The 1.5B rule omits the late-logit condition. Outcomes and onset steps come from the recorded runs. The full trajectories are unavailable here.

The four-GPU TE forks use the eight-GPU emulated control with the same parent seed and rounding seed 1. This also changes reduction order. The field `first_logit_1e3` records the first probe at which a logit reaches 1,000. The TE gradient probe uses the standard deviation across eight windows for each layer.

## Read the normalization statistics

U denotes the original value, R the rounded value used in the forward pass and N a fresh rounding. Gain use comes first, then weight use. `U/R+epsilon` adds independent zero-mean noise at the weight read.

The pooled model fits policy and seed effects with one residual variance per bit width and evaluation mode. It excludes the BF16 control. The 95% critical values are 2.447 for six degrees of freedom, 2.776 for four, and 12.706 for the paired analysis with one. The equivalence margin is ±0.010 nats. Store-disabled evaluation is primary. Store-enabled evaluation and paired intervals test sensitivity.

The continuation field `energy` estimates a squared mean gradient error and can be negative. Paired intervals use the same eight blocks and a critical value of 2.365 with seven degrees of freedom. For the final normalization probe, compare `T_sym` with ±`tau_w` in each window. `T_ind` is the independent-copy control. The predicted scaling is the squared ratio of the mean windowwise rounding RMS values.
