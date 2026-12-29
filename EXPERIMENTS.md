# Experiment guide

## Offline CPU checks

Run from the repository root. The verifier uses temporary directories. To inspect the tables afterward, set `WORK` to an absolute directory outside the checkout and run the analysis separately.

```sh
python3 -I -B -S verify.py
python3 -I -B -S verify.py --control
python3 -I -B -S results/analyze.py --output-dir "$WORK/tables"
```

The analysis writes eight CSVs and three JSON files. It checks reported quantities against the inputs where available. The verifier checks all generated fields, rounding floating-point values to ten significant digits for portability. The checksums cover the exact bytes of every release file except the checksum list itself. To authenticate the distribution, compare against an independently trusted copy.

| Paper location | What to inspect |
|---|---|
| §1 and §6 | The introduction and conclusion draw on the comparisons below. |
| §2, Appendix A | [Exact operator examples](operators/README.md) use the executed forward with straight-through derivatives for rounding. |
| §3.1–3.2, Appendices B–C | In `attention_tables.csv`, compare reuse and new rounding within each step-999 fork. Keep the emulated and TE backward comparisons separate. `attention_calibration_summary.json` and `te_gradient_probe_counts.csv` check controls. |
| §3.3, Appendix C | `attention_costs.csv` separates whole-step costs, retaining a BF16 output and recomputing the correction inside one backward call. |
| §4.1–4.2, Appendices A–B | `weight_use_summary.csv` counts 16 of 16 layers above the control threshold at each BF16 checkpoint. The exact attention enumeration and one-copy construction check the conflicting requirements. |
| §4.3, Appendices B–C | `store_contrasts.csv` reports 26 comparisons. Three `continuation_*.csv` files track changes in separate continuations. `normalization_summary.json` checks the final normalization probe. |
| §5, Appendix D | [The checker and operator experiments](operators/README.md) include the exact mutations and recorded outcomes of all three prospective tests. |
| Appendix B | [Recorded builds](ENVIRONMENT.md) and [training compute](results/compute_summary.json) give the reproduction conditions and budget. |

For example, the six-bit R/R minus U/R endpoint gap with the store disabled at evaluation is −0.00425 nats. Its pooled 95% interval lies inside ±0.010. In the separate continuations at step 6749, R/R has lower gain RMS in all 16 layers for both seeds.

## Optional CPU reruns

With PyTorch available, these commands check native backward execution, random-state restoration, the FP8 CPU fixture, and the tensor estimators. The [operator guide](operators/README.md) gives the longer statistical runs and explains the recorded prediction misses.

```sh
python3 -B operators/smoke_cpu.py
python3 -B training/probes/store_site_statistics.py --selftest
python3 -B training/probes/store_paired.py --selftest
```

## GPU reruns

Follow [environment and data preparation](ENVIRONMENT.md), then use the [training recipes](training/README.md). Only launcher commands with `--execute` start training. The direct FP8 measurement, Triton benchmark and GPU checkpoint probes run immediately. The [results guide](results/README.md) describes the comparison groups, thresholds and input statistics. Full logs are required to identify fresh excursions and measure step times. The supplied analysis starts with summaries.

## Training compute

| Counted work | GPUs per run | GPU-hours |
|---|---:|---:|
| 123 training runs | 8 | 6,899.54 |
| 10 TE-native and round-to-nearest forks | 4 | 178.50 |
| 3 additional 1.5B parent prefixes, steps 0–2999 inclusive | 8 | 168.22 |
| **133 runs plus 3 prefixes** | | **7,246.26** |

The paper reports **7,246 GPU-hours**. The 25 from-scratch 390M runs on the 20,000-step schedule used a median of 85 GPU-hours, ranging from 66 to 178.

Each logged step interval in milliseconds contributes its duration times the GPU count divided by 3,600,000. This includes intervening evaluation and checkpoint time. A shared parent outside the counted runs contributes once through the latest required fork. The census excludes startup, time after the last logged interval, unused or voided runs, smoke tests, standalone probes and kernel benchmarks. Offline checks sum the released groups and check the reported count, median and range. Per-step logs and individual run times are excluded.
