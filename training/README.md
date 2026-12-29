# Training and checkpoint probes

Section 3 and Appendices B–C cover attention; Section 4 and Appendices B.4 and C.4 cover normalization; Appendix B.1 records the software builds and Appendix B.5 the compute budget. The launcher prints a command and its environment by default. **Adding `--execute` starts training** on eight GPUs, or four for `te-fork`.

## Set up the working directory

Follow [the data preparation instructions](../ENVIRONMENT.md). From the repository root, run these commands in Bash with `WORK` set to that same absolute directory outside the checkout.

```bash
export TRAIN="$PWD/training"
export PYTHONDONTWRITEBYTECODE=1
cd "$WORK"
export DATA_DIR="$PWD/data/fineweb_edu_10bt/nemo"
mkdir -p outputs/probes
```

The launcher defaults to `data/fineweb_edu_10bt/nemo`. Override it with `--data`. Use a new output directory for each run. Keep each checkpoint with its `run_meta*.json` file. Only load trusted full-state checkpoints.

## Attention (§3, Appendices B.2–B.3, C.1–C.3, C.5)

Start the 390M models from scratch for 20,000 steps. Repeat the four arms with seeds 0, 1 and 2. Use the earlier build except for the seed-2 BF16 reference on cu129. For the cu130 repeat, run the three `scratch` arms with seeds 0 and 2.

```bash
python3 "$TRAIN/run.py" scratch --arm bf16 --seed 0 --out outputs/bf16_s0
python3 "$TRAIN/run.py" scratch --arm fp8 --seed 0 --out outputs/fp8_s0
python3 "$TRAIN/run.py" scratch --arm bf16-backward --seed 0 --out outputs/bwd_s0
python3 "$TRAIN/run.py" saved-output --arm sr --seed 0 --out outputs/saved_output_s0
```

### Reuse and independent rounding (§3.1)

Train the 3,000-step FP8 parents without decay for seeds 0 and 1. Fork after step 999 for updates 1000–3999. Use parent and rounding seed pairs `(0,1)`, `(0,2)` and `(1,1)`. Both rounding seeds use the rounding-seed-1 control. Repeat `(0,1)` on cu130 for the software comparison.

```bash
python3 "$TRAIN/run.py" parent --arm fp8 --seed 0 --out outputs/parent_s0
parent=outputs/parent_s0/ckpt_999.pt
python3 "$TRAIN/run.py" coupling --arm reuse --seed 0 --rounding-seed 1 --resume "$parent" --out outputs/reuse_s0
python3 "$TRAIN/run.py" coupling --arm new --seed 0 --rounding-seed 1 --resume "$parent" --out outputs/new_s0
python3 "$TRAIN/run.py" coupling --arm control --seed 0 --rounding-seed 1 --resume "$parent" --out outputs/control_s0
```

For the Transformer Engine (TE) backward on cu130, run the same three pairs. With `reuse`, the backward reads the draw consumed by the next layer. With `new`, it reads an independent draw. The round-to-nearest controls use `te-output` (the next layer consumes a stochastic rounding) and `native` (unchanged training) for both parent seeds. These ten forks use four GPUs with gradient accumulation 8. Comparison with the eight-GPU emulated control also includes a change in reduction order.

```bash
python3 "$TRAIN/run.py" te-fork --arm reuse --seed 0 --rounding-seed 1 --resume "$parent" --out outputs/te_reuse_s0
python3 "$TRAIN/run.py" te-fork --arm new --seed 0 --rounding-seed 1 --resume "$parent" --out outputs/te_new_s0
python3 "$TRAIN/run.py" te-fork --arm te-output --seed 0 --resume "$parent" --out outputs/te_output_s0
python3 "$TRAIN/run.py" te-fork --arm native --seed 0 --resume "$parent" --out outputs/te_native_s0
```

For the step-1999 forks and selected-row experiments in Appendices C.2–C.3, use `--seed 0 --resume outputs/parent_s0/ckpt_1999.pt`. Apply the outcome rule and reference of each [comparison](../results/attention_runs.json) separately.

| Recipe | Arms | Change |
|---|---|---|
| `vendor-fork` | `pass`, `sr` (rounding seeds 1 and 2), `rtn` | Substitute the saved output in TE |
| `high-reference` | `control` | Higher-precision reference for the wrapper |
| `row-repair` | `native`, `control`, `bf16-store`, `saturated`, `other` | Change selected rows in the emulation |
| `independent-output` | `new` (rounding seeds 1 and 2) | Supply an independent output |
| `mirror` | `native`, `control`, `reflected`, `reflected-control` | Reflect the output error |

### Backward interventions and scale (§3.2)

On cu130, `d-correction` adds the change in query and key gradients from replacing the attention correction term D with the row sum of P times dP, computed elementwise in FP32 after TE's casts. The `zero` arm sets the correction to zero. Compare with `scratch --arm bf16` on cu130 for seeds 0 and 2.

```bash
python3 "$TRAIN/run.py" d-correction --arm correction --seed 0 --out outputs/correction_s0
python3 "$TRAIN/run.py" d-correction --arm zero --seed 0 --out outputs/correction_zero_s0
```

For the untied 1.5B model, run `large-parent` on the earlier build with seed 0 for `bf16`, `fp8` and `bf16-backward`. Resume each arm with its own `ckpt_2999.pt` and `large-resume` through step 4999. Restarting restores the optimizer and random state but adds an evaluation and resets runtime caches. On cu130, start seed 1 from scratch for all three arms. For seed 0, continue `bf16` and `bf16-backward` from step 4499 through 9999, repeating steps 4500–4999 on cu130.

```bash
python3 "$TRAIN/run.py" large-parent --arm bf16-backward --seed 0 --out outputs/large_parent_bwd_s0
python3 "$TRAIN/run.py" large-resume --arm bf16-backward --seed 0 --resume outputs/large_parent_bwd_s0/ckpt_2999.pt --out outputs/large_resume_bwd_s0
python3 "$TRAIN/run.py" large-newer --arm fp8 --seed 1 --out outputs/large_fp8_s1
python3 "$TRAIN/run.py" large-newer --arm bf16-backward --seed 0 --resume outputs/large_resume_bwd_s0/ckpt_latest.pt --out outputs/large_bwd_s0_10k
```

Scale histories and saved-output random streams in the emulations are process-local. Run each segment uninterrupted after its specified fork.

### Timing and memory (§3.3)

Run `base` then `keep` on the same cu130 node for 80 steps each. Take the median over steps 20–79 in `loss.csv` and read peak allocated memory from the training log. Holding a BF16 output through backward measures copy time and storage. The separate one-GPU Triton benchmark checks a dense reference and records backward timings under `ms_N4096`. Compare `stored/fp32/none` with `consistent/fp32/none`.

```bash
python3 "$TRAIN/run.py" keep-copy --arm base --out outputs/keep_base
python3 "$TRAIN/run.py" keep-copy --arm keep --out outputs/keep_copy
python3 "$TRAIN/common/attention_triton_fp8.py" outputs/triton_timing.json
```

## Normalization (§4, Appendices B.4 and C.4)

Use both seeds 0 and 1 for each arm at the widths listed below. The first symbol specifies the gain read and the second the weight read. The [result guide](../results/README.md) defines the symbols and interval calculations.

| Arm | Code name | Bits |
|---|---|---|
| `U/R` | REFERENCE | 6, 5 |
| `U/U` | SOURCE | 6, 5 |
| `U/N` | SF | 5 |
| `R/R` | REPLAY | 6, 5 |
| `R/N` | REVERSED | 6 |
| `N/R` | ROLE | 6 |
| `N/N` | REFRESH | 6 |
| `U/R+noise` (labeled `U/R+epsilon` in results) | NOISE | 6, 5 |
| `bf16` | No store | 6-bit control |

```bash
python3 "$TRAIN/run.py" store --arm U/R --bits 6 --seed 0 --out outputs/store6_ur_s0
python3 "$TRAIN/run.py" store --arm bf16 --bits 6 --seed 0 --out outputs/store_bf16_s0
python3 "$TRAIN/run.py" store --arm U/N --bits 5 --seed 0 --out outputs/store5_un_s0
python3 "$TRAIN/run.py" continuation --arm U/R --seed 0 --resume outputs/store_bf16_s0/ckpt_5999.pt --out outputs/onset_ur_s0
```

The six-bit runs used cu129. The five-bit runs and continuations used cu130. Continue the BF16 control with `U/R`, `U/U`, `R/R` and `off` at six bits. The `off` arm computes the store without consuming it. Continuations keep the 8,000-step schedule and stop at step 6749.

## Frozen checkpoint probes

The gain reader runs on CPU. The other probes use one CUDA GPU. For the TE probe use both parent seeds at step 999 and seed 0 at step 1999, changing `--state` and using a fresh `--out` file each time (appending writes 128 per-window lines plus 16 summary lines with `"summary": true` per checkpoint, reading eight held-out validation micro-batches of 4 sequences × 4096 tokens). For the snapshot use BF16 seeds 0 and 2 at step 19999. Repeat the final normalization probe with `STORE=e4m3` and `STORE=rtn` and separate output files.

```bash
python3 "$TRAIN/probes/te_pairing.py" --code "$TRAIN/code/te_native_fork" --ckpt outputs/parent_s0/ckpt_999.pt --state r0_999 --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --windows 8 --draws 16 --out outputs/probes/te_pairing_r0_999.jsonl
CKPT=outputs/bf16_s0/ckpt_19999.pt OUT=outputs/probes/snapshot_s0.json NB=768 MBS=1 BITS=6 PSEED=1234 python3 "$TRAIN/probes/store_snapshot.py"
CKPT=outputs/bf16_s0/ckpt_19999.pt OUT=outputs/probes/final_norm_sr.json NB=32 STORE=sr VAL_BASE=0 SEED=0 python3 "$TRAIN/code/scratch/probe_final_norm.py"
```

For the paired probe run all 26 states. Start at step 5999 with `NOSTORE=1`, then unset it and probe each continuation at 6249, 6499 and 6749. The probe identifies `off` from run metadata. Keep the same windows, eight blocks and rounding streams across states, including the explicit `FRESH_BUMP` override. The fields `energy_overall` and `energy_loo` estimate squared mean error and its leave-one-block values.

```bash
CKPT=outputs/onset_ur_s0/ckpt_6749.pt OUT=outputs/probes/onset_ur_s0_6749.json NB=472 MBS=1 BITS=6 PSEED=5150 WOFF=768 FRESH_BUMP=1000003 LAYERS=15 NBLOCK=8 W0_CKPT=outputs/store_bf16_s0/ckpt_5999.pt W0_ITER=5999 python3 "$TRAIN/probes/store_paired.py"
python3 "$TRAIN/probes/gain_norms.py" --runs outputs --out outputs/probes/gains.json --states store_bf16_s0:5999 onset_ur_s0:6249 onset_ur_s0:6499 onset_ur_s0:6749
```
