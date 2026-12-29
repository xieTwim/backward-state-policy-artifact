# Exact checks and operator experiments

These programs implement the reference in §2, the examples in §4 and Appendix A, and the checker and operator tests in §5 and Appendix D. `results/` contains the final numerical outputs used in the paper. Rational quantities are stored as strings so their exact values are retained. A JSON `null` in a mask-agreement field means the experiment has no dropout mask.

The exact checks use only Python's standard library (Python 3.10 or later).

```bash
python3 -B operators/run_exact.py
```

The command runs the checker, seven exact operator checks and their mutations, the two-stage example, the optimization model, attention enumeration, one-copy construction, and the complete derivative calculation. It compares the four saved exact-result files with a fresh computation. The expected final line is `All exact checks passed.` Deliberate faults are tested as part of this command.

| Program | Paper content |
| --- | --- |
| `optimization.py` | Appendix A · expected loss, updates, shared-value obstruction, and R/R stationary point |
| `attention_enumeration.py` | Appendix A · both cells, both rounding laws, eleven statements and six mutation types |
| `one_copy.py` | Appendix A · symmetric null cell and the one-copy operator |
| `curl.py` | Appendix A · both derivative blocks under both symmetric laws, plus the grid-rounding null-cell boundary |
| `checker.py`, `oracle.py`, `oracle_mutations.py` | Appendix D · bounded verdicts and exact checks |
| `two_stage.py` | Appendix D · separate and shared draws in a composed backward |
| `checkpoint.py`, `checkpoint_width512.py` | Appendix D · the two checkpoint configurations |
| `logsoftmax.py`, `logsoftmax_eps05.py` | Appendix D · the two log-softmax configurations |
| `fp8_attention.py` | Appendix D · eight direct FP8 backward calls and controls |

In `optimization.py`, S means the paper's U (original) and F means N (new rounding). In the attention enumeration, `POLICY-ROLE` is U/R, `POLICY-REPLAY` is R/R, `POLICY-IDEAL` is U/U, `POLICY-REFRESH` is N/N, and `POLICY-SWAP` is R/U. `J_lap` in `one_copy.py` is the paper's K operator. `SYM_INDEP` in `curl.py` means error amplitude independent of p. `SYM_DEP` means amplitude proportional to p. Entries remain independently rounded under both laws.

The CPU operator experiments use PyTorch. The reported runs used PyTorch 2.14.0. Install [the optional CPU requirements](../requirements-cpu.txt) for a short execution check.

```bash
python3 -B operators/smoke_cpu.py
```

This checks native backward execution, restored-random-state identities, the real bfloat16 identity, and the FP8 experiment's CPU self-test. The full statistical runs below write to an existing directory named by `WORK` outside the checkout.

```bash
python3 -B operators/checkpoint.py --json "$WORK/checkpoint.json"
python3 -B operators/checkpoint_width512.py --json "$WORK/checkpoint_width512.json"
python3 -B operators/logsoftmax.py --json "$WORK/logsoftmax.json"
python3 -B operators/logsoftmax_eps05.py --json "$WORK/logsoftmax_eps05.json"
```

Seeds, sample counts, predictions, and decision thresholds are in each program. `fires` records whether all parts of a statement's rule held. The supplied first checkpoint result includes the S6 miss. The first log-softmax result includes the LS4 miss and the predicted LS5b miss (`fires_B_contrast: false`). Appendix D records these outcomes. A rerun on another software build may change floating-point statistics.

The direct FP8 run requires a Hopper GPU, Transformer Engine 2.13, PyTorch 2.13, and cuDNN 9.20. The reported device was NVIDIA H20. It uses E4M3 forward tensors and E5M2 backward tensors. The program checks the backend, scales, decoded values, local invariants, and repeated calls before reporting a result.

```bash
python3 -B operators/fp8_attention.py --selftest
python3 -B operators/fp8_attention.py --read --out "$WORK/fp8_attention.json"
```
