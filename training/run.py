#!/usr/bin/env python3
"""Print one paper training command, or execute it with --execute."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

POLICIES = {"U/R": "REFERENCE", "U/U": "SOURCE", "U/N": "SF", "R/R": "REPLAY",
            "R/N": "REVERSED", "N/R": "ROLE", "N/N": "REFRESH", "U/R+noise": "NOISE"}


def configuration(a):
    c = dict(DATA="nemo", DATA_DIR=str(Path(a.data).resolve()), OUT_DIR=str(Path(a.out).resolve()),
             SEED=a.seed, DATA_SEED=a.seed, N_LAYER=16, N_EMBD=1024, N_HEAD=8,
             N_KV_HEAD=4, FFN=4096, SEQ=4096, TIE=1, VOCAB=0, ATTN="te",
             FP8=1, FP8_DPA=1, NVTE_FP8_DPA_BWD=1, FP8_FORMAT="HYBRID", FP8_HIST=1024,
             FP8_MARGIN=0, GBS=128, MBS=4, LR=1e-3, MIN_LR=1e-8, WARMUP=5000,
             MAX_ITERS=3000, DECAY_ITERS=0, WD=0.1, BETA1=0.9, BETA2=0.95,
             ADAM_EPS=1e-8, CLIP=1.0, EVAL_EVERY=250, EVAL_SAMPLES=128,
             PROBE_EVERY=50, PROBE_T=1024, CKPT_EVERY=500, CKPT_KEEP_EVERY=1000,
             NONFINITE_STOP=50, FULLSTATE_RESUME="", NP_ON="")
    variant = a.recipe.replace("-", "_")
    if a.recipe in ("parent", "scratch", "large-parent", "large-resume"):
        if a.arm == "bf16":
            c.update(FP8=0, FP8_DPA=0)
        elif a.arm == "bf16-backward":
            c.update(ATTN="te_cons", CONS_OPERANDS="quant")
        elif a.arm != "fp8":
            raise ValueError("arm must be bf16, fp8, or bf16-backward")
        if a.recipe == "scratch":
            c.update(MAX_ITERS=20000, DECAY_ITERS=4000, CKPT_KEEP_EVERY=2000)
        elif a.recipe.startswith("large-"):
            c.update(N_EMBD=2048, N_HEAD=16, N_KV_HEAD=8, FFN=8192, TIE=0,
                     LR=2.5e-4, WARMUP=2500, GBS=256, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            variant = "parent" if a.recipe == "large-parent" else "large_resume"
            c["MAX_ITERS"] = 3000 if a.recipe == "large-parent" else 5000
    elif a.recipe == "saved-output":
        if a.arm != "sr":
            raise ValueError("saved-output arm is sr")
        c.update(MAX_ITERS=20000, DECAY_ITERS=4000, CKPT_KEEP_EVERY=2000,
                 NX_PO="sr", PO_SEED=a.seed + 1)
    elif a.recipe in ("coupling", "mirror", "row-repair", "independent-output", "vendor-fork", "high-reference"):
        c.update(NX_CAST="native", NX_FIX="none", NX_HIST=1024,
                 NX_FIX_LAYERS="all", NX_D_LAYERS="all", CPL_DEBUG=0,
                 CKPT_EVERY=1000, CKPT_KEEP_EVERY=1000)
        if a.recipe == "high-reference":
            if a.arm != "control":
                raise ValueError("high-reference arm is control")
            c.update(ATTN="te_nat", NX_D="b", NX_CAST="high")
        elif a.recipe == "coupling":
            if a.arm not in ("reuse", "new", "control"):
                raise ValueError("coupling arm must be reuse, new, or control")
            c.update(MAX_ITERS=4000, ATTN="te_cpl", CPL="sr", CPL_SEED=a.rounding_seed,
                     CPL_RHO=0 if a.arm == "new" else 1, NX_D="b" if a.arm == "control" else "o8")
        elif a.recipe == "mirror":
            variant = "coupling"
            if a.arm not in ("native", "control", "reflected", "reflected-control"):
                raise ValueError("mirror arm: native, control, reflected, reflected-control")
            c.update(ATTN="te_cpl" if a.arm.startswith("reflected") else "te_nat",
                     CPL="mir", CPL_SEED=1, NX_D="b" if "control" in a.arm else "o8")
        elif a.recipe == "row-repair":
            if a.arm not in ("native", "control", "bf16-store", "saturated", "other"):
                raise ValueError("row-repair arm: native, control, bf16-store, saturated, other")
            c.update(ATTN="te_nat", NX_D={"native": "o8", "bf16-store": "s16"}.get(a.arm, "b"),
                     NX_D_ROWS={"saturated": "sat", "other": "unsat"}.get(a.arm, "all"), NX_D_SAT=0.9)
        elif a.recipe == "independent-output":
            if a.arm != "new":
                raise ValueError("independent-output arm is new")
            c.update(ATTN="te_nat", NX_D="i8", NX_D_ROWS="all", CPL_SEED=a.rounding_seed,
                     NX_I8_DEBUG=1, NX_I8_DEBUG_LAYERS="3,8,10")
        else:
            if a.arm not in ("pass", "sr", "rtn"):
                raise ValueError("vendor-fork arm: pass, sr, rtn")
            c.update(NX_PO=a.arm, PO_SEED=a.rounding_seed)
            for k in list(c):
                if k.startswith("NX_") and k != "NX_PO":
                    del c[k]
    elif a.recipe in ("store", "continuation"):
        c.update(FP8=0, FP8_DPA=0, MAX_ITERS=8000, WARMUP=2000, DECAY_ITERS=1600,
                 CKPT_KEEP_EVERY=2000)
        if a.arm not in POLICIES and a.arm not in ("bf16", "off"):
            raise ValueError("unknown store arm; see README policy table")
        if a.recipe == "store":
            allowed = {"bf16", "U/R", "U/U", "R/R", "R/N", "N/R", "N/N", "U/R+noise"} if a.bits == 6 else {"U/R", "U/U", "U/N", "R/R", "U/R+noise"}
            if a.arm not in allowed:
                raise ValueError("that arm/store width is not a reported experiment")
            base = 700000 if a.bits == 6 else 710000
        else:
            if a.bits != 6 or a.arm not in ("U/R", "U/U", "R/R", "off"):
                raise ValueError("continuation uses 6 bits with U/R, U/U, R/R, or off")
            base = 720000
            c.update(STOP_ITER=6749, CKPT_EVERY=250, CKPT_KEEP_EVERY=250)
        if a.arm != "bf16":
            c.update(NP_ON=1, NP_BITS=a.bits, NP_CONSUMED=0 if a.arm == "off" else 1,
                     NP_POLICY=POLICIES.get(a.arm, "REFERENCE"), NP_SEED=base + 1000 * a.seed,
                     NP_SEED_FRESH=base + 200001 + 1000 * a.seed)
    elif a.recipe == "te-fork":
        variant = "te_native_fork"
        arms = {"reuse": dict(ATTN="te_cnat", NX_PO="reuse"), "new": dict(ATTN="te_cnat", NX_PO="fresh"),
                "te-output": dict(ATTN="te_cnat", NX_PO="pass"), "native": dict(ATTN="te", NX_PO="pass")}
        if a.arm not in arms:
            raise ValueError("te-fork arm: reuse, new, te-output, native")
        c.update(MAX_ITERS=4000, CKPT_EVERY=1000, CKPT_KEEP_EVERY=1000, **arms[a.arm])
        if a.arm != "native":
            c.update(CPL_SEED=a.rounding_seed, CNAT_SHADOW_EVERY=50)
    elif a.recipe == "d-correction":
        variant = "d_correction"
        if a.arm not in ("correction", "zero"):
            raise ValueError("d-correction arm: correction or zero")
        c.update(ATTN="te_bridge", BR_FIX="dcons" if a.arm == "correction" else "dcons0",
                 MAX_ITERS=20000, DECAY_ITERS=4000, CKPT_KEEP_EVERY=2000)
    elif a.recipe == "keep-copy":
        variant = "keep_copy"
        if a.arm not in ("base", "keep"):
            raise ValueError("keep-copy arm: base or keep")
        c.update(MAX_ITERS=80, DECAY_ITERS=4000, EVAL_EVERY=100000, EVAL_SAMPLES=8, PROBE_EVERY=100000,
                 CKPT_EVERY=100000, CKPT_KEEP_EVERY=100000)
        if a.arm == "keep":
            c["NX_KEEP16"] = 1
    elif a.recipe == "large-newer":
        variant = "large_newer"
        if a.arm == "bf16":
            c.update(FP8=0, FP8_DPA=0)
        elif a.arm == "bf16-backward":
            c.update(ATTN="te_cons", CONS_OPERANDS="quant")
        elif a.arm != "fp8" or a.resume:
            raise ValueError("arm must be bf16, fp8, or bf16-backward; only bf16 and bf16-backward are continued")
        c.update(N_EMBD=2048, N_HEAD=16, N_KV_HEAD=8, FFN=8192, TIE=0, LR=2.5e-4, WARMUP=2500, GBS=256,
                 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", MAX_ITERS=10000 if a.resume else 5000)
    if a.resume:
        c["FULLSTATE_RESUME"] = str(Path(a.resume).resolve())
    requires_resume = a.recipe in {"large-resume", "coupling", "mirror", "row-repair", "independent-output", "vendor-fork", "high-reference", "continuation", "te-fork"}
    if a.recipe == "large-newer":
        requires_resume = a.seed == 0
        if a.seed not in (0, 1):
            raise ValueError("large-newer runs seed 1 from scratch or continues seed 0")
    if requires_resume != bool(a.resume):
        raise ValueError("this recipe requires --resume" if requires_resume else "this recipe starts from scratch")
    return variant, {k: str(v) for k, v in c.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", choices=["parent", "scratch", "saved-output", "large-parent", "large-resume",
                                     "coupling", "mirror", "row-repair", "independent-output", "vendor-fork", "high-reference", "store", "continuation",
                                     "te-fork", "d-correction", "keep-copy", "large-newer"])
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--rounding-seed", type=int, choices=[1, 2], default=1)
    p.add_argument("--bits", type=int, choices=[5, 6], default=6)
    p.add_argument("--data", default="data/fineweb_edu_10bt/nemo")
    p.add_argument("--out", required=True)
    p.add_argument("--resume")
    p.add_argument("--execute", action="store_true", help="launch the job (8 GPUs; te-fork uses 4); default only prints its configuration")
    a = p.parse_args()
    try:
        variant, cfg = configuration(a)
    except ValueError as e:
        p.error(str(e))
    trainer = Path(__file__).resolve().parent / "code" / variant / "train_fog.py"
    gpus = 4 if a.recipe == "te-fork" else 8
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc_per_node={gpus}", str(trainer)]
    print(json.dumps({"command": command, "environment": cfg}, indent=2), flush=True)
    if a.execute:
        if not Path(cfg["DATA_DIR"]).is_dir():
            p.error("data directory does not exist")
        if a.resume and not Path(a.resume).is_file():
            p.error("resume checkpoint does not exist")
        Path(cfg["OUT_DIR"]).mkdir(parents=True, exist_ok=False)
        prefixes = ("NX_", "CPL", "PO_", "CADJ_", "DX_", "FX_", "NP_", "CONS_", "BR_", "NVTE_", "FP8", "PROBE", "CNAT")
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
        inherited.update(cfg)
        with (Path(cfg["OUT_DIR"]) / "train.log").open("w") as log:
            subprocess.run(command, env=inherited, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
