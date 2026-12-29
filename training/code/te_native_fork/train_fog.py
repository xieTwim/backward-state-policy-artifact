import hashlib, json, math, os, sys, time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.abspath(os.path.join(HERE, "..", "..", "common"))
sys.path.insert(0, COMMON)
sys.path.insert(0, HERE)
from model_fog import FogConfig, FogGPT
import model_fog as _MF

def env(k, d, t=str):
    v = os.environ.get(k)
    return t(v) if v not in (None, "") else d

CFG = dict(
    OUT_DIR=env("OUT_DIR", "runs/fog_debug"),
    DATA=env("DATA", "nemo"),
    DATA_DIR=env("DATA_DIR", "data/fineweb_edu_10bt/nemo"),
    N_LAYER=env("N_LAYER", 16, int), N_EMBD=env("N_EMBD", 1024, int), N_HEAD=env("N_HEAD", 8, int),
    N_KV_HEAD=env("N_KV_HEAD", 4, int), FFN=env("FFN", 4096, int), SEQ=env("SEQ", 4096, int),
    ATTN=env("ATTN", "te"), FP8=env("FP8", 1, int), FP8_DPA=env("FP8_DPA", 1, int),
    FP8_FORMAT=env("FP8_FORMAT", "HYBRID"), FP8_HIST=env("FP8_HIST", 1024, int), FP8_MARGIN=env("FP8_MARGIN", 0, int),
    GBS=env("GBS", 128, int), MBS=env("MBS", 4, int),
    LR=env("LR", 1e-3, float), MIN_LR=env("MIN_LR", 1e-8, float), WARMUP=env("WARMUP", 5000, int),
    MAX_ITERS=env("MAX_ITERS", 3000, int), DECAY_ITERS=env("DECAY_ITERS", 0, int),
    WD=env("WD", 0.1, float), BETA1=env("BETA1", 0.9, float), BETA2=env("BETA2", 0.95, float), EPS=env("ADAM_EPS", 1e-8, float),
    CLIP=env("CLIP", 1.0, float), SEED=env("SEED", 0, int), DATA_SEED=env("DATA_SEED", -1, int),
    EVAL_EVERY=env("EVAL_EVERY", 250, int), EVAL_SAMPLES=env("EVAL_SAMPLES", 128, int),
    PROBE_EVERY=env("PROBE_EVERY", 50, int), CKPT_EVERY=env("CKPT_EVERY", 500, int), CKPT_KEEP_EVERY=env("CKPT_KEEP_EVERY", 1000, int),
    NONFINITE_STOP=env("NONFINITE_STOP", 50, int), RESUME=env("FULLSTATE_RESUME", ""),
    VOCAB=env("VOCAB", 0, int), TIE=env("TIE", 1, int),
)
if CFG["DATA_SEED"] < 0:
    CFG["DATA_SEED"] = CFG["SEED"]

class Windows:

    def __init__(self, files, dtype, T, seed, permute=True):
        self.mm = [np.memmap(f, dtype=dtype, mode="r") for f in files]
        self.T = T
        sid, st = [], []
        for i, m in enumerate(self.mm):
            n = (len(m) - 1) // T
            sid.append(np.full(n, i, dtype=np.uint8)); st.append(np.arange(n, dtype=np.int64) * T)
        self.sid = np.concatenate(sid); self.st = np.concatenate(st)
        if permute:
            p = np.random.default_rng(seed).permutation(len(self.sid))
            self.sid, self.st = self.sid[p], self.st[p]

    def __len__(self):
        return len(self.sid)

    def get(self, idx):
        rows = [np.asarray(self.mm[self.sid[i]][self.st[i]: self.st[i] + self.T + 1], dtype=np.int64) for i in idx]
        x = torch.from_numpy(np.stack(rows))
        return x[:, :-1], x[:, 1:]

def data_files():
    d = CFG["DATA_DIR"]
    if CFG["DATA"] == "nemo":
        tr = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("train_") and f.endswith(".bin"))
        return tr, [os.path.join(d, "val.bin")], np.uint32, 131072
    tr = [os.path.join(d, "train.bin")]
    return tr, [os.path.join(d, "val.bin")], np.uint16, 50304

def lr_at(it):
    c = CFG
    if it < c["WARMUP"]:
        return c["LR"] * (it + 1) / c["WARMUP"]
    if c["DECAY_ITERS"] > 0:
        start = c["MAX_ITERS"] - c["DECAY_ITERS"]
        if it >= start:
            frac = (it - start) / c["DECAY_ITERS"]
            return c["MIN_LR"] + (c["LR"] - c["MIN_LR"]) * (1 - math.sqrt(frac))
    return c["LR"]

def sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        return None

def main():
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    master = rank == 0
    c = CFG
    os.makedirs(c["OUT_DIR"], exist_ok=True)
    assert c["GBS"] % (c["MBS"] * world) == 0, (c["GBS"], c["MBS"], world)
    gacc = c["GBS"] // (c["MBS"] * world)

    train_files, val_files, dtype, vocab = data_files()
    if c["VOCAB"]:
        vocab = c["VOCAB"]
    tr = Windows(train_files, dtype, c["SEQ"], c["DATA_SEED"])
    va = Windows(val_files, dtype, c["SEQ"], 0, permute=False)
    assert c["MAX_ITERS"] * c["GBS"] <= len(tr), f"not enough windows: {len(tr)} < {c['MAX_ITERS'] * c['GBS']}"

    torch.manual_seed(c["SEED"])
    cfg = FogConfig(vocab_size=vocab, n_layer=c["N_LAYER"], n_embd=c["N_EMBD"], n_head=c["N_HEAD"], n_kv_head=c["N_KV_HEAD"],
                    ffn_hidden=c["FFN"], block_size=c["SEQ"], tie_embeddings=bool(c["TIE"]), attn=c["ATTN"])
    model = FogGPT(cfg).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.param_groups(c["WD"]), lr=c["LR"], betas=(c["BETA1"], c["BETA2"]), eps=c["EPS"], fused=True)

    from transformer_engine.common import recipe as R
    import transformer_engine.pytorch as te
    fmt = {"HYBRID": R.Format.HYBRID, "E4M3": R.Format.E4M3}[c["FP8_FORMAT"]]
    rec = R.DelayedScaling(fp8_format=fmt, margin=c["FP8_MARGIN"], amax_history_len=c["FP8_HIST"], amax_compute_algo="max",
                           fp8_dpa=bool(c["FP8_DPA"]), fp8_mha=False)
    fp8_ctx = (lambda: te.fp8_autocast(enabled=True, fp8_recipe=rec)) if c["FP8"] else None
    if c["ATTN"] in ("te_cons", "te_dense", "te_densex", "te_fp8x", "te_nat", "te_cpl", "te_cnat"):
        assert c["FP8"] and c["FP8_DPA"], "te_cons / te_dense replace the backward of the FP8 attention forward: FP8=1 FP8_DPA=1 required"

    it0 = 0
    if c["RESUME"]:
        sd = torch.load(c["RESUME"], map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"], strict=True)
        opt.load_state_dict(sd["opt"])
        it0 = sd["iter"] + 1
        torch.set_rng_state(sd["rng_cpu"].cpu()); torch.cuda.set_rng_state(sd["rng_cuda"].cpu())
    dmodel = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local]) if ddp else model

    if master:
        meta = dict(cfg=c, model=cfg.__dict__, nparam=nparam, world=world, gacc=gacc, tokens_per_step=c["GBS"] * c["SEQ"],
                    n_train_windows=len(tr), n_val_windows=len(va),
                    shas={f: sha(os.path.join(COMMON if f.startswith("attention_") else HERE, f)) for f in ("train_fog.py", "model_fog.py", "attention_teconsistent.py", "attention_triton_fp8.py")},

                    env={k: v for k, v in os.environ.items() if k.startswith(("NVTE", "CONS_", "PROBE", "TORCH_", "NCCL", "DX_", "CADJ_", "FX_", "NX_", "CPL", "PO_", "CNAT"))},
                    torch=torch.__version__, te=__import__("transformer_engine").__version__, it0=it0,
                    time=time.strftime("%F %T"))
        json.dump(meta, open(os.path.join(c["OUT_DIR"], "run_meta.json" if it0 == 0 else f"run_meta_resume{it0}.json"), "w"), indent=1)
        print(json.dumps(meta), flush=True)
        fresh = lambda f: not os.path.exists(f) or os.path.getsize(f) == 0
        lp, vp = os.path.join(c["OUT_DIR"], "loss.csv"), os.path.join(c["OUT_DIR"], "val.csv")
        l_new, v_new = fresh(lp), fresh(vp)
        lossf = open(lp, "a")
        if l_new:
            lossf.write("step,train_loss,lr,grad_norm,tokens,dt_ms\n")
        valf = open(vp, "a")
        if v_new:
            valf.write("step,val_loss\n")
        probef = open(os.path.join(c["OUT_DIR"], "probe.jsonl"), "a")
        fp8f = open(os.path.join(c["OUT_DIR"], "fp8.jsonl"), "a")
        cnatf = open(os.path.join(c["OUT_DIR"], "cnat.jsonl"), "a")

    def evaluate():
        model.eval()
        n = c["EVAL_SAMPLES"] // world * world
        mine = list(range(n))[rank::world]
        tot = torch.zeros(2, device=dev, dtype=torch.float64)
        with torch.no_grad():
            for j in range(0, len(mine), c["MBS"]):
                x, y = va.get(mine[j:j + c["MBS"]])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x.to(dev), y.to(dev), fp8_ctx=fp8_ctx)
                tot += torch.tensor([float(loss) * x.shape[0], x.shape[0]], device=dev, dtype=torch.float64)
        if ddp:
            dist.all_reduce(tot)
        model.train()
        return float(tot[0] / tot[1])

    def fp8_snapshot():
        out = {}
        if not c["FP8"]:
            return out
        for li, b in enumerate(model.blocks):
            a = b.attn
            if hasattr(a, "dpa") and getattr(a.dpa, "quantizers", None):
                try:
                    from transformer_engine.pytorch.attention.dot_product_attention import utils as U
                    fw, bw = a.dpa.quantizers["scaling_fwd"], a.dpa.quantizers["scaling_bwd"]
                    out[li] = {"s_qkv": float(fw[U.META_QKV].scale), "s_o": float(fw[U.META_O].scale), "s_s": float(fw[U.META_S].scale),
                               "s_do": float(bw[U.META_DO].scale), "s_dqkv": float(bw[U.META_DQKV].scale), "s_dp": float(bw[U.META_DP].scale)}
                except Exception as e:
                    out[li] = {"err": repr(e)[:120]}
        return out

    nonfinite = 0
    t_last = time.time()
    model.train()
    for it in range(it0, c["MAX_ITERS"]):
        lr = lr_at(it)
        for g in opt.param_groups:
            g["lr"] = lr
        probe_now = master and c["PROBE_EVERY"] > 0 and it % c["PROBE_EVERY"] == 0
        loss_acc = torch.zeros((), device=dev)
        base = it * c["GBS"] + rank * c["MBS"] * gacc
        for m in range(gacc):
            _MF._CPL_POS[0], _MF._CPL_POS[1] = it, m
            idx = list(range(base + m * c["MBS"], base + (m + 1) * c["MBS"]))
            x, y = tr.get(idx)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            probe = {} if (probe_now and m == 0) else None
            for b in model.blocks:
                b.attn.probe = probe
            sync = (m == gacc - 1) or not ddp
            with (nullcontext() if sync else dmodel.no_sync()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = dmodel(x, y, fp8_ctx=fp8_ctx)
                (loss / gacc).backward()
            if c["ATTN"] == "te_cnat" and _MF._CNAT_LIFO:
                raise RuntimeError(f"CNAT: {len(_MF._CNAT_LIFO)} forward record(s) not consumed by the backward at iter {it} micro {m}")
            if master and _MF._CNAT_SHADOW:
                for r_ in _MF._CNAT_SHADOW:
                    cnatf.write(json.dumps(r_) + "\n")
                cnatf.flush(); _MF._CNAT_SHADOW.clear()
            loss_acc += loss.detach() / gacc
            if probe is not None:
                for b in model.blocks:
                    b.attn.probe = None
                probef.write(json.dumps({"step": it, "layers": probe}) + "\n"); probef.flush()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c["CLIP"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ddp:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
        lval = float(loss_acc)
        if not math.isfinite(lval) and nonfinite == 0 and master:
            print(f"NONFINITE_LOSS at iter {it}", flush=True)
        nonfinite = nonfinite + 1 if not math.isfinite(lval) else 0
        if master:
            torch.cuda.synchronize()
            dt = (time.time() - t_last) * 1000; t_last = time.time()
            lossf.write(f"{it},{lval:.6f},{lr:.6e},{float(gn):.6e},{(it + 1) * c['GBS'] * c['SEQ']},{dt:.0f}\n"); lossf.flush()
            if c["ATTN"] in ("te_nat", "te_cpl") and it in (it0, it0 + 1):
                h = {k[1]: (len(v), max(v)) for k, v in __import__("model_fog")._NAT_HIST.items() if k[0] == id(model.blocks[0].attn.dpa)}
                print(f"te_nat layer-0 histories at iter {it}: {h}", flush=True)
            if c["ATTN"] == "te_cpl" and _MF._CPL_DEBUG:
                print(_MF.cpl_debug_report(), flush=True)
            if it % 10 == 0:
                mem = torch.cuda.max_memory_allocated() / 2 ** 30
                print(f"iter {it}: loss {lval:.4f} lr {lr:.3e} gnorm {float(gn):.3e} dt {dt:.0f}ms mem {mem:.1f}G "
                      f"tok/s/gpu {c['GBS'] * c['SEQ'] / world / (dt / 1000):.0f}", flush=True)
            if probe_now:
                fp8f.write(json.dumps({"step": it, "dpa": fp8_snapshot()}) + "\n"); fp8f.flush()
        if c["ATTN"] == "te_cpl" and _MF._CPL_DEBUG and not master:
            _MF._CPL_DEBUG.clear()
        if c["EVAL_EVERY"] > 0 and (it % c["EVAL_EVERY"] == 0 or it == c["MAX_ITERS"] - 1):
            v = evaluate()
            if master:
                valf.write(f"{it},{v:.6f}\n"); valf.flush()
                print(f"eval {it}: val {v:.4f}", flush=True)
                if c["ATTN"] == "te_cpl":
                    print(f"cpl_counts {it} rank0 {json.dumps(_MF._CPL_TOTAL)}", flush=True)
                if c["ATTN"] == "te_cnat":
                    print(f"cnat_counts {it} rank0 {json.dumps(_MF._CNAT)} po {json.dumps({k: _MF._PO.get(k, 0) for k in ('calls', 'sub', 'skipped')})}", flush=True)
        if master and c["CKPT_EVERY"] > 0 and (it + 1) % c["CKPT_EVERY"] == 0:

            keep = (it + 1) % c["CKPT_KEEP_EVERY"] == 0
            path = os.path.join(c["OUT_DIR"], f"ckpt_{it}.pt" if keep else "ckpt_latest.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "cfg": c,
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, path + ".tmp")
            os.replace(path + ".tmp", path)
        if nonfinite >= c["NONFINITE_STOP"]:
            if master:
                print(f"NONFINITE_STOP at iter {it}: {nonfinite} consecutive non-finite losses", flush=True)
            break
    if master:
        print(f"DONE last_iter {it}", flush=True)
    if ddp:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
