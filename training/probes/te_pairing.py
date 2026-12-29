import argparse
import hashlib
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="the te_native_fork code directory")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--state", required=True, help="a label for this checkpoint, e.g. r0_999")
ap.add_argument("--layers", default="10")
ap.add_argument("--windows", type=int, default=8)
ap.add_argument("--draws", type=int, default=16)
ap.add_argument("--seed-base", type=int, default=7)
ap.add_argument("--out", required=True)
args = ap.parse_args()
assert args.draws % 2 == 0 and args.draws >= 4

os.environ.setdefault("NVTE_FP8_DPA_BWD", "1")
for k_ in ("NX_PO", "CPL", "CNAT_SHADOW_EVERY"):
    os.environ.pop(k_, None)
os.environ.setdefault("DATA", "nemo")
os.environ.setdefault("DATA_DIR", "data/fineweb_edu_10bt/nemo")

import numpy as np
import torch

sys.path.insert(0, args.code)
import model_fog as MF
import train_fog as TF
import transformer_engine.pytorch as te
import transformer_engine.pytorch.attention.dot_product_attention.backends as B_
from transformer_engine.common import recipe as R
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.attention.dot_product_attention import utils as U

dev = torch.device("cuda", 0)
MBS, GACC = 4, 4
torch.cuda.set_device(0)
NL = 16
train_files, val_files, dtype_, vocab = TF.data_files()
va = TF.Windows(val_files, dtype_, 4096, 0, permute=False)
cfg = MF.FogConfig(vocab_size=vocab, n_layer=NL, n_embd=1024, n_head=8, n_kv_head=4, ffn_hidden=4096, block_size=4096,
                   tie_embeddings=True, attn="te")
torch.manual_seed(0)
model = MF.FogGPT(cfg).to(dev)
sd = torch.load(args.ckpt, map_location=dev, weights_only=False)
model.load_state_dict(sd["model"], strict=True)
ck_iter = int(sd["iter"])
del sd
torch.cuda.empty_cache()
model.train()
for p_ in model.parameters():
    p_.requires_grad_(True)
rec_ = R.DelayedScaling(fp8_format=R.Format.HYBRID, margin=0, amax_history_len=1024, amax_compute_algo="max", fp8_dpa=True, fp8_mha=False)
fp8_ctx = lambda: te.fp8_autocast(enabled=True, fp8_recipe=rec_)

def fp8_tensors():
    out = []
    for mn, m in model.named_modules():
        meta = getattr(m, "fp8_meta", None)
        if not isinstance(meta, dict):
            continue
        for key in ("scaling_fwd", "scaling_bwd"):
            st = meta.get(key)
            if st is None:
                continue
            for attr in ("scale", "amax_history", "scale_inv"):
                t = getattr(st, attr, None)
                if isinstance(t, torch.Tensor):
                    out.append((f"{mn}.{key}.{attr}", t))
    return out

def snapshot():
    return [(n, t.detach().clone()) for n, t in fp8_tensors()]

def restore(snap):
    cur = dict(fp8_tensors())
    for n, t in snap:
        cur[n].copy_(t)

def h12(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]

CTX = {"L": None, "mode": None, "gen_seed": None, "rec": None, "h": None, "bwd_args": None, "calls": 0}
REAL_BWD = B_.fused_attn_bwd

def recorder(*a, **kw):
    import inspect
    k = CTX["calls"]; CTX["calls"] += 1
    if k == NL - 1 - CTX["L"]:
        b = inspect.signature(REAL_BWD).bind(*a, **kw); b.apply_defaults()
        CTX["bwd_args"] = dict(b.arguments)
    return REAL_BWD(*a, **kw)

B_.fused_attn_bwd = recorder

def make_target_forward(attn):
    def fwd(x, cos, sin):
        Bn, T, C = x.shape
        qkv = attn.qkv(x)
        q, k, v = qkv.split([attn.H * attn.hd, attn.Hkv * attn.hd, attn.Hkv * attn.hd], dim=-1)
        q = q.view(Bn, T, attn.H, attn.hd); k = k.view(Bn, T, attn.Hkv, attn.hd); v = v.view(Bn, T, attn.Hkv, attn.hd)
        q, k = MF.apply_rope(q, cos, sin), MF.apply_rope(k, cos, sin)
        q, k, v = q.to(torch.bfloat16).contiguous(), k.to(torch.bfloat16).contiguous(), v.to(torch.bfloat16).contiguous()
        y = attn.dpa(q, k, v)
        with torch.no_grad():
            yv = y.detach().reshape(Bn, T, attn.H, attn.hd)
            fw = attn.dpa.quantizers["scaling_fwd"]
            sq, dq_ = fw[U.META_QKV].scale.detach().clone(), fw[U.META_QKV].dtype
            so, do_ = fw[U.META_O].scale.detach().clone(), fw[U.META_O].dtype
            qs, ks, vs = (MF._deq_with_scale(t, sq, dq_).float() for t in (q, k, v))
            O = MF._dense_O(qs, ks, vs, attn.scale)
            rec = {"O": O, "qs": qs, "ks": ks, "vs": vs, "o8": MF._q8_with_scale(yv, so, do_), "so": so, "do_": do_,
                   "rtn": MF._q8_with_scale(O, so, do_)}
            mode = CTX["mode"]
            if mode == "sr":
                g = torch.Generator(device=dev).manual_seed(CTX["gen_seed"])
                yd, nub, ncl, nint, nnf = MF._sr_consumed(O, float(so.reshape(-1)[0]), yv.dtype, g)
                assert nint == 0, f"SR construction failure ({nint} interior unbracketed)"
                rec["S"] = MF._q8_with_scale(yd, so, do_)
                consumed = yd.reshape(y.shape)
            elif mode == "o8":
                rec["S"] = rec["o8"]; consumed = None
            elif mode == "bf16O":
                rec["S"] = None; consumed = O.to(yv.dtype).reshape(y.shape)
            else:
                raise ValueError(mode)
        out = y if consumed is None else MF._Consume.apply(y, consumed)
        out.register_hook(lambda g_: CTX.__setitem__("h", g_.detach().clone()))
        CTX["rec"] = rec
        return attn.proj(out.reshape(Bn, T, C))
    return fwd

def replay(x, y, snap, mode, gen_seed=None):
    restore(snap)
    CTX.update(mode=mode, gen_seed=gen_seed, rec=None, h=None, bwd_args=None, calls=0)
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, y, fp8_ctx=fp8_ctx)
    (loss / GACC).backward()
    assert CTX["bwd_args"] is not None and CTX["h"] is not None
    return {"rec": CTX["rec"], "args": CTX["bwd_args"], "loss": float(loss)}

def deq(t):

    return t.dequantize(dtype=torch.float32) if hasattr(t, "dequantize") else t.float()

def K(args_h, S):
    a = dict(args_h)
    tmpl = args_h["o"]
    if not torch.equal(S._scale_inv.reshape(-1).float(), tmpl._scale_inv.reshape(-1).float()):
        raise RuntimeError(f"probe: candidate scale_inv {float(S._scale_inv.reshape(-1)[0])} != template {float(tmpl._scale_inv.reshape(-1)[0])}")
    a["o"] = Float8Tensor.make_like(tmpl, data=S._data.clone())
    outs = REAL_BWD(**a)
    return deq(outs[0]), deq(outs[1]), deq(outs[2])

def dD(args_h, S, O):
    dO = deq(args_h["d_o"]).reshape(O.shape)
    return (dO * (deq(S).reshape(O.shape) - O)).sum(-1).double()

def pmax_rows(qs, ks, s):
    Bn, T, H, hd = qs.shape
    g = H // ks.shape[2]
    out = torch.empty(Bn, T, H, device=qs.device)
    mask = torch.triu(torch.ones(T, T, device=qs.device, dtype=torch.bool), 1)
    for b in range(Bn):
        for h in range(H):
            sc = (qs[b, :, h] @ ks[b, :, h // g].T) * s
            out[b, :, h] = torch.softmax(sc.masked_fill(mask, float("-inf")), -1).max(-1).values
    return out

A3 = {}

def contractions(dq, dk, dv, qs, ks, D):
    a1 = -float(((dq * qs).sum(-1) * D).sum())
    a1all = -float((dq * qs).sum())
    a1k = -float((dk * ks).sum())
    keyn = (tuple(dq.shape), tuple(dk.shape), tuple(dv.shape))
    if keyn not in A3:
        r = np.random.default_rng(8712)
        A3[keyn] = tuple(torch.from_numpy(r.standard_normal(s_).astype(np.float32)).to(dev) for s_ in keyn)
    w1, w2, w3 = A3[keyn]
    a3 = float((dq * w1).sum() + (dk * w2).sum() + (dv * w3).sum())
    return {"a1": a1, "a1all": a1all, "a1k": a1k, "a3": a3}

def stats(t, Dm):
    t = t.double()
    return {"mean": float(t.mean()), "meanD": float(t[Dm].mean()) if bool(Dm.any()) else None, "nD": int(Dm.sum())}

fout = open(args.out, "a")
t0 = time.time()
for L in [int(s_) for s_ in args.layers.split(",")]:
    attn = model.blocks[L].attn
    orig_fwd = attn.forward
    attn.forward = make_target_forward(attn)
    CTX["L"] = L
    win_rows = []
    for w in range(args.windows):
        x, yt = va.get(list(range(MBS * w, MBS * (w + 1))))
        x, yt = x.to(dev), yt.to(dev)

        snap = snapshot()
        reps = []
        for i in range(args.draws):
            reps.append(replay(x, yt, snap, "sr", gen_seed=(args.seed_base * 1_000_003 + L * 10_007 + w * 101 + i)))
        ro8 = replay(x, yt, snap, "o8")
        r0 = replay(x, yt, snap, "bf16O")
        restore(snap)

        p1 = {k_: len({h12(r["rec"][k_]) for r in reps + [ro8, r0]}) == 1 for k_ in ("qs", "ks", "vs", "O")}
        if not all(p1.values()):
            raise RuntimeError(f"probe: P1 failed at {args.state} L{L} w{w}: {p1} (upstream of the target layer is not deterministic)")
        rec0 = reps[0]["rec"]
        O = rec0["O"]
        Dm = pmax_rows(rec0["qs"], rec0["ks"], attn.scale) >= 0.9
        pairs = []
        for pi in range(args.draws // 2):
            i, j = 2 * pi, 2 * pi + 1
            Si, Sj = reps[i]["rec"]["S"], reps[j]["rec"]["S"]
            ai, aj = reps[i]["args"], reps[j]["args"]
            dii, djj, dij, dji = dD(ai, Si, O), dD(aj, Sj, O), dD(aj, Si, O), dD(ai, Sj, O)
            A = 0.5 * (dii + djj); Bx = 0.5 * (dij + dji); T_ = A - Bx
            Kii, Kjj, Kij, Kji = K(ai, Si), K(aj, Sj), K(aj, Si), K(ai, Sj)
            cii = contractions(*Kii, rec0["qs"], rec0["ks"], Dm); cjj = contractions(*Kjj, rec0["qs"], rec0["ks"], Dm)
            cij = contractions(*Kij, rec0["qs"], rec0["ks"], Dm); cji = contractions(*Kji, rec0["qs"], rec0["ks"], Dm)
            TK = {k_: 0.5 * (cii[k_] + cjj[k_] - cij[k_] - cji[k_]) for k_ in cii}
            fin = (bool(all(torch.isfinite(t).all() for kk in (Kii, Kjj, Kij, Kji) for t in kk)) and bool(torch.isfinite(T_).all())
                   and all(np.isfinite(v_) for v_ in TK.values()))
            if not fin:
                raise RuntimeError(f"probe: non-finite kernel output or contrast at {args.state} L{L} w{w} pair {i + 1},{j + 1}")
            pairs.append({"pair": [i + 1, j + 1], "A": stats(A, Dm), "B": stats(Bx, Dm), "T": stats(T_, Dm), "TK": TK, "finite": fin})

        o8, rtn = ro8["rec"]["o8"], ro8["rec"]["rtn"]
        dT, d0 = dD(ro8["args"], o8, O), dD(r0["args"], o8, O)
        dSR = torch.stack([dD(r["args"], o8, O) for r in reps]).mean(0)
        rtnd = {"native_o8_hT": stats(dT, Dm), "o8_h0": stats(d0, Dm), "response": stats(dT - d0, Dm),
                "o8_hSR": stats(dSR, Dm), "rtnO_hT": stats(dD(ro8["args"], rtn, O), Dm), "rtnO_h0": stats(dD(r0["args"], rtn, O), Dm),
                "o8_eq_rtnO_frac": float((o8._data == rtn._data).double().mean())}
        bad = [k_ for k_, v_ in rtnd.items() if isinstance(v_, dict) and not np.isfinite(v_["mean"])]
        if bad:
            raise RuntimeError(f"probe: non-finite round-to-nearest decomposition term(s) {bad} at {args.state} L{L} w{w}")
        row = {"state": args.state, "ck_iter": ck_iter, "layer": L, "window": w, "P1": p1, "rows": int(O.numel() // O.shape[-1]),
               "nD": int(Dm.sum()), "loss_sr_mean": float(np.mean([r["loss"] for r in reps])), "loss_o8": ro8["loss"],
               "loss_bf16O": r0["loss"], "pairs": pairs, "rtn": rtnd, "elapsed_s": round(time.time() - t0, 1)}
        fout.write(json.dumps(row) + "\n"); fout.flush()
        win_rows.append(row)
        print(f"[{args.state} L{L} w{w}] P1={p1} T.mean={np.mean([p['T']['mean'] for p in pairs]):.3e} "
              f"T.meanD={np.mean([p['T']['meanD'] for p in pairs if p['T']['meanD'] is not None] or [float('nan')]):.3e} "
              f"TK.a1={np.mean([p['TK']['a1'] for p in pairs]):.3e} resp={rtnd['response']['mean']:.3e} "
              f"align={rtnd['o8_h0']['mean']:.3e} ({time.time() - t0:.0f}s)", flush=True)
        del reps, ro8, r0
        torch.cuda.empty_cache()
    wm = lambda f: [float(np.mean([f(p) for p in r["pairs"]])) for r in win_rows]
    summ = {"summary": True, "state": args.state, "layer": L, "windows": len(win_rows),
            "T_mean_by_window": wm(lambda p: p["T"]["mean"]),
            "T_meanD_by_window": wm(lambda p: p["T"]["meanD"] if p["T"]["meanD"] is not None else float("nan")),
            "A_mean_by_window": wm(lambda p: p["A"]["mean"]), "B_mean_by_window": wm(lambda p: p["B"]["mean"]),
            "TK_a1_by_window": wm(lambda p: p["TK"]["a1"]), "TK_a3_by_window": wm(lambda p: p["TK"]["a3"]),
            "rtn_native_by_window": [r["rtn"]["native_o8_hT"]["mean"] for r in win_rows],
            "rtn_align_by_window": [r["rtn"]["o8_h0"]["mean"] for r in win_rows],
            "rtn_response_by_window": [r["rtn"]["response"]["mean"] for r in win_rows],
            "P1_all": all(all(r["P1"].values()) for r in win_rows)}
    fout.write(json.dumps(summ) + "\n"); fout.flush()
    print("SUMMARY " + json.dumps(summ), flush=True)
    attn.forward = orig_fwd
print(f"DONE te_pairing {args.state} ({time.time() - t0:.0f}s)", flush=True)
