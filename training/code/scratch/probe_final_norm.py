import json, os, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_fog as M
import train_fog as TF

STORE = "sr"
REC, MODE = {}, {"pass": "off", "only": None, "gen0": None, "gen1": None}
_E4M3 = None

def sr_bf16(a, gen):

    assert a.dtype == torch.float32, a.dtype
    assert bool(torch.isfinite(a).all()), "sr_bf16 needs finite input"
    neg = a < 0
    i = a.abs().contiguous().view(torch.int32)
    r = torch.randint(0, 1 << 16, a.shape, generator=gen, device=a.device, dtype=torch.int32)
    out = ((i + r) & -65536).view(torch.float32)
    return torch.where(neg, -out, out)

def e4m3_grid(device):

    global _E4M3
    if _E4M3 is None or _E4M3.device != device:
        vals = {0.0}
        for e in range(0, 16):
            for m in range(0, 8):
                v = (2.0 ** (e - 7)) * (1.0 + m / 8.0) if e > 0 else (2.0 ** -6) * (m / 8.0)
                if v <= 448.0:
                    vals.add(v)
        _E4M3 = torch.tensor(sorted(vals), device=device, dtype=torch.float32)
    return _E4M3

def sr_e4m3(a, gen):

    g = e4m3_grid(a.device)
    s = 448.0 / torch.clamp(a.abs().max(), min=1e-30)
    z = (a.abs() * s).clamp(max=448.0)
    j = torch.searchsorted(g, z.contiguous(), right=False).clamp(1, g.numel() - 1)
    lo, hi = g[j - 1], g[j]
    f = torch.where(hi > lo, (z - lo) / torch.clamp(hi - lo, min=1e-30), torch.zeros_like(z))
    u = torch.rand(z.shape, generator=gen, device=z.device, dtype=torch.float32)
    q = torch.where(u < f, hi, lo)
    return torch.where(a < 0, -q, q) / s

def stored(y, gen):

    if STORE == "rtn":
        return y.to(torch.bfloat16).float()
    if STORE == "sr":
        return sr_bf16(y, gen).to(torch.bfloat16).float()
    if STORE == "e4m3":
        return sr_e4m3(y, gen).to(torch.bfloat16).float()
    if STORE == "none":
        return y
    raise AssertionError(STORE)

def probe_forward(self, x):

    xf = x.float()
    xhat = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
    gam = self.weight.float()
    y = xhat * gam
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
    k, ph = self._pkey, MODE["pass"]
    if ph == "off" or (MODE["only"] is not None and k != MODE["only"]):
        return y.to(dt)
    r = REC.setdefault(k, {})
    with torch.no_grad():
        if ph in ("sh", "fsh"):
            r["delta_mul"] = (y.double() - xhat.double() * gam.double()).float()
        if ph in ("ind", "find"):
            e = stored(y, MODE["gen1"]) - y
            r["e_ind"] = e
        else:
            cons = stored(y, MODE["gen0"])
            if ph in ("sh", "fsh"):
                e = cons - y
                r["e"], r["gam"], r["xhat"] = e, gam.detach().clone(), xhat.detach()
                r["ep"] = stored(y, MODE["gen1"]) - y
            else:
                e = (y - (cons - y)).to(dt).float() - y
                r["e_mir"] = e
    out = (y + e).to(dt)
    r["q_" + ph] = out.detach().float()
    out.register_hook(lambda gr, _k=k, _p=ph: REC.setdefault(_k, {}).__setitem__("dy_" + _p, gr.detach().float()))
    return out

def dot(a, b):
    return float((a.double() * b.double()).sum())

def rms(a):
    return float(a.double().pow(2).mean().sqrt())

def axis_sum(t):

    return t.double().sum(dim=tuple(range(t.dim() - 1)))

def terms(dy, e, ep, gam, xhat, dymir, emir, dyind=None, eind=None):

    T_sh, T_ind, T_mir = dot(dy, e), dot(dy, ep), dot(dymir, emir)
    if dyind is None:
        T_sym, ind_resid = None, None
    else:
        de = e.double() - eind.double()
        T_sym = 0.5 * float((de * (dy.double() - dyind.double())).sum())
        ind_resid = float((eind.double() - ep.double()).abs().max())
    dg, dgerr = axis_sum(dy * xhat), axis_sum(dy * e) / gam.double()
    ed, epd = e.double(), ep.double()
    return {"T_sym": T_sym, "ind_resid": ind_resid,
            "T_delta": T_sh - T_ind,
            "T_sh": T_sh, "T_ind": T_ind, "T_mir": T_mir,
            "T_even": 0.5 * (T_sh + T_mir), "T_odd": 0.5 * (T_sh - T_mir),
            "gdg": float((gam.double() * dg).sum()),
            "rms_e": rms(e), "rms_ep": rms(ep), "rms_dy": rms(dy), "rms_xhat": rms(xhat),
            "corr_e_ep": float((ed * epd).mean() / (ed.std() * epd.std() + 1e-300)),
            "mean_e": float(ed.mean()), "mean_ep": float(epd.mean()), "n_e": int(e.numel()),
            "finite": bool(torch.isfinite(dy).all() and torch.isfinite(e).all() and torch.isfinite(ep).all()
                           and torch.isfinite(dymir).all() and torch.isfinite(emir).all()),
            "mirror_resid": float((emir.double() + ed).pow(2).mean().sqrt() / (ed.pow(2).mean().sqrt() + 1e-300)),
            "dg_l2": float(dg.pow(2).sum().sqrt()), "dgerr_l2": float(dgerr.pow(2).sum().sqrt())}, dg, dgerr

def main():
    global STORE
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    ckpt, outp = os.environ["CKPT"], os.environ["OUT"]
    nb, vbase, seed = int(os.environ.get("NB", "32")), int(os.environ.get("VAL_BASE", "0")), int(os.environ.get("SEED", "0"))
    STORE = os.environ.get("STORE", "sr")
    assert STORE in ("sr", "rtn", "e4m3"), STORE

    sd = torch.load(ckpt, map_location=dev, weights_only=False)
    c = sd["cfg"]
    assert not c["FP8"], "probe v1 expects a BF16 checkpoint (FP8 0): the normalization defect is measured without the FP8 attention one"
    assert TF.CFG["DATA"] == c["DATA"], (TF.CFG["DATA"], c["DATA"])
    meta = os.path.join(os.path.dirname(ckpt), "run_meta.json")
    want = json.load(open(meta))["shas"] if os.path.exists(meta) else None
    seen = {f: TF.sha(os.path.join(HERE, f)) for f in ("train_fog.py", "model_fog.py")}
    assert want is not None and all(want[f] == seen[f] for f in seen), \
        f"build mismatch: run_meta {want} vs imported {seen}; stage this probe next to the build that produced the checkpoint"

    _, val_files, dtype, vocab = TF.data_files()
    va = TF.Windows(val_files, dtype, c["SEQ"], 0, permute=False)
    cfg = M.FogConfig(vocab_size=c["VOCAB"] or vocab, n_layer=c["N_LAYER"], n_embd=c["N_EMBD"], n_head=c["N_HEAD"],
                      n_kv_head=c["N_KV_HEAD"], ffn_hidden=c["FFN"], block_size=c["SEQ"], tie_embeddings=bool(c["TIE"]),
                      attn=c["ATTN"])
    model = M.FogGPT(cfg).to(dev)
    model.load_state_dict(sd["model"], strict=True)
    model.train()
    norms = [n for n, m in model.named_modules() if isinstance(m, M.RMSNorm)]
    for n, m in model.named_modules():
        if isinstance(m, M.RMSNorm):
            m._pkey = n
    final = "norm_f"
    assert final in norms and len(norms) == 2 * cfg.n_layer + 1, (len(norms), norms[:3])
    M.RMSNorm.forward = probe_forward
    it = int(sd["iter"])
    del sd
    torch.cuda.empty_cache()
    print(f"CKPT {ckpt} iter {it}  STORE {STORE}  NB {nb}  SEED {seed}  build {seen}  norms {len(norms)}", flush=True)

    def run(idx, tgt, ph, only=None, s0=None, s1=None):
        REC.clear()
        MODE["pass"], MODE["only"] = ph, only
        MODE["gen0"] = None if s0 is None else torch.Generator(device=dev).manual_seed(s0)
        MODE["gen1"] = None if s1 is None else torch.Generator(device=dev).manual_seed(s1)
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(idx, tgt)
        if ph != "off":
            loss.backward()
        return float(loss.detach())

    W_head = (model.wte.weight if cfg.tie_embeddings else model.lm_head.weight).detach()

    def ref_grad(q, tgt, chunk=512):

        qf = q.detach().float().reshape(-1, q.shape[-1])
        tf = tgt.reshape(-1)
        Wf = W_head.float()
        n = qf.shape[0]
        g = torch.empty_like(qf)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            qq = qf[a:b].clone().requires_grad_(True)
            lg = torch.nn.functional.linear(qq, Wf)
            ls = torch.log_softmax(lg, dim=-1)
            loss = -(ls.gather(-1, tf[a:b].reshape(-1, 1)).double().sum()) / float(n)
            gg, = torch.autograd.grad(loss, qq)
            g[a:b] = gg.float()
        return g.reshape(q.shape)

    def tau_and_ref(qa, qb, ga, gb, tgt):

        d = (qa.double() - qb.double())
        ra, rb = ref_grad(qa, tgt).double(), ref_grad(qb, tgt).double()
        tau = 0.5 * float((d.abs() * ((ga.double() - ra).abs() + (gb.double() - rb).abs())).sum()) \
            + (2.0 ** -52) * float((d.abs() * (ga.double().abs() + gb.double().abs())).sum())
        return tau, 0.5 * float((d * (ra - rb)).sum())

    out = {"probe": "final_norm", "ckpt": ckpt, "iter": it, "store": STORE, "nb": nb, "seed": seed, "val_base": vbase,
           "norms": norms, "build": seen, "cfg": {k: c[k] for k in ("N_LAYER", "N_EMBD", "SEQ", "ATTN", "FP8", "DATA")},
           "windows": [], "selfcheck": {}}

    real, STORE_SAVE = STORE, STORE
    globals()["STORE"] = "none"
    i0, t0 = va.get([vbase])
    lz = run(i0.to(dev), t0.to(dev), "sh", None, 1, 2)
    out["selfcheck"]["zero_store"] = {"max_abs_T": max(max(abs(dot(REC[k]["dy_sh"], REC[k]["e"])),
                                                           abs(dot(REC[k]["dy_sh"], REC[k]["ep"]))) for k in norms), "loss": lz}
    globals()["STORE"] = STORE_SAVE
    assert STORE == real

    acc = {}
    for w in range(nb):
        wi = vbase + w
        idx, tgt = va.get([wi])
        idx, tgt = idx.to(dev), tgt.to(dev)
        s0, s1 = 10_000 + 7 * (seed * 100_003 + wi), 20_000 + 7 * (seed * 100_003 + wi)
        rec = {"window": wi, "loss_off": run(idx, tgt, "off")}
        rec["loss_sh"] = run(idx, tgt, "sh", None, s0, s1)
        sh = {k: dict(REC[k]) for k in norms}
        rec["loss_mir"] = run(idx, tgt, "mir", None, s0, s1)
        mir = {k: dict(REC[k]) for k in norms}
        rec["loss_ind"] = run(idx, tgt, "ind", None, s0, s1)
        ind = {k: dict(REC[k]) for k in norms}
        rec["loss_fsh"] = run(idx, tgt, "fsh", final, s0, s1)
        fsh = dict(REC[final])
        rec["loss_fmir"] = run(idx, tgt, "fmir", final, s0, s1)
        fmir = dict(REC[final])
        rec["loss_find"] = run(idx, tgt, "find", final, s0, s1)
        find = dict(REC[final])

        per = {}
        for k in norms:
            a, b, c = sh[k], mir[k], ind[k]
            per[k], dg, dgerr = terms(a["dy_sh"], a["e"], a["ep"], a["gam"], a["xhat"], b["dy_mir"], b["e_mir"],
                                      c["dy_ind"], c["e_ind"])
            if w == 0:
                out.setdefault("gamma", {})[k] = a["gam"].double().cpu().tolist()
            s = acc.setdefault(k, {"dg": None, "dgerr": None})
            s["dg"] = dg.cpu() if s["dg"] is None else s["dg"] + dg.cpu()
            s["dgerr"] = dgerr.cpu() if s["dgerr"] is None else s["dgerr"] + dgerr.cpu()
        per["__final_only__"], _, _ = terms(fsh["dy_fsh"], fsh["e"], fsh["ep"], fsh["gam"], fsh["xhat"],
                                            fmir["dy_fmir"], fmir["e_mir"], find["dy_find"], find["e_ind"])
        tau, tref = tau_and_ref(fsh["q_fsh"], find["q_find"], fsh["dy_fsh"], find["dy_find"], tgt)
        per["__final_only__"].update({
            "tau_w": tau, "T_sym_ref": tref,
            "d_l1": float((fsh["q_fsh"].double() - find["q_find"].double()).abs().sum()),
            "delta_mul_rms": rms(fsh["delta_mul"]),
            "resolved": ("positive" if per["__final_only__"]["T_sym"] > tau else
                         "negative" if per["__final_only__"]["T_sym"] < -tau else "unresolved")})
        rec["per_norm"] = per
        out["windows"].append(rec)
        fo = per["__final_only__"]
        print(f"[w{w:03d}] loss off {rec['loss_off']:.5f} sh {rec['loss_sh']:.5f} | final-only T_sym {fo['T_sym']:+.4e} "
              f"tau {fo['tau_w']:.3e} -> {fo['resolved']:11s} ref {fo['T_sym_ref']:+.4e} | all-norm T_sym "
              f"{per[final]['T_sym']:+.4e} dT {per[final]['T_delta']:+.4e}", flush=True)
        REC.clear()
        del sh, mir, ind, fsh, fmir, find
        torch.cuda.empty_cache()

    out["accum"] = {k: {"dg": v["dg"].tolist(), "dgerr": v["dgerr"].tolist()} for k, v in acc.items()}
    with open(outp, "w") as fh:
        json.dump(out, fh)
    print(f"wrote {outp}", flush=True)

if __name__ == "__main__":
    main()
