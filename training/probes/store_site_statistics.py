import json
import os
import sys

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "norm"))
sys.path.insert(0, os.path.join(HERE, "..", "code", "store"))
# The algebra checks also run in an isolated interpreter without PyTorch.
if importlib.util.find_spec("torch") is not None:
    import torch
    import norm_policy as NP
elif "--selftest" not in sys.argv:
    raise ImportError("Install PyTorch to run the checkpoint probe")

ARMS = ("REPLAY", "REFERENCE", "ROLE", "SOURCE", "NOISE", "REFRESH", "REVERSED")
DEFECT_ARMS = tuple(a for a in ARMS if a != "REFERENCE")
W_EXACT_ZERO = ("REPLAY", "ROLE")
G_EXACT_ZERO = ("SOURCE", "NOISE")

class Moments:

    def __init__(self, shape, device=None):
        self.s = torch.zeros(shape, device=device, dtype=torch.float64)
        self.s2 = torch.zeros(shape, device=device, dtype=torch.float64)
        self.n = 0

    def add(self, v):
        v = v.double()
        self.s += v
        self.s2 += v * v
        self.n += 1

    def stats(self):
        m = self.s / self.n
        var = (self.s2 / self.n - m * m).clamp_min(0) * self.n / max(self.n - 1, 1)
        se = (var / self.n).sqrt()
        return m, se

def R_of(mom):

    m, se = mom.stats()
    return float(m.pow(2).sum() / se.pow(2).sum().clamp_min(1e-300))

def operands(C, policy, consumed):
    if policy == "REFERENCE":
        u_W, z_g = (C["uq"] if consumed else C["u"]), C["z"]
    elif policy == "SOURCE":
        u_W, z_g = C["u"], C["z"]
    elif policy == "NOISE":
        u_W, z_g = C["uq"] + (C["uf"] - C["u"]), C["z"]
    else:
        u_W = C["uq"] if policy in ("REPLAY", "ROLE") else C["uf"]
        z_g = (C["uq"] if policy in ("REPLAY", "REVERSED") else C["uf"]) / C["g"]
    return u_W, z_g


def check_algebra():
    # Exact scalar gain and weight derivatives for z=3, gain=2, W=5, dy=2.
    capture = dict(z=3, g=2, u=6, uq=8, uf=5)
    for consumed in (True, False):
        expected = {"REFERENCE": (30, 16 if consumed else 12), "SOURCE": (30, 12),
                    "NOISE": (30, 14), "REPLAY": (40, 16), "ROLE": (25, 16),
                    "REFRESH": (25, 10), "REVERSED": (40, 10)}
        for policy in ARMS:
            weight_input, gain_input = operands(capture, policy, consumed)
            if (gain_input * 10, weight_input * 2) != expected[policy]:
                raise ValueError(f"gradient mismatch for {policy}, consumed={consumed}")
    print("PASS 14 scalar gradient pairs")


def offline_sites_from(C, policy, consumed):
    D = C["z"].shape[-1]
    du = C["dy"] @ C["W"].t()
    u_W, z_g = operands(C, policy, consumed)
    dgamma = (z_g * du).reshape(-1, D).sum(0)
    dW = u_W.reshape(-1, D).t() @ C["dy"].reshape(-1, C["dy"].shape[-1])
    return dgamma, dW

def selftest():

    torch.manual_seed(0)
    N, D, C, bits, eps = 96, 24, 20, 6, 1e-6
    fails = []
    for consumed in (True, False):
        for p in ARMS:
            x = torch.randn(N, D, dtype=torch.float64)
            gamma = (1.0 + 0.3 * torch.randn(D, dtype=torch.float64)).requires_grad_(True)
            W = torch.randn(D, C, dtype=torch.float64).requires_grad_(True)
            dy = torch.randn(N, C, dtype=torch.float64)
            gs = torch.Generator().manual_seed(11); gf = torch.Generator().manual_seed(23)
            y = NP.NormLinearPolicy.apply(x, gamma, W, eps, bits, p, gs, gf, consumed, None, None)
            (y * dy).sum().backward()

            z, _ = NP._rmsnorm_fwd(x, eps)
            u = z * gamma.detach()
            gs2 = torch.Generator().manual_seed(11); gf2 = torch.Generator().manual_seed(23)
            uq, _ = NP.sr_uniform(u, bits, gs2)
            uf, _ = NP.sr_uniform(u, bits, gf2)
            cap = {"z": z, "u": u, "uq": uq, "uf": uf, "g": gamma.detach(), "W": W.detach(), "dy": dy}
            og, oW = offline_sites_from(cap, p, consumed)
            eg = float((og - gamma.grad).abs().max() / gamma.grad.abs().max())
            eW = float((oW - W.grad).abs().max() / W.grad.abs().max())
            ok = eg < 1e-12 and eW < 1e-12
            print(f"  {'PASS' if ok else 'FAIL'} consumed={consumed!s:5} {p:9} offline-vs-autograd  gamma {eg:.1e}  W {eW:.1e}")
            if not ok:
                fails.append(f"{p}/{consumed}")

        rg, rW = offline_sites_from(cap, "REFERENCE", consumed)
        for p in DEFECT_ARMS:
            pg, pW = offline_sites_from(cap, p, consumed)
            zW = float((pW - rW).abs().max()); zg = float((pg - rg).abs().max())
            wz = (zW == 0.0); gz = (zg == 0.0)

            want_wz = (p in W_EXACT_ZERO) if consumed else (p == "SOURCE")
            want_gz = p in G_EXACT_ZERO
            ok = (wz == want_wz) and (gz == want_gz)
            print(f"  {'PASS' if ok else 'FAIL'} consumed={consumed!s:5} {p:9} exact-zero table  W-zero={wz} (want {want_wz})  gamma-zero={gz} (want {want_gz})")
            if not ok:
                fails.append(f"zero-table {p}/{consumed}")
    print("CHECK", "PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1

def main():
    import torch.nn.functional as F
    import model_fog as M
    import train_fog as TF

    CKPT, OUT = os.environ["CKPT"], os.environ["OUT"]
    NB = int(os.environ.get("NB", "768"))
    MBS = int(os.environ.get("MBS", "1"))
    BITS = int(os.environ.get("BITS", "6"))
    SEED = int(os.environ.get("PSEED", "1234"))

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    sd = torch.load(CKPT, map_location=dev, weights_only=False)
    c = sd["cfg"]
    assert not c.get("FP8") and not c.get("FP8_DPA"), (c.get("FP8"), c.get("FP8_DPA"))

    meta_p = os.path.join(os.path.dirname(CKPT), "run_meta.json")
    env = json.load(open(meta_p)).get("env", {}) if os.path.exists(meta_p) else {}
    assert env.get("NP_ON") == "1" and env.get("NP_CONSUMED") == "1", ("not a consumed-store arm", meta_p, env)
    assert int(env.get("NP_BITS", -1)) == BITS, ("the state was trained at a different store width", env.get("NP_BITS"), BITS)
    assert TF.CFG["DATA"] == c["DATA"], (TF.CFG["DATA"], c["DATA"])
    _, val_files, dtype, vocab = TF.data_files()
    va = TF.Windows(val_files, dtype, c["SEQ"], 0, permute=False)
    cfg = M.FogConfig(vocab_size=c["VOCAB"] or vocab, n_layer=c["N_LAYER"], n_embd=c["N_EMBD"],
                      n_head=c["N_HEAD"], n_kv_head=c["N_KV_HEAD"], ffn_hidden=c["FFN"],
                      block_size=c["SEQ"], tie_embeddings=bool(c["TIE"]), attn=c["ATTN"])
    model = M.FogGPT(cfg).to(dev)
    model.load_state_dict(sd["model"], strict=True)
    model.train()
    NL, D = cfg.n_layer, cfg.n_embd
    own = env.get("NP_POLICY")
    print(f"loaded {CKPT} iter {sd['iter']} attn={c['ATTN']} layers={NL} d={D} own_policy={own} NP_BITS={env.get('NP_BITS')}", flush=True)

    STATE = {"bits": BITS, "consumed": True, "store_seed": 0, "fresh_seed": 0, "capture": False, "policy": "REFERENCE"}
    CAP = {}

    def policy_block_forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        i = self._pidx
        gs = torch.Generator(device=x.device); gs.manual_seed(STATE["store_seed"] + 104729 * i)
        gf = torch.Generator(device=x.device); gf.manual_seed(STATE["fresh_seed"] + 104729 * i)
        h = NP.NormLinearPolicy.apply(x, self.n2.weight, self.mlp.fc1.weight.t(), self.n2.eps,
                                      STATE["bits"], STATE["policy"], gs, gf, STATE["consumed"], None, torch.float32)
        if STATE["capture"]:
            xf = x.float()
            z, _ = NP._rmsnorm_fwd(xf, self.n2.eps)
            g = self.n2.weight.detach()
            u = z * g
            gs2 = torch.Generator(device=x.device); gs2.manual_seed(STATE["store_seed"] + 104729 * i)
            gf2 = torch.Generator(device=x.device); gf2.manual_seed(STATE["fresh_seed"] + 104729 * i)
            uq, s = NP.sr_uniform(u, STATE["bits"], gs2)
            uf, _ = NP.sr_uniform(u, STATE["bits"], gf2)
            sdv = torch.where(s > 0, s, torch.ones_like(s))
            fr = (u / sdv) - torch.floor(u / sdv)
            CAP[i] = {"z": z.detach(), "u": u.detach(), "uq": uq.detach(), "uf": uf.detach(), "g": g,
                      "W": self.mlp.fc1.weight.detach().t().float(),

                      "s2": (fr * (1 - fr) * sdv.pow(2)).reshape(-1, D).sum(0).detach(),
                      "u2": u.detach().reshape(-1, D).pow(2).sum(0)}
            h.register_hook(lambda gr, _i=i: CAP[_i].__setitem__("dy", gr.detach().float()))
        g_, u_ = h.chunk(2, dim=-1)
        return x + self.mlp.fc2(F.silu(g_) * u_)

    for i, blk in enumerate(model.blocks):
        blk._pidx = i
    M.Block.forward = policy_block_forward
    GAMMA = [f"blocks.{i}.n2.weight" for i in range(NL)]
    FC1 = [f"blocks.{i}.mlp.fc1.weight" for i in range(NL)]
    PARAM = dict(model.named_parameters())

    def get_batch(k):
        xb, yb = va.get([k * MBS + j for j in range(MBS)])
        return xb.to(dev), yb.to(dev)

    def fwd_bwd(consumed, batch, k, capture=False, policy="REFERENCE", backward=True):
        STATE.update(consumed=consumed, policy=policy, capture=capture,
                     store_seed=SEED + 7919 * k, fresh_seed=SEED + 7919 * k + 1)
        CAP.clear()
        model.zero_grad(set_to_none=True)
        xb, yb = batch
        ctx = torch.enable_grad() if backward else torch.no_grad()
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(xb, yb)
        if backward:
            loss.backward()
        return float(loss.detach())

    res = {"probe": "store_site_statistics", "derived_from": "probes/store_snapshot.py", "ckpt": CKPT,
           "iter": int(sd["iter"]), "own_policy": own, "nb": NB, "mbs": MBS, "bits": BITS, "layers": NL, "d": D,
           "seed": SEED, "arms": list(ARMS), "gates": {}}
    FAIL = []

    def gate(name, cond, detail):
        res["gates"][name] = {"pass": bool(cond), "detail": detail}
        print(("PASS " if cond else "FAIL ") + name + " " + detail, flush=True)
        if not cond:
            FAIL.append(name)

    b0 = get_batch(0)
    losses = {p: fwd_bwd(True, b0, 0, policy=p, backward=False) for p in ARMS}
    gate("V-FWD", len(set(losses.values())) == 1, f"SEVEN policies, one realised forward: losses {sorted(set(losses.values()))}")
    worst_by = {}
    for p in ARMS:
        fwd_bwd(True, b0, 0, capture=True, policy=p)
        w = 0.0
        for i in range(NL):
            og, oW = offline_sites_from(CAP[i], p, True)
            for off, auto in ((og, PARAM[GAMMA[i]].grad.float()), (oW, PARAM[FC1[i]].grad.float().t())):
                w = max(w, float((off - auto).abs().max() / auto.abs().max().clamp_min(1e-30)))
        worst_by[p] = w
    gate("V-CAPTURE-ALL", max(worst_by.values()) < 1e-4,
         f"every arm's OFFLINE site gradients equal autograd's own in all {NL} layers: " + " ".join(f"{p}={worst_by[p]:.1e}" for p in ARMS))
    fwd_bwd(True, b0, 0, capture=True, policy="REFERENCE")
    wz = {p: 0.0 for p in DEFECT_ARMS}; gz = {p: 0.0 for p in DEFECT_ARMS}
    for i in range(NL):
        rg, rW = offline_sites_from(CAP[i], "REFERENCE", True)
        for p in DEFECT_ARMS:
            pg, pW = offline_sites_from(CAP[i], p, True)
            wz[p] = max(wz[p], float((pW - rW).abs().max())); gz[p] = max(gz[p], float((pg - rg).abs().max()))
    gate("N6-WIRE-W-EXACT-ZERO", all(wz[p] == 0.0 for p in W_EXACT_ZERO) and all(wz[p] > 0.0 for p in DEFECT_ARMS if p not in W_EXACT_ZERO),
         "consumer-site defect EXACTLY 0 for " + ",".join(W_EXACT_ZERO) + " and nonzero for the rest: " + " ".join(f"{p}={wz[p]:.1e}" for p in DEFECT_ARMS))
    gate("N6-WIRE-GAMMA-EXACT-ZERO", all(gz[p] == 0.0 for p in G_EXACT_ZERO) and all(gz[p] > 0.0 for p in DEFECT_ARMS if p not in G_EXACT_ZERO),
         "producer-site defect EXACTLY 0 for " + ",".join(G_EXACT_ZERO) + " and nonzero for the rest: " + " ".join(f"{p}={gz[p]:.1e}" for p in DEFECT_ARMS))
    CAP.clear(); torch.cuda.empty_cache()

    def sweep(consumed, nb, tag):
        dg = {p: [Moments(D, dev) for _ in range(NL)] for p in DEFECT_ARMS}
        dWm = {p: [None] * NL for p in DEFECT_ARMS}
        s2 = [torch.zeros(D, device=dev, dtype=torch.float64) for _ in range(NL)]
        u2 = [torch.zeros(D, device=dev, dtype=torch.float64) for _ in range(NL)]
        for k in range(nb):
            fwd_bwd(consumed, get_batch(k), k, capture=True, policy="REFERENCE")
            for i in range(NL):
                s2[i] += CAP[i]["s2"].double(); u2[i] += CAP[i]["u2"].double()
                rg, rW = offline_sites_from(CAP[i], "REFERENCE", consumed)
                for p in DEFECT_ARMS:
                    pg, pW = offline_sites_from(CAP[i], p, consumed)
                    dg[p][i].add(pg - rg)
                    if dWm[p][i] is None:
                        dWm[p][i] = Moments(pW.shape, dev)
                    dWm[p][i].add(pW - rW)
            if (k + 1) % 64 == 0:
                print(f"  {tag} consumed={consumed} {k + 1}/{nb}", flush=True)
        return dg, dWm, s2, u2

    def cos_with_gamma(mom, i):

        m = mom.stats()[0]
        g = PARAM[GAMMA[i]].detach().double()
        return float((m * g).sum() / (m.norm() * g.norm()).clamp_min(1e-300))

    out = {}
    for consumed, tag in ((True, "consumed"), (False, "null")):
        print(f"===== bits={BITS}: {tag.upper()} fixture", flush=True)
        dg, dWm, s2, u2 = sweep(consumed, NB, tag)
        out[tag] = {
            "R_W": {p: [R_of(dWm[p][i]) for i in range(NL)] for p in DEFECT_ARMS},
            "R_gamma": {p: [R_of(dg[p][i]) for i in range(NL)] for p in DEFECT_ARMS},
            "se2_W": {p: [float(dWm[p][i].stats()[1].pow(2).sum()) for i in range(NL)] for p in DEFECT_ARMS},
            "se2_gamma": {p: [float(dg[p][i].stats()[1].pow(2).sum()) for i in range(NL)] for p in DEFECT_ARMS},
            "mean2_W": {p: [float(dWm[p][i].stats()[0].pow(2).sum()) for i in range(NL)] for p in DEFECT_ARMS},
            "mean2_gamma": {p: [float(dg[p][i].stats()[0].pow(2).sum()) for i in range(NL)] for p in DEFECT_ARMS},
            "cos_gamma_defect_vs_gamma": {p: [cos_with_gamma(dg[p][i], i) for i in range(NL)] for p in DEFECT_ARMS},

            "store_noise_rel": [float(s2[i].sum() / u2[i].sum().clamp_min(1e-300)) for i in range(NL)],
            "gamma_rms": [float(PARAM[GAMMA[i]].detach().float().pow(2).mean().sqrt()) for i in range(NL)],
        }
        del dg, dWm
        torch.cuda.empty_cache()
        for p in DEFECT_ARMS:
            print(f"  {tag:8} R_W     {p:9} " + " ".join(f"{v:6.3f}" for v in out[tag]["R_W"][p]), flush=True)
        for p in DEFECT_ARMS:
            print(f"  {tag:8} R_gamma {p:9} " + " ".join(f"{v:8.3f}" for v in out[tag]["R_gamma"][p]), flush=True)
    res["fixtures"] = out
    if own in DEFECT_ARMS:
        res["diagonal"] = {"policy": own, "R_W_consumed": out["consumed"]["R_W"][own], "R_gamma_consumed": out["consumed"]["R_gamma"][own],
                           "R_W_null": out["null"]["R_W"][own], "R_gamma_null": out["null"]["R_gamma"][own]}
    res["fail"] = FAIL
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nSTORE_SITE_STATISTICS {'PASS' if not FAIL else 'FAIL'} {len(res['gates']) - len(FAIL)}/{len(res['gates'])} gates -> {OUT}", flush=True)
    return 1 if FAIL else 0

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        check_algebra()
        if "torch" in globals():
            sys.exit(selftest())
        print("CHECK PASS (standard library)")
        sys.exit(0)
    sys.exit(main())
