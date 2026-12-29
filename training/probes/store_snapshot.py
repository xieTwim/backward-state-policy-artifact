import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "norm"))
sys.path.insert(0, os.path.join(HERE, "..", "code", "saved_output"))
import norm_policy as NP
import model_fog as M
import train_fog as TF
import torch.nn.functional as F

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

def p5_predict(s2_j, W_row):

    return -(s2_j.unsqueeze(1) * W_row)

def p5_scores(meas, pred, pred_bad=None):

    nm, np_ = float(meas.norm()), float(pred.norm())
    out = {"ratio": np_ / max(nm, 1e-300),
           "cos": float((meas * pred).sum() / max(nm * np_, 1e-300)),
           "sign_frac": float((torch.sign(meas) == torch.sign(pred)).double().mean()),
           "beta": float((meas * pred).sum() / max(np_ * np_, 1e-300)),
           "meas_norm": nm, "pred_norm": np_, "cos_bad": None, "sigma2_cv": None}
    if pred_bad is not None:
        out["cos_bad"] = float((meas * pred_bad).sum()
                               / max(nm * float(pred_bad.norm()), 1e-300))
    return out

def frozen_counts(R_src_W, R_diff, R_null_replay_W, R_null_diff, se2_src, se2_ref):

    bar3, bar4 = max(R_null_replay_W), max(R_null_diff)
    return {"bar_P3": bar3, "bar_P4a": bar4,
            "P3": sum(1 for v in R_src_W if v > bar3),
            "P4a": sum(1 for v in R_diff if v <= bar4),
            "P4b": sum(1 for a, b in zip(se2_src, se2_ref) if a < b),
            "layers": len(R_src_W)}

def main():
    CKPT, OUT = os.environ["CKPT"], os.environ["OUT"]
    NB = int(os.environ.get("NB", "256"))
    MBS = int(os.environ.get("MBS", "1"))
    BITS = [int(b) for b in os.environ.get("BITS", "6,8").split(",")]
    SEED = int(os.environ.get("PSEED", "1234"))

    G_ARMS = ("REPLAY", "REFRESH", "ROLE", "REVERSED", "SOURCE")
    W_ARMS = ("REPLAY", "REFRESH", "SOURCE")
    FWD_ARMS = ("REPLAY", "REFRESH", "ROLE", "REVERSED", "REFERENCE", "SOURCE")

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)

    sd = torch.load(CKPT, map_location=dev, weights_only=False)
    c = sd["cfg"]
    assert not c.get("FP8") and not c.get("FP8_DPA"), (
        f"CHECK wants a pure BF16 state, got FP8={c.get('FP8')} FP8_DPA={c.get('FP8_DPA')}")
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
    print(f"loaded {CKPT} iter {sd['iter']} attn={c['ATTN']} layers={NL} d={D}", flush=True)

    STATE = {"bits": 8, "consumed": True, "store_seed": 0, "fresh_seed": 0, "capture": False,
             "policy": "REFERENCE"}
    CAP = {}

    def policy_block_forward(self, x, cos, sin):

        x = x + self.attn(self.n1(x), cos, sin)
        i = self._pidx
        gs = torch.Generator(device=x.device); gs.manual_seed(STATE["store_seed"] + 104729 * i)
        gf = torch.Generator(device=x.device); gf.manual_seed(STATE["fresh_seed"] + 104729 * i)
        h = NP.NormLinearPolicy.apply(x, self.n2.weight, self.mlp.fc1.weight.t(), self.n2.eps,
                                      STATE["bits"], STATE["policy"], gs, gf, STATE["consumed"], None,
                                      torch.float32)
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
            CAP[i] = {"z": z.detach(), "u": u.detach(), "uq": uq.detach(), "uf": uf.detach(),
                      "g": g, "W": self.mlp.fc1.weight.detach().t().float(),
                      "s2": (fr * (1 - fr) * sdv.pow(2)).reshape(-1, D).sum(0).detach()}
            h.register_hook(lambda gr, _i=i: CAP[_i].__setitem__("dy", gr.detach().float()))
        g_, u_ = h.chunk(2, dim=-1)
        return x + self.mlp.fc2(F.silu(g_) * u_)

    for i, blk in enumerate(model.blocks):
        blk._pidx = i
    M.Block.forward = policy_block_forward
    GAMMA = [f"blocks.{i}.n2.weight" for i in range(NL)]
    FC1 = [f"blocks.{i}.mlp.fc1.weight" for i in range(NL)]
    PARAM = dict(model.named_parameters())
    for n in GAMMA + FC1:
        assert n in PARAM, n

    def get_batch(k):
        xb, yb = va.get([k * MBS + j for j in range(MBS)])
        return xb.to(dev), yb.to(dev)

    def fwd_bwd(bits, consumed, batch, k, capture=False, policy="REFERENCE", backward=True):
        STATE.update(bits=bits, consumed=consumed, policy=policy, capture=capture,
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

    def offline_sites(i, policy):

        C = CAP[i]
        du = C["dy"] @ C["W"].t()
        if policy == "REFERENCE":
            u_W, z_g = (C["uq"] if STATE["consumed"] else C["u"]), C["z"]
        elif policy == "SOURCE":
            u_W, z_g = C["u"], C["z"]
        else:
            u_W = C["uq"] if policy in ("REPLAY", "ROLE") else C["uf"]
            z_g = (C["uq"] if policy in ("REPLAY", "REVERSED") else C["uf"]) / C["g"]
        dgamma = (z_g * du).reshape(-1, D).sum(0)
        dW = u_W.reshape(-1, D).t() @ C["dy"].reshape(-1, C["dy"].shape[-1])
        return dgamma, dW

    res = {"probe": "store_snapshot", "ckpt": CKPT, "iter": int(sd["iter"]), "nb": NB, "mbs": MBS,
           "bits": BITS, "layers": NL, "d": D, "seed": SEED, "gates": {}, "pred": {}, "per_bits": {}}
    FAIL = []

    def gate(name, cond, detail):
        res["gates"][name] = {"pass": bool(cond), "detail": detail}
        print(("PASS " if cond else "FAIL ") + name + " " + detail, flush=True)
        if not cond:
            FAIL.append(name)

    b0 = get_batch(0)
    losses = {p: fwd_bwd(BITS[0], True, b0, 0, policy=p, backward=False) for p in FWD_ARMS}
    gate("V-FWD", len(set(losses.values())) == 1,
         f"SIX policies, one realised forward: losses {sorted(set(losses.values()))}")

    worst_by = {}
    for p in FWD_ARMS:
        fwd_bwd(BITS[0], True, b0, 0, capture=True, policy=p)
        w = 0.0
        for i in range(NL):
            og, oW = offline_sites(i, p)
            for off, auto in ((og, PARAM[GAMMA[i]].grad.float()),
                              (oW, PARAM[FC1[i]].grad.float().t())):
                w = max(w, float((off - auto).abs().max() / auto.abs().max().clamp_min(1e-30)))
        worst_by[p] = w
    gate("V-CAPTURE-ALL", max(worst_by.values()) < 1e-4,
         "every arm's OFFLINE site gradients equal autograd's own in all "
         f"{NL} layers: " + " ".join(f"{p}={worst_by[p]:.1e}" for p in FWD_ARMS))

    fwd_bwd(BITS[0], True, b0, 0, capture=True, policy="REFERENCE")

    p1_worst = p2_worst = 0.0
    for i in range(NL):
        rg, rW = offline_sites(i, "REFERENCE")
        sg, _ = offline_sites(i, "SOURCE")
        _, pW = offline_sites(i, "REPLAY")
        p1_worst = max(p1_worst, float((sg - rg).abs().max()))
        p2_worst = max(p2_worst, float((pW - rW).abs().max()))
    gate("P1-SOURCE-GAMMA-EXACT", p1_worst == 0.0,
         f"SOURCE's affine-site defect is EXACTLY 0 in all {NL} layers (worst {p1_worst:.1e})")
    gate("P2-REPLAY-W-EXACT", p2_worst == 0.0,
         f"REPLAY's weight-site defect is EXACTLY 0 in all {NL} layers (worst {p2_worst:.1e})")

    p6_64, p6_32 = 0.0, 0.0
    for i in range(NL):
        C = CAP[i]
        dy64 = C["dy"].reshape(-1, C["dy"].shape[-1]).double()
        uq64, u64 = C["uq"].reshape(-1, D).double(), C["u"].reshape(-1, D).double()
        lhs64 = (0.5 * (uq64 + u64)).t() @ dy64
        rhs64 = 0.5 * ((uq64.t() @ dy64) + (u64.t() @ dy64))
        p6_64 = max(p6_64, float((lhs64 - rhs64).abs().max() / rhs64.abs().max().clamp_min(1e-300)))
        dy32 = C["dy"].reshape(-1, C["dy"].shape[-1])
        mix = 0.5 * (C["uq"] + C["u"])
        lhs = mix.reshape(-1, D).t() @ dy32
        rhs = 0.5 * ((C["uq"].reshape(-1, D).t() @ dy32) + (C["u"].reshape(-1, D).t() @ dy32))
        p6_32 = max(p6_32, float((lhs - rhs).abs().max() / rhs.abs().max().clamp_min(1e-30)))
    gate("P6-AFFINE", p6_64 < 1e-12,
         f"dW is affine in the reconstruction PATHWISE: lambda=1/2 equals the midpoint of the two "
         f"endpoints to relative {p6_64:.2e} in float64 (bar 1e-12) — the interior is "
         f"interpolation, not a measurement.  REPORT, never a gate: the same identity in the "
         f"realised float32 arithmetic closes to {p6_32:.2e}")
    CAP.clear()
    torch.cuda.empty_cache()

    def sweep(bits, consumed, nb, tag):

        dg = {p: [Moments(D, dev) for _ in range(NL)] for p in G_ARMS}
        dWm = {p: [None] * NL for p in W_ARMS}
        diff = [None] * NL
        s2 = [torch.zeros(D, device=dev, dtype=torch.float64) for _ in range(NL)]
        for k in range(nb):
            fwd_bwd(bits, consumed, get_batch(k), k, capture=True, policy="REFERENCE")
            for i in range(NL):
                s2[i] += CAP[i]["s2"].double()
                rg, rW = offline_sites(i, "REFERENCE")
                site = {}
                for p in G_ARMS:
                    pg, pW = offline_sites(i, p)
                    dg[p][i].add(pg - rg)
                    if p in W_ARMS:
                        site[p] = pW - rW
                        if dWm[p][i] is None:
                            dWm[p][i] = Moments(pW.shape, dev)
                        dWm[p][i].add(site[p])
                d_ = site["SOURCE"] - site["REFRESH"]
                if diff[i] is None:
                    diff[i] = Moments(d_.shape, dev)
                diff[i].add(d_)
            if (k + 1) % 32 == 0:
                print(f"  {tag} bits={bits} consumed={consumed} {k + 1}/{nb}", flush=True)
        return dg, dWm, diff, [v / nb for v in s2]

    WROW = [PARAM[FC1[i]].detach().t().float().double() for i in range(NL)]

    for bits in BITS:
        print(f"===== bits={bits}: CONSUMED fixture", flush=True)
        dgC, dWC, diffC, s2C = sweep(bits, True, NB, "cons")
        RC = {"W": {p: [R_of(dWC[p][i]) for i in range(NL)] for p in W_ARMS},
              "gamma": {p: [R_of(dgC[p][i]) for i in range(NL)] for p in G_ARMS},
              "diff": [R_of(diffC[i]) for i in range(NL)]}

        seW = {p: [float(dWC[p][i].stats()[1].pow(2).sum()) for i in range(NL)] for p in W_ARMS}
        p5 = []
        for i in range(NL):
            meas = dWC["SOURCE"][i].stats()[0]
            pred = p5_predict(s2C[i], WROW[i])

            perm = torch.randperm(D, generator=torch.Generator().manual_seed(4242 + i))
            sc = p5_scores(meas, pred, p5_predict(s2C[i], WROW[i][perm]))
            sc["sigma2_cv"] = float(s2C[i].std() / s2C[i].mean().clamp_min(1e-300))
            sc["sigma2_mean"] = float(s2C[i].mean())

            sc["meas_rownorm"] = meas.norm(dim=1).cpu()
            p5.append(sc)
        del dWC, diffC, dgC
        torch.cuda.empty_cache()

        print(f"===== bits={bits}: STORED-ONLY fixture (the matched null)", flush=True)
        dgS, dWS, diffS, _ = sweep(bits, False, NB, "null")
        RS = {"W": {p: [R_of(dWS[p][i]) for i in range(NL)] for p in W_ARMS},
              "gamma": {p: [R_of(dgS[p][i]) for i in range(NL)] for p in G_ARMS},
              "diff": [R_of(diffS[i]) for i in range(NL)]}
        del dgS, dWS, diffS
        torch.cuda.empty_cache()

        CNT = frozen_counts(RC["W"]["SOURCE"], RC["diff"], RS["W"]["REPLAY"], RS["diff"],
                            seW["SOURCE"], seW["REFRESH"])
        bar3, bar4 = CNT["bar_P3"], CNT["bar_P4a"]
        n3, n4a, n4b = CNT["P3"], CNT["P4a"], CNT["P4b"]

        res["per_bits"][str(bits)] = {
            "R_consumed": RC, "R_null": RS, "bar_P3": bar3, "bar_P4a": bar4,
            "se2_W": seW, "P5": p5,
            "counts": CNT,
            "null_median": {"P3": float(sorted(RS["W"]["REPLAY"])[NL // 2]),
                            "P4a": float(sorted(RS["diff"])[NL // 2])},
        }
        print(f"BITS {bits}  P3 {n3}/{NL} (bar {bar3:.3g})   P4a {n4a}/{NL} (bar {bar4:.3g})   "
              f"P4b {n4b}/{NL}", flush=True)
        print(f"BITS {bits}  R SOURCE W  {[round(v, 2) for v in RC['W']['SOURCE']]}", flush=True)
        print(f"BITS {bits}  P5 ratio    {[round(v['ratio'], 3) for v in p5]}", flush=True)
        print(f"BITS {bits}  P5 cos      {[round(v['cos'], 3) for v in p5]}", flush=True)
        print(f"BITS {bits}  P5 signfrac {[round(v['sign_frac'], 3) for v in p5]}", flush=True)
        print(f"BITS {bits}  P5 cos_BAD  {[round(v['cos_bad'], 3) for v in p5]}   "
              f"(row-permuted W; if this tracks cos, the alignment claim is vacuous)", flush=True)
        print(f"BITS {bits}  sigma2 CV   {[round(v['sigma2_cv'], 4) for v in p5]}   "
              f"(near 0 => sigma^2 is coordinate-uniform: P5 tests scale + row-alignment with W, "
              f"NOT the sigma^2 profile)", flush=True)

    B_LOW = str(min(BITS))
    if B_LOW == "6" and "6" in res["per_bits"]:
        q = res["per_bits"]["6"]["counts"]
        gate("P3-SOURCE-W-NONZERO", q["P3"] >= 13,
             f"SOURCE's weight-site defect exceeds the matched stored-only null in {q['P3']}/{NL} "
             f"layers at 6 bits (threshold >= 13)")
        gate("P4a-SAME-MEAN", q["P4a"] >= 13,
             f"the paired (SOURCE - REFRESH) W defect is within the matched null in {q['P4a']}/{NL} "
             f"layers (threshold >= 13). The difference is analytically -r_f^T dy")
        gate("P4b-SMALLER-SE", q["P4b"] >= 14,
             f"SOURCE's W-site standard error is strictly smaller than REFRESH's in {q['P4b']}/{NL} "
             f"layers (threshold >= 14) with one fewer random draw")
    if "8" in res["per_bits"]:
        r8 = [v["ratio"] for v in res["per_bits"]["8"]["P5"]]
        med8 = sorted(r8)[len(r8) // 2]
        gate("P5-LAW-8BIT", 0.7 <= med8 <= 1.4,
             f"predicted/measured norm ratio at 8 bits, median over layers = {med8:.3f} "
             f"(expected range [0.7, 1.4]). Median cosine "
             f"{sorted(v['cos'] for v in res['per_bits']['8']['P5'])[NL // 2]:.3f}, sign_frac median "
             f"{sorted(v['sign_frac'] for v in res['per_bits']['8']['P5'])[NL // 2]:.3f}.  A ratio in "
             f"range with low cosine does not establish alignment.")
    if "6" in res["per_bits"]:
        r6 = [v["ratio"] for v in res["per_bits"]["6"]["P5"]]
        res["pred"]["P5_6bit_reported"] = {"median_ratio": sorted(r6)[len(r6) // 2], "gated": False}
        print(f"REPORT P5 at 6 bits (NOT gated): median ratio "
              f"{sorted(r6)[len(r6) // 2]:.3f}", flush=True)

    if len(BITS) >= 2:
        lo, hi = str(min(BITS)), str(max(BITS))
        rows = []
        for i in range(NL):
            a = res["per_bits"][lo]["P5"][i]
            b = res["per_bits"][hi]["P5"][i]
            rn_a, rn_b = a.pop("meas_rownorm"), b.pop("meas_rownorm")
            rows.append({
                "layer": i,
                "meas_ratio": a["meas_norm"] / max(b["meas_norm"], 1e-300),
                "sigma2_ratio": a["sigma2_mean"] / max(b["sigma2_mean"], 1e-300),
                "rownorm_cos": float((rn_a * rn_b).sum()
                                     / max(float(rn_a.norm() * rn_b.norm()), 1e-300))})
        res["P5_SCALE"] = {"bits_low": lo, "bits_high": hi, "rows": rows, "gated": False}
        print(f"REPORT P5-SCALE (curvature-free, NOT gated): b{lo}/b{hi} measured-mean ratio "
              f"{[round(r['meas_ratio'], 2) for r in rows]}", flush=True)
        print(f"REPORT P5-SCALE   sigma^2 ratio predicts "
              f"{[round(r['sigma2_ratio'], 2) for r in rows]}", flush=True)
        print(f"REPORT P5-SCALE   row-norm profile cos across widths "
              f"{[round(r['rownorm_cos'], 3) for r in rows]}  (near 1 => the same coordinates "
              f"carry the defect at both widths)", flush=True)
    else:
        for b in res["per_bits"]:
            for e in res["per_bits"][b]["P5"]:
                e.pop("meas_rownorm", None)

    res["fail"] = FAIL
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nSTORE_SNAPSHOT {'PASS' if not FAIL else 'FAIL'} "
          f"{len(res['gates']) - len(FAIL)}/{len(res['gates'])} gates -> {OUT}", flush=True)
    return 1 if FAIL else 0

if __name__ == "__main__":
    sys.exit(main())
