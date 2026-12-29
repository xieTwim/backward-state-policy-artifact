import json
import math
import os
import sys

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code", "norm"))
sys.path.insert(0, os.path.join(HERE, "..", "code", "store"))
# The algebra checks also run in an isolated interpreter without PyTorch.
if importlib.util.find_spec("torch") is not None:
    import torch
    import norm_policy as NP
elif "--selftest" not in sys.argv:
    raise ImportError("Install PyTorch to run the checkpoint probe")
from store_site_statistics import Moments, R_of, offline_sites_from

ALT = 500009
LAYER_STRIDE = 104729
EST = ("S_a", "P", "F_a", "F_p")

def seeds_for(layer, store_seed, fresh_seed, alt_layer):

    s, f = store_seed + LAYER_STRIDE * layer, fresh_seed + LAYER_STRIDE * layer
    if alt_layer is not None and layer == alt_layer:
        s, f = s + ALT, f + ALT
    return s, f

def residuals(C):

    return C["uq"] - C["u"], C["uf"] - C["u"]

def estimators(A, B):

    D = A["u"].shape[-1]
    Cc = A["dy"].shape[-1]
    r_a, rf_a = residuals(A)
    r_b, rf_b = residuals(B)
    dy_a, dy_b = A["dy"].reshape(-1, Cc), B["dy"].reshape(-1, Cc)
    g = A["g"]
    du_a, du_b = dy_a @ A["W"].t(), dy_b @ B["W"].t()
    r_a, r_b, rf_a, rf_b = (t.reshape(-1, D) for t in (r_a, r_b, rf_a, rf_b))
    dr, drf, ddy, ddu = r_a - r_b, rf_a - rf_b, dy_a - dy_b, du_a - du_b
    return products(r_a, rf_a, dr, drf, dy_a, ddy, du_a, ddu, g,
                    lambda r, y: r.t() @ y, lambda e: e.sum(0))


def products(r_a, rf_a, dr, drf, dy_a, ddy, du_a, ddu, g, outer, reduce_rows):
    return {
        "S_a": -outer(r_a, dy_a),
        "P": -0.5 * outer(dr, ddy),
        "F_a": -outer(rf_a, dy_a),
        "F_p": -0.5 * outer(drf, ddy),
        "e_a": reduce_rows((r_a / g) * du_a),
        "e_p": 0.5 * reduce_rows((dr / g) * ddu),
    }

def check_algebra():
    import itertools
    import operator

    # Two independent forward draws and two independent control draws.
    # With dy=3+r and W=4, the paired and single estimates both average -1.
    samples = {k: [] for k in (*EST, "e_a", "e_p")}
    for a, b, f, h in itertools.product((-1, 1), repeat=4):
        r, rf = residuals(dict(uq=6+a, uf=6+f, u=6))
        row = products(r, rf, a-b, f-h, 3+a, a-b, 4*(3+a), 4*(a-b), 2,
                       operator.mul, lambda x: x)
        for key in samples:
            samples[key].append(row[key])
        if 2*row["e_p"] != -4*row["P"] or 2*row["e_a"] != -4*row["S_a"]:
            raise ValueError("gain and weight contractions disagree")
    stats = {k: studentise(v) for k, v in samples.items()}
    means = {k: v["mean"] for k, v in stats.items()}
    if means != dict(S_a=-1, P=-1, F_a=0, F_p=0, e_a=2, e_p=2):
        raise ValueError("estimator means disagree")
    if not math.isclose(stats["P"]["se"]**2, 1/15) or stats["P"]["se"] >= stats["S_a"]["se"]:
        raise ValueError("paired variance mismatch")
    if seeds_for(0, 1, 2, 1) != (1, 2) or seeds_for(1, 1, 2, 1) != (604739, 604740):
        raise ValueError("alternate rounding stream mismatch")
    print("PASS 16 paired draws, contractions, control means, variance and streams")


def w_score(X, W, Wn):

    return float(-(X.double() * W.double()).sum() / Wn)

def identity_gap(E, g, W):

    gd, ep = g.double(), E["e_p"].double()
    Pd, Wd = E["P"].double(), W.double()
    lhs = float((gd * ep).sum())
    rhs = float(-(Pd * Wd).sum())
    scale = float((gd * ep).abs().sum() + (Pd * Wd).abs().sum())
    return abs(lhs - rhs) / max(scale, 1e-300), lhs, rhs

def row_aligned_fraction(mom, W):

    m, se = mom.stats()
    Wd = W.double()
    rown2 = Wd.pow(2).sum(1).clamp_min(1e-300)
    proj2 = (m * Wd).sum(1).pow(2)
    noise_row = (se.pow(2) * Wd.pow(2)).sum(1)
    mean2, se2 = float(m.pow(2).sum()), float(se.pow(2).sum())
    raw = float((proj2 / rown2).sum()) / max(mean2, 1e-300)
    num_c = float(((proj2 - noise_row) / rown2).sum())
    den_c = mean2 - se2
    corr = num_c / den_c if den_c > 0 else float("nan")
    return raw, corr, mean2, se2

def frame_split(mu, Wrows, se=None):

    mu = mu.double(); Wd = Wrows.double()
    rown2 = Wd.pow(2).sum(1).clamp_min(1e-300)
    par = float(((mu * Wd).sum(1).pow(2) / rown2).sum())
    tot = float(mu.pow(2).sum())
    out = {"total_raw": tot, "parallel_raw": par, "perp_raw": tot - par, "frac_parallel_raw": (par / tot if tot > 0 else float("nan"))}
    if se is not None:
        sed = se.double()
        parc = float((((mu * Wd).sum(1).pow(2) - (sed.pow(2) * Wd.pow(2)).sum(1)) / rown2).sum())
        totc = tot - float(sed.pow(2).sum())
        out.update({"total_corr": totc, "parallel_corr": parc, "perp_corr": totc - parc,
                    "frac_parallel_corr": (parc / totc if totc > 0 else float("nan"))})
    return out

def studentise(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    se = math.sqrt(var / n)
    return {"n": n, "mean": m, "se": se, "t": (m / se if se > 0 else float("nan"))}

def cos_with(v, g):
    v, g = v.double(), g.double()
    return float((v * g).sum() / (v.norm() * g.norm()).clamp_min(1e-300))

def _toy_capture(x, gamma, W, eps, bits, s_seed, f_seed):
    z, _ = NP._rmsnorm_fwd(x, eps)
    u = z * gamma.detach()
    uq, _ = NP.sr_uniform(u, bits, torch.Generator().manual_seed(s_seed))
    uf, _ = NP.sr_uniform(u, bits, torch.Generator().manual_seed(f_seed))
    return {"z": z, "u": u, "uq": uq, "uf": uf, "g": gamma.detach(), "W": W.detach()}

def selftest():
    torch.manual_seed(0)
    fails = []
    eps = 1e-6

    def check(name, ok, detail):
        print(f"  {'PASS' if ok else 'FAIL'} {name}  {detail}")
        if not ok:
            fails.append(name)

    N, D, C, bits = 64, 12, 10, 6
    x = torch.randn(N, D, dtype=torch.float64)
    gamma = (1.0 + 0.3 * torch.randn(D, dtype=torch.float64))
    W = torch.randn(D, C, dtype=torch.float64)
    dy = torch.randn(N, C, dtype=torch.float64)
    grads = {}
    for p in ("REFERENCE", "SOURCE", "NOISE", "REPLAY"):
        g_ = gamma.clone().requires_grad_(True); W_ = W.clone().requires_grad_(True)
        gs = torch.Generator().manual_seed(11); gf = torch.Generator().manual_seed(23)
        y = NP.NormLinearPolicy.apply(x, g_, W_, eps, bits, p, gs, gf, True, None, None)
        (y * dy).sum().backward()
        grads[p] = (g_.grad.clone(), W_.grad.clone())
    A = _toy_capture(x, gamma, W, eps, bits, 11, 23); A["dy"] = dy
    B = _toy_capture(x, gamma, W, eps, bits, 11 + ALT, 23 + ALT); B["dy"] = dy
    E = estimators(A, B)
    dS = grads["SOURCE"][1] - grads["REFERENCE"][1]
    dF = -(grads["NOISE"][1] - grads["REFERENCE"][1])
    de = grads["REPLAY"][0] - grads["REFERENCE"][0]
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))
    check("T1-S_a==autograd(SOURCE-REFERENCE)", rel(E["S_a"], dS) < 1e-12, f"rel {rel(E['S_a'], dS):.1e}")
    check("T1-F_a==-autograd(NOISE-REFERENCE)", rel(E["F_a"], dF) < 1e-12, f"rel {rel(E['F_a'], dF):.1e}")
    check("T1-e_a==autograd(REPLAY-REFERENCE)", rel(E["e_a"], de) < 1e-12, f"rel {rel(E['e_a'], de):.1e}")

    og_s, oW_s = offline_sites_from(A, "SOURCE", True); og_r, oW_r = offline_sites_from(A, "REFERENCE", True)
    check("T1-N6-offline-agrees", rel(E["S_a"], oW_s - oW_r) < 1e-12, f"rel {rel(E['S_a'], oW_s - oW_r):.1e}")

    B["dy"] = dy + 0.3 * torch.randn(N, C, dtype=torch.float64)
    E = estimators(A, B)
    gap, lhs, rhs = identity_gap(E, gamma, W)
    check("T2-identity", gap < 1e-12, f"gap {gap:.1e} (lhs {lhs:.4e} rhs {rhs:.4e})")
    gap_a = abs(float((gamma * E["e_a"]).sum()) - float(-(E["S_a"] * W).sum()))
    check("T2-identity-single", gap_a < 1e-10 * (abs(lhs) + 1), f"gap {gap_a:.1e}")

    torch.manual_seed(1)
    N, D, C, bits, M = 6, 5, 4, 4, 6000
    x = torch.randn(N, D, dtype=torch.float64)
    gamma = 1.0 + 0.2 * torch.randn(D, dtype=torch.float64)
    W = 0.7 * torch.randn(D, C, dtype=torch.float64)
    Wn = float(W.norm())
    momS, momP, momFa, momFp = (Moments((D, C)) for _ in range(4))
    momE_a, momE_p = Moments((D,)), Moments((D,))
    sc = {k: [] for k in EST}
    z, _ = NP._rmsnorm_fwd(x, eps); u = z * gamma

    def fwd_bwd_draw(seed):
        uq, _ = NP.sr_uniform(u, bits, torch.Generator().manual_seed(seed))
        uf, _ = NP.sr_uniform(u, bits, torch.Generator().manual_seed(seed + 7))
        y = uq @ W
        dyv = y.pow(2) + y
        return {"z": z, "u": u, "uq": uq, "uf": uf, "g": gamma, "W": W, "dy": dyv}

    for m in range(M):
        Ea = estimators(fwd_bwd_draw(1000 + 2 * m), fwd_bwd_draw(1000 + 2 * m + 1))
        momS.add(Ea["S_a"]); momP.add(Ea["P"]); momFa.add(Ea["F_a"]); momFp.add(Ea["F_p"])
        momE_a.add(Ea["e_a"]); momE_p.add(Ea["e_p"])
        for k in EST:
            sc[k].append(w_score(Ea[k], W, Wn))
    mS, seS = momS.stats(); mP, seP = momP.stats()
    z_eq = float(((mS - mP).abs() / (seS.pow(2) + seP.pow(2)).sqrt()).max())
    check("T3-E[P]==E[S]", z_eq < 4.5, f"max |z| over {D * C} coords {z_eq:.2f}; ||E[S]|| {float(mS.norm()):.4f} resolved at R {R_of(momS):.1f} (single) / {R_of(momP):.1f} (paired)")
    vr = float(seP.pow(2).sum() / seS.pow(2).sum())
    check("T3-var(P)<<var(S)", vr < 0.5, f"sum se^2 ratio paired/single {vr:.3f}")
    mFa, seFa = momFa.stats(); mFp, seFp = momFp.stats()
    zFa, zFp = float((mFa.abs() / seFa).max()), float((mFp.abs() / seFp).max())
    check("T3-controls-centre-on-0", zFa < 4.5 and zFp < 4.5, f"max |z| fresh single {zFa:.2f} paired {zFp:.2f}")
    tS, tP = studentise(sc["S_a"]), studentise(sc["P"])
    check("T3-score-sign-and-power", (tS["mean"] > 0) == (tP["mean"] > 0) and abs(tP["t"]) > abs(tS["t"]),
          f"W-score t single {tS['t']:.1f} paired {tP['t']:.1f} (means {tS['mean']:.4f} / {tP['mean']:.4f})")
    zc = max(abs(studentise(sc["F_a"])["t"]), abs(studentise(sc["F_p"])["t"]))
    check("T3-control-scores-centre-on-0", zc < 4.5, f"max |t| {zc:.2f}")

    cP = -(mP * W).sum(1) / gamma
    check("T3-producer==contraction(mean)", rel(momE_p.stats()[0], cP) < 1e-10, f"rel {rel(momE_p.stats()[0], cP):.1e}")
    raw, corr, _, _ = row_aligned_fraction(momP, W)
    check("T3-row-fraction-in-[0,1]", 0.0 <= raw <= 1.0 + 1e-12, f"raw {raw:.3f} corrected {corr:.3f}")

    def stack(alt_layer, base_s=77, base_f=99):
        xs = torch.randn(8, D, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        caps = []
        h = xs
        for L in range(2):
            s_, f_ = seeds_for(L, base_s, base_f, alt_layer)
            cap = _toy_capture(h, gamma, W, eps, bits, s_, f_)
            caps.append(cap)
            h = h + (cap["uq"] @ W) @ W.t()
        return caps
    ca, cb = stack(None), stack(1)
    same0 = torch.equal(ca[0]["u"], cb[0]["u"]) and torch.equal(ca[0]["uq"], cb[0]["uq"])
    same1u = torch.equal(ca[1]["u"], cb[1]["u"])
    diff1q = not torch.equal(ca[1]["uq"], cb[1]["uq"]) and not torch.equal(ca[1]["uf"], cb[1]["uf"])
    check("T4-prefix-bitwise-alt-differs", same0 and same1u and diff1q, f"layer0 same {same0}, layer1 u same {same1u}, layer1 draws differ {diff1q}")
    cb0 = stack(0)
    check("T4-alt-at-0-changes-suffix", not torch.equal(ca[1]["u"], cb0[1]["u"]) and not torch.equal(ca[0]["uq"], cb0[0]["uq"]), "alt at layer 0 propagates")

    fs = frame_split(mP, W, seP)
    check("T5-frame-split-pythagoras", abs(fs["parallel_raw"] + fs["perp_raw"] - fs["total_raw"]) < 1e-12 * max(fs["total_raw"], 1e-300) and 0.0 <= fs["frac_parallel_raw"] <= 1.0 + 1e-12
          and abs(fs["parallel_corr"] + fs["perp_corr"] - fs["total_corr"]) < 1e-12 * max(abs(fs["total_corr"]), 1e-300),
          f"raw total {fs['total_raw']:.4e} parallel {fs['parallel_raw']:.4e} frac {fs['frac_parallel_raw']:.3f}; corr total {fs['total_corr']:.4e} frac {fs['frac_parallel_corr']:.3f}")
    fs2 = frame_split(mP, W.clone())
    check("T5-frame-same-rows", abs(fs2["parallel_raw"] - fs["parallel_raw"]) < 1e-12, "a copy of W gives the same split")
    Wr = W + 0.5 * torch.randn_like(W)
    fsr = frame_split(mP, Wr)
    check("T5-frame-rotated-rows-differ", abs(fsr["parallel_raw"] - fs["parallel_raw"]) > 1e-9 and abs(fsr["total_raw"] - fs["total_raw"]) < 1e-12,
          f"rotated frame: parallel {fsr['parallel_raw']:.4e} vs {fs['parallel_raw']:.4e}, total unchanged")
    nb_, bs_ = 6, M // 6
    eb = []
    for b in range(nb_):
        mb = Moments((D, C))
        for m in range(b * bs_, (b + 1) * bs_):
            mb.add(estimators(fwd_bwd_draw(1000 + 2 * m), fwd_bwd_draw(1000 + 2 * m + 1))["P"])
        mm, ss = mb.stats(); eb.append(float(mm.pow(2).sum() - ss.pow(2).sum()))
    full = float(mP.pow(2).sum() - seP.pow(2).sum())
    st = studentise(eb)
    check("T5-block-energy-matches-full", abs(st["mean"] - full) < 4 * st["se"] + 1e-12, f"blocks mean {st['mean']:.4e} +- {st['se']:.1e} vs full {full:.4e} (same estimand on an iid toy)")

    blocks = []
    for b in range(nb_):
        mb = Moments((D, C))
        for m in range(b * bs_, (b + 1) * bs_):
            mb.add(estimators(fwd_bwd_draw(1000 + 2 * m), fwd_bwd_draw(1000 + 2 * m + 1))["P"])
        blocks.append(mb)
    n_ = nb_ * bs_; S_ = sum(b_.s for b_ in blocks); Q_ = sum(float(b_.s2.sum()) for b_ in blocks)
    E_all = (float(S_.pow(2).sum()) - Q_) / (n_ * (n_ - 1))
    check("T5-overall-U-statistic==mean2-se2", abs(E_all - full) < 1e-12 * max(abs(full), 1e-300), f"{E_all:.6e} vs {full:.6e}")
    loo = []
    for b_ in blocks:
        nn = n_ - b_.n; Sb = S_ - b_.s; Qb = Q_ - float(b_.s2.sum()); loo.append((float(Sb.pow(2).sum()) - Qb) / (nn * (nn - 1)))
    lm = sum(loo) / nb_; jk = math.sqrt((nb_ - 1) / nb_ * sum((x - lm) ** 2 for x in loo))
    check("T5-jackknife-se-sane", 0 < jk < 0.5 * abs(full) and abs(E_all - full) < 3 * jk + 1e-12, f"jackknife se {jk:.2e} on E {E_all:.4e}")

    bl = [Moments((2, 2)) for _ in range(4)]
    for b in range(4):
        for _ in range(5): bl[b].add(torch.full((2, 2), 1.0 if b % 2 == 0 else -1.0, dtype=torch.float64))
    S_ = sum(b_.s for b_ in bl); Q_ = sum(float(b_.s2.sum()) for b_ in bl); nn = 20
    E_het = (float(S_.pow(2).sum()) - Q_) / (nn * (nn - 1))
    eb_het = [float(b_.stats()[0].pow(2).sum() - b_.stats()[1].pow(2).sum()) for b_ in bl]
    check("T5-heterogeneity-fixture", abs(E_het - (-4 / 19)) < 1e-12 and abs(sum(eb_het) / 4 - 4.0) < 1e-12,
          f"overall U-statistic {E_het:.4f} (population-mean energy 0, unbiased value -4/19) vs block average {sum(eb_het)/4:.1f}: different estimands")
    print("CHECK", "PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1

def main():
    import torch.nn.functional as F
    import model_fog as M
    import train_fog as TF

    CKPT, OUT = os.environ["CKPT"], os.environ["OUT"]
    NB = int(os.environ.get("NB", "472"))
    MBS = int(os.environ.get("MBS", "1"))
    BITS = int(os.environ.get("BITS", "6"))
    SEED = int(os.environ.get("PSEED", "5150"))
    WOFF = int(os.environ.get("WOFF", "768"))
    LAYERS = [int(t) for t in os.environ.get("LAYERS", "15").split(",")]
    NOSTORE = os.environ.get("NOSTORE", "0") == "1"
    FRESH_BUMP = int(os.environ.get("FRESH_BUMP", "1"))
    SINGLE_LAYERS = [int(t) for t in os.environ.get("SINGLE_LAYERS", "").split(",") if t != ""]
    NBLOCK = int(os.environ.get("NBLOCK", "8"))
    W0_CKPT = os.environ.get("W0_CKPT", "")
    W0_ITER = int(os.environ.get("W0_ITER", "-1"))

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    sd = torch.load(CKPT, map_location=dev, weights_only=False)
    c = sd["cfg"]
    assert not c.get("FP8") and not c.get("FP8_DPA"), (c.get("FP8"), c.get("FP8_DPA"))

    import glob as _glob
    meta_p = os.environ.get("META") or os.path.join(os.path.dirname(CKPT), "run_meta.json")
    if not os.path.exists(meta_p) and not os.environ.get("META"):
        cands = sorted(_glob.glob(os.path.join(os.path.dirname(CKPT), "run_meta_resume*.json")))
        assert len(cands) == 1, ("exactly one run_meta_resume*.json is required when run_meta.json is absent", cands)
        meta_p = cands[0]
    assert os.path.exists(meta_p), ("a run_meta file is required beside the checkpoint to classify the state", meta_p)
    env = json.load(open(meta_p)).get("env", {})
    if NOSTORE:
        assert (not env.get("NP_ON")) or (env.get("NP_ON") == "1" and env.get("NP_CONSUMED") == "0"), ("NOSTORE variant: the state must be a NO-STORE (BF16) arm or a same-path non-consumed arm", meta_p, env)
    elif env.get("NP_ON") == "1" and env.get("NP_CONSUMED") == "0":

        NOSTORE = True
        print(f"D10: same-path non-consumed state (NP_ON=1 NP_CONSUMED=0 NP_POLICY={env.get('NP_POLICY')}) -> read as NO-STORE", flush=True)
    else:
        assert env.get("NP_ON") == "1" and env.get("NP_CONSUMED") == "1", ("not a consumed-store arm", meta_p, env)
        assert int(env.get("NP_BITS", -1)) == BITS, ("the state was trained at a different store width", env.get("NP_BITS"), BITS)
    assert TF.CFG["DATA"] == c["DATA"], (TF.CFG["DATA"], c["DATA"])
    _, val_files, dtype, vocab = TF.data_files()
    va = TF.Windows(val_files, dtype, c["SEQ"], 0, permute=False)
    assert WOFF + NB * MBS <= len(va), ("window budget exceeds the validation set", WOFF, NB, MBS, len(va))
    cfg = M.FogConfig(vocab_size=c["VOCAB"] or vocab, n_layer=c["N_LAYER"], n_embd=c["N_EMBD"],
                      n_head=c["N_HEAD"], n_kv_head=c["N_KV_HEAD"], ffn_hidden=c["FFN"],
                      block_size=c["SEQ"], tie_embeddings=bool(c["TIE"]), attn=c["ATTN"])
    model = M.FogGPT(cfg).to(dev)
    model.load_state_dict(sd["model"], strict=True)
    model.train()
    NL, D = cfg.n_layer, cfg.n_embd
    assert all(0 <= L < NL for L in LAYERS), (LAYERS, NL)
    assert all(0 <= L < NL for L in SINGLE_LAYERS) and not set(SINGLE_LAYERS) & set(LAYERS), (SINGLE_LAYERS, LAYERS)
    CAPL = sorted(set(LAYERS) | set(SINGLE_LAYERS))
    assert NB % NBLOCK == 0, ("NB must split into NBLOCK equal window blocks", NB, NBLOCK)
    own = env.get("NP_POLICY")
    print(f"loaded {CKPT} iter {sd['iter']} attn={c['ATTN']} layers={NL} d={D} own_policy={own} NP_BITS={env.get('NP_BITS')} "
          f"nostore={NOSTORE} probe layers={LAYERS} NB={NB} WOFF={WOFF} PSEED={SEED}", flush=True)

    STATE = {"bits": BITS, "store_seed": 0, "fresh_seed": 0, "alt_layer": None, "capture": (), "policy": "REFERENCE"}
    CAP = {}

    def policy_block_forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        i = self._pidx
        s_seed, f_seed = seeds_for(i, STATE["store_seed"], STATE["fresh_seed"], STATE["alt_layer"])
        gs = torch.Generator(device=x.device); gs.manual_seed(s_seed)
        gf = torch.Generator(device=x.device); gf.manual_seed(f_seed)
        h = NP.NormLinearPolicy.apply(x, self.n2.weight, self.mlp.fc1.weight.t(), self.n2.eps,
                                      STATE["bits"], STATE["policy"], gs, gf, True, None, torch.float32)
        if i in STATE["capture"]:
            xf = x.float()
            z, _ = NP._rmsnorm_fwd(xf, self.n2.eps)
            g = self.n2.weight.detach()
            u = z * g
            gs2 = torch.Generator(device=x.device); gs2.manual_seed(s_seed)
            gf2 = torch.Generator(device=x.device); gf2.manual_seed(f_seed)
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
        xb, yb = va.get([WOFF + k * MBS + j for j in range(MBS)])
        return xb.to(dev), yb.to(dev)

    def fwd_bwd(batch, k, capture=(), policy="REFERENCE", alt_layer=None, backward=True, fresh_bump=0):
        STATE.update(policy=policy, capture=tuple(capture), alt_layer=alt_layer,
                     store_seed=SEED + 7919 * k, fresh_seed=SEED + 7919 * k + FRESH_BUMP + fresh_bump)
        CAP.clear()
        model.zero_grad(set_to_none=True)
        xb, yb = batch
        ctx = torch.enable_grad() if backward else torch.no_grad()
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(xb, yb)
        if backward:
            loss.backward()
        return float(loss.detach())

    res = {"probe": "store_paired", "derived_from": "probes/store_site_statistics.py", "ckpt": CKPT,
           "iter": int(sd["iter"]), "own_policy": own, "nostore": NOSTORE, "nb": NB, "mbs": MBS, "bits": BITS,
           "layers_probed": LAYERS, "single_layers": SINGLE_LAYERS, "nblock": NBLOCK, "w0_ckpt": W0_CKPT,
           "n_layer": NL, "d": D, "seed": SEED, "woff": WOFF, "alt": ALT, "fresh_bump": FRESH_BUMP, "gates": {}}
    FAIL = []

    def gate(name, cond, detail):
        res["gates"][name] = {"pass": bool(cond), "detail": detail}
        print(("PASS " if cond else "FAIL ") + name + " " + detail, flush=True)
        if not cond:
            FAIL.append(name)

    b0 = get_batch(0)
    l1 = fwd_bwd(b0, 0, backward=False); l2 = fwd_bwd(b0, 0, backward=False)
    gate("V-DET", l1 == l2, f"two identical forwards, one loss: {l1:.6f} {l2:.6f}")
    l3 = fwd_bwd(b0, 0, backward=False, fresh_bump=ALT)
    gate("G-FRESH-INERT", l3 == l1, f"re-seeding the fresh stream leaves the REFERENCE forward unchanged: {l3:.6f} vs {l1:.6f}")
    worst = {}
    for p in ("REFERENCE", "SOURCE"):
        fwd_bwd(b0, 0, capture=CAPL, policy=p)
        w = 0.0
        for L in CAPL:
            og, oW = offline_sites_from(CAP[L], p, True)
            for off, auto in ((og, PARAM[GAMMA[L]].grad.float()), (oW, PARAM[FC1[L]].grad.float().t())):
                w = max(w, float((off - auto).abs().max() / auto.abs().max().clamp_min(1e-30)))
        worst[p] = w
    gate("V-CAPTURE", max(worst.values()) < 1e-4, "offline == autograd at the probed layers: " + " ".join(f"{p}={worst[p]:.1e}" for p in worst))

    la = fwd_bwd(b0, 0, capture=LAYERS)
    A0 = {L: dict(CAP[L]) for L in LAYERS}
    pre_ok, det = True, []
    for L in LAYERS:
        lb = fwd_bwd(b0, 0, capture=[L], alt_layer=L)
        B0 = CAP[L]
        same_u = torch.equal(A0[L]["u"], B0["u"]); diff_q = not torch.equal(A0[L]["uq"], B0["uq"]); diff_f = not torch.equal(A0[L]["uf"], B0["uf"])
        pre_ok &= same_u and diff_q and diff_f
        det.append(f"L{L}: u_a==u_b {same_u}, uq differ {diff_q}, uf differ {diff_f}, loss {la:.6f}->{lb:.6f} (reported)")

        A64 = {kk: v.double() for kk, v in A0[L].items()}
        B64 = {kk: v.double() for kk, v in B0.items()}
        gap, lhs, rhs = identity_gap(estimators(A64, B64), A64["g"], A64["W"])
        del A64, B64
        gate(f"G-IDENTITY-L{L}", gap < 1e-9, f"float64, first window — gamma^T e_p vs -<P,W>_F: {lhs:.6e} {rhs:.6e} gap {gap:.1e}")
    gate("G-PREFIX", pre_ok, "; ".join(det))
    CAP.clear(); torch.cuda.empty_cache()

    mom = {L: {k: Moments((D, PARAM[FC1[L]].shape[0]), dev) for k in EST} for L in LAYERS}
    momE = {L: {k: Moments((D,), dev) for k in ("e_a", "e_p")} for L in LAYERS}

    momB = {L: [Moments((D, PARAM[FC1[L]].shape[0]), dev) for _ in range(NBLOCK)] for L in LAYERS}

    momS = {L: {k: Moments((D, PARAM[FC1[L]].shape[0]), dev) for k in ("S_a", "F_a")} for L in SINGLE_LAYERS}
    momSe = {L: Moments((D,), dev) for L in SINGLE_LAYERS}
    scoresS = {L: {k: [] for k in ("S_a", "F_a")} for L in SINGLE_LAYERS}
    scores = {L: {k: [] for k in EST} for L in LAYERS}
    losses = {"a": [], "b": {L: [] for L in LAYERS}}
    s2 = {L: torch.zeros(D, device=dev, dtype=torch.float64) for L in CAPL}
    u2 = {L: torch.zeros(D, device=dev, dtype=torch.float64) for L in CAPL}
    Wn = {L: float(PARAM[FC1[L]].detach().double().norm()) for L in CAPL}
    Wt = {L: PARAM[FC1[L]].detach().t().float() for L in CAPL}

    W0 = {}
    if W0_CKPT:
        assert W0_ITER >= 0, "W0_ITER is REQUIRED with W0_CKPT "
        sd0 = torch.load(W0_CKPT, map_location="cpu", weights_only=False)
        assert int(sd0["iter"]) == W0_ITER, ("W0_CKPT carries a different iteration", int(sd0["iter"]), W0_ITER)
        assert sd0["cfg"].get("SEED") == c.get("SEED") and sd0["cfg"].get("DATA_SEED") == c.get("DATA_SEED"), ("W0_CKPT is another seed's state", sd0["cfg"].get("SEED"), c.get("SEED"))
        for L in LAYERS:
            W0[L] = sd0["model"][FC1[L]].t().float().to(dev)
        res["w0_ckpt_iter"] = int(sd0["iter"])
        del sd0
    id_worst = {L: 0.0 for L in LAYERS}
    BS = NB // NBLOCK
    for k in range(NB):
        bk = get_batch(k)
        losses["a"].append(fwd_bwd(bk, k, capture=CAPL))
        A = {L: dict(CAP[L]) for L in CAPL}
        for L in CAPL:
            s2[L] += A[L]["s2"].double(); u2[L] += A[L]["u2"].double()
        for L in SINGLE_LAYERS:
            r_a, rf_a = residuals(A[L]); Cc = A[L]["dy"].shape[-1]
            dy = A[L]["dy"].reshape(-1, Cc); r_a = r_a.reshape(-1, D); rf_a = rf_a.reshape(-1, D)
            Sa, Fa = -(r_a.t() @ dy), -(rf_a.t() @ dy)
            momS[L]["S_a"].add(Sa); momS[L]["F_a"].add(Fa)
            momSe[L].add(((r_a / A[L]["g"]) * (dy @ A[L]["W"].t())).sum(0))
            scoresS[L]["S_a"].append(w_score(Sa, Wt[L], Wn[L])); scoresS[L]["F_a"].append(w_score(Fa, Wt[L], Wn[L]))
        for L in LAYERS:
            losses["b"][L].append(fwd_bwd(bk, k, capture=[L], alt_layer=L))
            E = estimators(A[L], CAP[L])
            for kk in EST:
                mom[L][kk].add(E[kk]); scores[L][kk].append(w_score(E[kk], Wt[L], Wn[L]))
            momB[L][k // BS].add(E["P"])
            for kk in ("e_a", "e_p"):
                momE[L][kk].add(E[kk])
            gap, _, _ = identity_gap(E, A[L]["g"], Wt[L])
            id_worst[L] = max(id_worst[L], gap)
        if (k + 1) % 32 == 0:
            print(f"  {k + 1}/{NB}  " + " ".join(f"L{L}: t_P={studentise(scores[L]['P'])['t']:+.2f} t_S={studentise(scores[L]['S_a'])['t']:+.2f}" for L in LAYERS), flush=True)
    gate("G-IDENTITY-SWEEP", max(id_worst.values()) < 1e-4, "worst float32 identity gap over the sweep (relative to the summand scale): " + " ".join(f"L{L}={id_worst[L]:.1e}" for L in LAYERS))

    out = {}
    for L in LAYERS:
        g = PARAM[GAMMA[L]].detach()
        o = {"gamma_rms": float(g.float().pow(2).mean().sqrt()),
             "store_noise_rel": float(s2[L].sum() / u2[L].sum().clamp_min(1e-300)),
             "loss_a_mean": sum(losses["a"]) / NB, "loss_b_mean": sum(losses["b"][L]) / NB,
             "W_fro": Wn[L], "est": {}}
        for kk in EST:
            m_ = mom[L][kk]
            raw, corr, mean2, se2 = row_aligned_fraction(m_, Wt[L])
            mu = m_.stats()[0]
            contraction = -(mu * Wt[L].double()).sum(1) / g.double()
            o["est"][kk] = {"R": R_of(m_), "mean2": mean2, "se2": se2, "true_mean2": mean2 - se2,
                            "row_aligned_frac_raw": raw, "row_aligned_frac_corr": corr,
                            "cos_contraction_vs_gamma": cos_with(contraction, g),
                            "w_score": studentise(scores[L][kk]), "w_score_samples": scores[L][kk]}
        for kk in ("e_a", "e_p"):
            m_ = momE[L][kk]
            o["est"][kk] = {"R": R_of(m_), "mean2": float(m_.stats()[0].pow(2).sum()), "se2": float(m_.stats()[1].pow(2).sum()),
                            "cos_vs_gamma": cos_with(m_.stats()[0], g)}

        eb = []
        for b in range(NBLOCK):
            mb, sb = momB[L][b].stats()
            eb.append(float(mb.pow(2).sum() - sb.pow(2).sum()))
        o["est"]["P"]["energy_blocks"] = eb
        o["est"]["P"]["energy_block_stats"] = studentise(eb)
        muP, seP_ = mom[L]["P"].stats()
        o["est"]["P"]["frames"] = {"current": frame_split(muP, Wt[L], seP_)}
        if L in W0:
            o["est"]["P"]["frames"]["frozen"] = frame_split(muP, W0[L], seP_)

        n = NB; S = sum(momB[L][b].s for b in range(NBLOCK)); Q = float(sum(float(momB[L][b].s2.sum()) for b in range(NBLOCK)))
        E_all = (float(S.pow(2).sum()) - Q) / (n * (n - 1))
        loo = []
        for b in range(NBLOCK):
            nb_ = n - momB[L][b].n
            Sb = S - momB[L][b].s; Qb = Q - float(momB[L][b].s2.sum())
            loo.append((float(Sb.pow(2).sum()) - Qb) / (nb_ * (nb_ - 1)))
        lm = sum(loo) / NBLOCK
        jk_se = math.sqrt((NBLOCK - 1) / NBLOCK * sum((x - lm) ** 2 for x in loo))
        o["est"]["P"]["energy_overall"] = E_all
        o["est"]["P"]["energy_loo"] = loo
        o["est"]["P"]["energy_jk_se"] = jk_se

        sc = scores[L]["P"]; st_ = studentise(sc)
        o["est"]["P"]["heterogeneity_indicator"] = {"window_var_over_n_mean2": (st_["se"] ** 2 * len(sc)) / max(st_["mean"] ** 2 * (len(sc) - 1), 1e-300),
                                                    "note": "sample variance of the per-window W-score / ((n-1) mean^2): a noisy diagnostic of the fixed-set heterogeneity's scale on the projection, not a bound"}
        del S
        o["est"]["P"]["row_coeff_gamma_mu"] = (-(muP * Wt[L].double()).sum(1)).tolist()
        out[str(L)] = o
        print(f"===== layer {L}: store_noise_rel {o['store_noise_rel']:.4f} gamma_rms {o['gamma_rms']:.3f}", flush=True)
        for kk in EST:
            e = o["est"][kk]; t = e["w_score"]
            print(f"  {kk:4} R {e['R']:8.4f}  true_mean2 {e['true_mean2']:+.3e}  row-frac raw {e['row_aligned_frac_raw']:.3f} corr {e['row_aligned_frac_corr']:.3f}"
                  f"  W-score mean {t['mean']:+.4e} se {t['se']:.2e} t {t['t']:+.2f}  cos(contraction,gamma) {e['cos_contraction_vs_gamma']:+.3f}", flush=True)
        for kk in ("e_a", "e_p"):
            e = o["est"][kk]
            print(f"  {kk:4} R_gamma {e['R']:8.3f}  cos(mean,gamma) {e['cos_vs_gamma']:+.3f}", flush=True)
    for L in SINGLE_LAYERS:
        g = PARAM[GAMMA[L]].detach()
        o = {"gamma_rms": float(g.float().pow(2).mean().sqrt()), "single_draw_only": True,
             "store_noise_rel": float(s2[L].sum() / u2[L].sum().clamp_min(1e-300)), "W_fro": Wn[L], "est": {}}
        for kk in ("S_a", "F_a"):
            m_ = momS[L][kk]
            raw, corr, mean2, se2 = row_aligned_fraction(m_, Wt[L])
            mu = m_.stats()[0]
            o["est"][kk] = {"R": R_of(m_), "mean2": mean2, "se2": se2, "true_mean2": mean2 - se2,
                            "row_aligned_frac_raw": raw, "row_aligned_frac_corr": corr,
                            "cos_contraction_vs_gamma": cos_with(-(mu * Wt[L].double()).sum(1) / g.double(), g),
                            "w_score": studentise(scoresS[L][kk]), "w_score_samples": scoresS[L][kk]}
        o["est"]["e_a"] = {"R": R_of(momSe[L]), "cos_vs_gamma": cos_with(momSe[L].stats()[0], g)}
        out[str(L)] = o
        print(f"===== layer {L} (single-draw): S_a R {o['est']['S_a']['R']:.4f} true_mean2 {o['est']['S_a']['true_mean2']:+.3e} "
              f"W-score t {o['est']['S_a']['w_score']['t']:+.2f} | F_a t {o['est']['F_a']['w_score']['t']:+.2f} | e_a R {o['est']['e_a']['R']:.1f}", flush=True)
    res["layers"] = out
    res["fail"] = FAIL

    r2 = {}
    for L in LAYERS:
        for kk in ("F_a", "F_p"):
            t = out[str(L)]["est"][kk]["w_score"]["t"]
            r2[f"L{L}/{kk}"] = {"t": t, "pass": bool(math.isfinite(t) and abs(t) <= 3.5)}
    res["validity"] = {"R2": r2, "valid": (not FAIL) and all(v["pass"] for v in r2.values())}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nSTORE_PAIRED wiring {'PASS' if not FAIL else 'FAIL'} {len(res['gates']) - len(FAIL)}/{len(res['gates'])} gates; "
          f"R2 {'PASS' if all(v['pass'] for v in r2.values()) else 'ALARM'} " + " ".join(f"{k}={v['t']:+.2f}" for k, v in r2.items())
          + f"; cell {'VALID' if res['validity']['valid'] else 'INVALID'} -> {OUT}", flush=True)
    return 0 if res["validity"]["valid"] else 1

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        check_algebra()
        if "torch" in globals():
            sys.exit(selftest())
        print("CHECK PASS (standard library)")
        sys.exit(0)
    sys.exit(main())
