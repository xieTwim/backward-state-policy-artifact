import math
import os
import torch
import torch.nn.functional as F

def _quantizers(dpa):

    from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
    qf = dpa.quantizers["scaling_fwd"]
    return qf[_u.META_QKV], qf[_u.META_S], qf[_u.META_O]

def _deq_through(quantizer, t):

    q8 = quantizer(t.contiguous())
    return q8.dequantize() if hasattr(q8, "dequantize") else q8

def _fp8_tile_roundtrip(x, mask, tile=64):

    B, nh, T, _ = x.shape
    assert T % tile == 0, (T, tile)
    nt = T // tile
    xt = x.reshape(B, nh, nt, tile, nt, tile)
    if mask is not None:
        m6 = mask.reshape(nt, tile, nt, tile).view(1, 1, nt, tile, nt, tile)
        xt = xt.masked_fill(m6, 0.0)
    amax = xt.abs().amax(dim=(3, 5), keepdim=True)

    scale = torch.clamp(amax / 448.0, min=2.0 ** -20)
    q8 = (xt / scale).to(torch.float8_e4m3fn).float() * scale
    if mask is not None:
        q8 = q8.masked_fill(m6, 0.0)
    return q8.reshape(B, nh, T, T)

_FP8X_FMT = {"e4m3": (torch.float8_e4m3fn, 448.0, 3, -6), "e5m2": (torch.float8_e5m2, 57344.0, 2, -14)}

def parse_fp8x_spec(spec):

    parts = spec.split("_")
    if len(parts) != 4:
        raise ValueError(f"CADJ_DS_SPEC={spec!r}: expected <fmt>_<tile>_<round>_<floor>")
    fmt, tile, rnd, flo = parts
    if fmt not in _FP8X_FMT or rnd not in ("rtn", "sr") or flo not in ("f20", "nf"):
        raise ValueError(f"CADJ_DS_SPEC={spec!r}: bad field")
    if tile == "row":
        t = "row"
    elif tile.startswith("t") and tile[1:].isdigit() and int(tile[1:]) > 0:
        t = int(tile[1:])
    else:
        raise ValueError(f"CADJ_DS_SPEC={spec!r}: bad tile")
    return fmt, t, rnd, flo

def _fp8x_roundtrip(x, mask, spec, gen=None):

    fmt, tile, rnd, flo = spec
    dt, fmax, M, emin = _FP8X_FMT[fmt]
    B, nh, T, _ = x.shape
    if tile == "row":
        xm = x.masked_fill(mask.view(1, 1, T, T), 0.0) if mask is not None else x
        amax = xm.abs().amax(dim=-1, keepdim=True)
    else:
        assert T % tile == 0, (T, tile)
        nt = T // tile
        xm = x.reshape(B, nh, nt, tile, nt, tile)
        if mask is not None:
            m6 = mask.reshape(nt, tile, nt, tile).view(1, 1, nt, tile, nt, tile)
            xm = xm.masked_fill(m6, 0.0)
        amax = xm.abs().amax(dim=(3, 5), keepdim=True)
    if flo == "f20":
        scale = torch.clamp(amax / fmax, min=2.0 ** -20)
    else:
        scale = torch.clamp(torch.where(amax > 0, amax / fmax, torch.ones_like(amax)), min=torch.finfo(torch.float32).tiny)
    y = xm / scale
    if rnd == "rtn":
        q = y.to(dt).float()
    else:
        if gen is None:
            raise ValueError("stochastic rounding needs a generator")
        a_ = y.abs()
        e = torch.floor(torch.log2(a_.clamp_min(2.0 ** (emin - M - 8)))).clamp(min=emin)
        delta = torch.pow(2.0, e - M)
        lo = torch.floor(a_ / delta) * delta
        u = torch.rand(a_.shape, generator=gen, device=a_.device, dtype=a_.dtype)
        q = (torch.sign(y) * torch.clamp(lo + delta * (u < (a_ - lo) / delta).to(a_.dtype), max=fmax)).to(dt).float()
    out = q * scale
    if tile == "row":
        return out.masked_fill(mask.view(1, 1, T, T), 0.0) if mask is not None else out
    if mask is not None:
        out = out.masked_fill(m6, 0.0)
    return out.reshape(B, nh, T, T)

_SR_CALLS = [0]

def _sr_generator(device):

    base = int(os.environ["CADJ_SR_SEED"])
    rank = int(os.environ.get("RANK", "0"))
    n = _SR_CALLS[0]
    _SR_CALLS[0] += 1

    assert 0 <= base < 2 ** 16 and 0 <= rank < 2 ** 8 and 0 <= n < 2 ** 38, (base, rank, n)
    return torch.Generator(device=device).manual_seed((base << 46) | (rank << 38) | n)

def core_backward(q, k, v, dO, O_fwd, dpa, *, remat="quant", vsrc="quant", center="consistent", pquant=True, causal=True,
                  cast="raw", ds_repr="fp32", diag=None, ds_spec=None, ds_gen=None):

    assert cast in ("raw", "project_mean", "project"), cast
    assert ds_repr in ("fp32", "bf16", "fp8", "fp8x"), ds_repr
    if ds_repr == "fp8x":
        assert ds_spec is not None, "ds_repr=fp8x needs ds_spec (parse_fp8x_spec)"
    QKVz, Sz, Oz = _quantizers(dpa)
    Bq, nh, T, hs = q.shape
    s = 1.0 / math.sqrt(hs)
    with torch.no_grad():
        qs = (_deq_through(QKVz, q) if remat == "quant" else q).float()
        ks = (_deq_through(QKVz, k) if remat == "quant" else k).float()
        vs = (_deq_through(QKVz, v) if vsrc == "quant" else v).float()
        dOf = dO.float()
        att = (qs @ ks.transpose(-2, -1)) * s
        if causal:
            mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), 1)
            att = att.masked_fill(mask, float("-inf"))
        P = F.softmax(att, dim=-1)
        Pu = _deq_through(Sz, P).float() if pquant else P
        dV = Pu.transpose(-2, -1) @ dOf
        dP = dOf @ vs.transpose(-2, -1)
        if center == "consistent":
            D = (P * dP).sum(-1, keepdim=True)
        elif center == "fwdO8":
            D = (dOf * _deq_through(Oz, O_fwd).float()).sum(-1, keepdim=True)
        elif center == "dose":

            alpha = float(os.environ["CADJ_DOSE_ALPHA"])
            src = os.environ["CADJ_DOSE_SRC"]
            if src not in ("fwdO8", "fwdO"): raise ValueError(f"CADJ_DOSE_SRC={src!r} not in {{fwdO8, fwdO}}")

            if alpha == 0.0:
                D = (P * dP).sum(-1, keepdim=True)
            else:
                O_def = _deq_through(Oz, O_fwd) if src == "fwdO8" else O_fwd
                D_def = (dOf * O_def.float()).sum(-1, keepdim=True)
                if alpha == 1.0:
                    D = D_def
                else:
                    D_con = (P * dP).sum(-1, keepdim=True)
                    D = D_con + alpha * (D_def - D_con)
        else:
            D = (dOf * O_fwd.float()).sum(-1, keepdim=True)
        dS = P * (dP - D)
        if diag is not None:
            diag["rowsum_raw"] = dS.sum(-1)

        if ds_repr == "bf16":
            dS = dS.to(torch.bfloat16).float()
        elif ds_repr == "fp8":
            dS = _fp8_tile_roundtrip(dS, mask if causal else None, tile=64)
        elif ds_repr == "fp8x":
            dS = _fp8x_roundtrip(dS, mask if causal else None, ds_spec, ds_gen)
        if diag is not None and ds_repr != "fp32":
            diag["rowsum_consumed_pre_closure"] = dS.sum(-1)
        if cast == "project_mean":
            assert causal, "the CHECK closure is written for the causal support (n_i = i + 1)"
            vis = (~mask).float().view(1, 1, T, T)
            n_i = vis.sum(-1, keepdim=True)
            dS = dS - (dS.sum(-1, keepdim=True) / n_i) * vis
            if diag is not None:
                diag["rowsum_consumed"] = dS.sum(-1)
                diag["rowsum_abs"] = dS.abs().sum(-1)
        if cast == "project":

            Z = P.sum(-1, keepdim=True)
            dS = dS - (dS.sum(-1, keepdim=True) / Z) * P
            if diag is not None:
                diag["rowsum_consumed"] = dS.sum(-1)
                diag["rowsum_abs"] = dS.abs().sum(-1)
        dQ = (dS @ ks) * s
        dK = (dS.transpose(-2, -1) @ qs) * s
    return dQ, dK, dV

class TEConsistentAdjoint(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, recipe):
        import transformer_engine.pytorch as te
        Bq, nh, T, hs = q.shape

        training_call = any(t.requires_grad for t in (q, k, v))
        with (torch.enable_grad() if training_call else torch.no_grad()):
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                y = dpa(q.detach().transpose(1, 2).contiguous(), k.detach().transpose(1, 2).contiguous(), v.detach().transpose(1, 2).contiguous())
            O = y.detach().view(Bq, T, nh, hs).transpose(1, 2)
        ctx.save_for_backward(q, k, v, O.contiguous())
        ctx.dpa = dpa
        return O.contiguous()

    @staticmethod
    def backward(ctx, dO):

        q, k, v, O_fwd = ctx.saved_tensors
        remat = os.environ.get("CADJ_REMAT", "quant")
        center = os.environ.get("CADJ_CENTER", "consistent")
        cast = os.environ.get("CADJ_CAST", "raw")
        ds_repr = os.environ.get("CADJ_DS", "fp32")
        ds_spec = ds_gen = None
        if ds_repr == "fp8x":
            ds_spec = parse_fp8x_spec(os.environ["CADJ_DS_SPEC"])
            ds_gen = _sr_generator(q.device) if ds_spec[2] == "sr" else None
        dQ, dK, dV = core_backward(q, k, v, dO, O_fwd, ctx.dpa, remat=remat, vsrc="quant", center=center, pquant=True, cast=cast, ds_repr=ds_repr,
                                   ds_spec=ds_spec, ds_gen=ds_gen)
        return dQ.to(q.dtype), dK.to(k.dtype), dV.to(v.dtype), None, None

if __name__ == "__main__":

    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as _R
    torch.manual_seed(0)
    dev = "cuda"
    B, nh, T, hs = 2, 3, 256, 128
    dpa = te.DotProductAttention(num_attention_heads=nh, kv_channels=hs, attn_mask_type="causal", qkv_format="bshd",
                                 attention_dropout=0.0).to(dev)
    rec = _R.DelayedScaling(fp8_format=_R.Format.HYBRID, amax_history_len=16, amax_compute_algo="max", fp8_dpa=True, fp8_mha=False)
    q, k, v = (torch.randn(B, nh, T, hs, device=dev).bfloat16() for _ in range(3))
    dO = torch.randn(B, nh, T, hs, device=dev).bfloat16()
    with te.fp8_autocast(enabled=True, fp8_recipe=rec):
        y = dpa(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
    O = y.view(B, T, nh, hs).transpose(1, 2).contiguous()
    for center in ("consistent", "fwdO8", "fwdO"):
        dr, dp = {}, {}
        gr = core_backward(q, k, v, dO, O, dpa, center=center, cast="raw", diag=dr)
        gp = core_backward(q, k, v, dO, O, dpa, center=center, cast="project_mean", diag=dp)

        gpr = core_backward(q, k, v, dO, O, dpa, center=center, cast="project")
        gco = core_backward(q, k, v, dO, O, dpa, center="consistent", cast="raw")
        _rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))
        print(f"  CHECK project vs consistent/raw: rel dQ {_rel(gpr[0], gco[0]):.2e} dK {_rel(gpr[1], gco[1]):.2e} (center={center})")
        assert _rel(gpr[0], gco[0]) < 1e-4 and _rel(gpr[1], gco[1]) < 1e-4, "CHECK project does not restore the consistent adjoint"
        gr2 = core_backward(q, k, v, dO, O, dpa, center=center)
        assert all(torch.equal(a, b) for a, b in zip(gr, gr2)), f"(a) raw not bitwise the default path under {center}"
        floor = (T * torch.finfo(torch.float32).eps * dp["rowsum_abs"]).max().item()
        got = dp["rowsum_consumed"].abs().max().item()
        assert got <= 4 * floor, f"(b) closure did not conserve the row under {center}: {got:.3e} > 4x floor {floor:.3e}"
        raw_rs = dr["rowsum_raw"].abs().max().item()
        dq_move = (gp[0] - gr[0]).norm().item() / gr[0].norm().item()
        print(f"{center:10s} raw max|rowsum| {raw_rs:.3e}  closed {got:.3e} (floor {floor:.3e})  rel |dQ_closed - dQ_raw| {dq_move:.3e}")
        if center == "consistent":
            assert dq_move < 1e-4, f"(c) closure NOT inert under consistent D ({dq_move:.3e})"
        else:
            assert raw_rs > 4 * floor, f"(b) no violation to remove under {center}? raw {raw_rs:.3e} vs floor {floor:.3e}"
            assert dq_move > 1e-6, f"(d) closure moved nothing under {center}"

    dd = {}
    g32 = core_backward(q, k, v, dO, O, dpa, center="consistent", cast="raw", ds_repr="fp32", diag=dd)
    g00 = core_backward(q, k, v, dO, O, dpa, center="consistent", cast="raw")
    assert all(torch.equal(a, b) for a, b in zip(g32, g00)), "(e) ds_repr=fp32 is not bitwise the default path"
    for rep in ("bf16", "fp8"):
        dr_, dp_ = {}, {}
        gr_ = core_backward(q, k, v, dO, O, dpa, center="consistent", cast="raw", ds_repr=rep, diag=dr_)
        gp_ = core_backward(q, k, v, dO, O, dpa, center="consistent", cast="project_mean", ds_repr=rep, diag=dp_)
        pre = dr_["rowsum_consumed_pre_closure"].abs().max().item()
        floor_ = (T * torch.finfo(torch.float32).eps * dp_["rowsum_abs"]).max().item()
        post = dp_["rowsum_consumed"].abs().max().item()
        assert pre > 4 * floor_, f"(e) {rep}: no cast term to close? pre {pre:.3e} vs floor {floor_:.3e}"
        assert post <= 4 * floor_, f"(e) {rep}: closure did not conserve the consumed row ({post:.3e} > 4x floor {floor_:.3e})"
        mv = (gr_[0] - g00[0]).norm().item() / g00[0].norm().item()
        print(f"  CHECK CADJ_DS={rep}: consumed max|rowsum| {pre:.3e} -> closed {post:.3e} (floor {floor_:.3e}); rel |dQ_{rep} - dQ_fp32| {mv:.3e}")
        assert 1e-6 < mv < 0.25, f"(e) {rep}: implausible consumed-representation effect on dQ ({mv:.3e})"
    xs = torch.randn(1, 1, T, T, device=dev)
    msk = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), 1)
    xs[..., 64:128, 0:64] *= 1e-43
    xs[..., 0:64, 0:64] = xs[..., 0:64, 0:64] * 0 + 300.0
    r8 = _fp8_tile_roundtrip(xs, msk, tile=64)
    assert bool(torch.isfinite(r8).all()), "(e) fp8 round trip produced a non-finite value (tiny-tile or saturation case)"
    assert bool((r8[..., msk] == 0).all()), "(e) fp8 round trip leaked into masked entries"
    err8 = float(((r8 - xs * (~msk).float())[..., ~msk]).abs().max() / xs[..., ~msk].abs().max())
    assert err8 < 2 ** -3, f"(e) fp8 tile round trip error too large ({err8:.3e})"
    print(f"  CHECK fp8 tile round trip: max rel err {err8:.3e}, masked entries exactly zero")

    for cast_ in ("raw", "project_mean"):
        a8 = core_backward(q, k, v, dO, O, dpa, center="consistent", cast=cast_, ds_repr="fp8")
        ax = core_backward(q, k, v, dO, O, dpa, center="consistent", cast=cast_, ds_repr="fp8x", ds_spec=parse_fp8x_spec("e4m3_t64_rtn_f20"))
        assert all(torch.equal(a_, b_) for a_, b_ in zip(a8, ax)), f"(f1) fp8x e4m3_t64_rtn_f20 is not bitwise ds_repr=fp8 ({cast_})"
    c24 = 2.0 ** -24
    dOs = (dO.float() * c24).to(dO.dtype)
    xs2 = (torch.randn(1, 2, T, T, device=dev) * torch.pow(10.0, -8 * torch.rand(1, 2, T, T, device=dev))).masked_fill(msk, 0.0)
    fl20 = _fp8x_roundtrip(xs2 * c24, msk, ("e4m3", 64, "rtn", "f20")); flnf = _fp8x_roundtrip(xs2 * c24, msk, ("e4m3", 64, "rtn", "nf"))
    nz2 = (xs2 != 0) & ~msk
    z20 = float(((fl20 == 0) & nz2).sum() / nz2.sum()); znf = float(((flnf == 0) & nz2).sum() / nz2.sum())
    assert z20 > znf, f"(f2) f20 should flush more than nf at 2^-24 scale ({z20:.3f} vs {znf:.3f})"
    assert torch.equal(_fp8x_roundtrip(xs2, msk, ("e4m3", 64, "rtn", "nf")) * c24, flnf), "(f2) nf is not scale-equivariant"
    print(f"  CHECK f2: flushed at 2^-24 scale: f20 {z20:.3f} vs nf {znf:.3f}")
    for spec_ in ("e4m3_t8_rtn_nf", "e4m3_t16_sr_nf", "e4m3_t8_sr_nf", "e5m2_t8_rtn_nf", "e4m3_row_rtn_nf"):
        sp_ = parse_fp8x_spec(spec_)
        g1 = torch.Generator(device=dev).manual_seed(5) if sp_[2] == "sr" else None
        g2 = torch.Generator(device=dev).manual_seed(5) if sp_[2] == "sr" else None
        dr_, dp_ = {}, {}
        core_backward(q, k, v, dOs, O, dpa, center="consistent", cast="raw", ds_repr="fp8x", ds_spec=sp_, ds_gen=g1, diag=dr_)
        core_backward(q, k, v, dOs, O, dpa, center="consistent", cast="project_mean", ds_repr="fp8x", ds_spec=sp_, ds_gen=g2, diag=dp_)
        pre = dr_["rowsum_consumed_pre_closure"].abs().max().item()
        floor_ = (T * torch.finfo(torch.float32).eps * dp_["rowsum_abs"]).max().item()
        post = dp_["rowsum_consumed"].abs().max().item()
        assert pre > 4 * floor_ and post <= 4 * floor_, f"(f3) {spec_}: pre {pre:.3e} post {post:.3e} floor {floor_:.3e}"
        print(f"  CHECK f3 {spec_}: consumed max|rowsum| {pre:.3e} -> closed {post:.3e} (floor {floor_:.3e})")
    os.environ["CADJ_SR_SEED"] = "7"
    _SR_CALLS[0] = 0; ga = _sr_generator(dev); gb = _sr_generator(dev)
    _SR_CALLS[0] = 0; gc = _sr_generator(dev)
    ra = _fp8x_roundtrip(xs2, msk, ("e4m3", 16, "sr", "nf"), ga); rb = _fp8x_roundtrip(xs2, msk, ("e4m3", 16, "sr", "nf"), gb)
    rc = _fp8x_roundtrip(xs2, msk, ("e4m3", 16, "sr", "nf"), gc)
    assert torch.equal(ra, rc) and not torch.equal(ra, rb), "(f4) SR stream not reproducible per counter / not distinct across counters"
    for bad in ("e4m3_t16_rtn", "e4m3_t16_xx_nf", "e6m1_t16_rtn_nf"):
        try:
            parse_fp8x_spec(bad); raise AssertionError(f"(f5) accepted {bad}")
        except ValueError:
            pass

    Qd = _deq_through(_quantizers(dpa)[0], q).float(); Kd = _deq_through(_quantizers(dpa)[0], k).float()
    att6 = ((Qd @ Kd.transpose(-2, -1)) / math.sqrt(hs)).masked_fill(msk, float("-inf"))
    P6 = F.softmax(att6, dim=-1)
    for spec_ in ("e4m3_t8_rtn_nf", "e4m3_t8_sr_nf"):
        sp_ = parse_fp8x_spec(spec_)
        mk = (lambda: torch.Generator(device=dev).manual_seed(11)) if sp_[2] == "sr" else (lambda: None)
        dr_, dp_ = {}, {}
        g_raw = core_backward(q, k, v, dOs, O, dpa, center="fwdO8", cast="raw", ds_repr="fp8x", ds_spec=sp_, ds_gen=mk(), diag=dr_)
        g_prj = core_backward(q, k, v, dOs, O, dpa, center="fwdO8", cast="project", ds_repr="fp8x", ds_spec=sp_, ds_gen=mk(), diag=dp_)
        c6 = (dr_["rowsum_consumed_pre_closure"] / P6.sum(-1)).unsqueeze(-1)
        cP = (c6 * P6).double()
        s6 = 1.0 / math.sqrt(hs)
        dq_pred = g_raw[0].double() - s6 * (cP @ Kd.double())
        dk_pred = g_raw[1].double() - s6 * (cP.transpose(-2, -1) @ Qd.double())
        eq = float((g_prj[0].double() - dq_pred).norm() / g_prj[0].double().norm())
        ek = float((g_prj[1].double() - dk_pred).norm() / g_prj[1].double().norm())
        floor_ = (T * torch.finfo(torch.float32).eps * dp_["rowsum_abs"]).max().item()
        post = dp_["rowsum_consumed"].abs().max().item()
        pre = dr_["rowsum_consumed_pre_closure"].abs().max().item()
        print(f"  CHECK f6 fwdO8 {spec_} project: rel err vs R_P identity dQ {eq:.2e} dK {ek:.2e}; consumed max|rowsum| {pre:.3e} -> {post:.3e} (floor {floor_:.3e})")
        assert eq < 1e-4 and ek < 1e-4, f"(f6) {spec_}: project after consumption does not match the R_P identity ({eq:.2e}, {ek:.2e})"
        assert pre > 4 * floor_ and post <= 4 * floor_, f"(f6) {spec_}: rows not closed by project ({pre:.3e} -> {post:.3e}, floor {floor_:.3e})"
    os.environ["CADJ_SR_SEED"] = "3"
    _SR_CALLS[0] = 0; os.environ["RANK"] = "1"; gr1 = _sr_generator(dev); os.environ["RANK"] = "0"
    _SR_CALLS[0] = 7919; gr0 = _sr_generator(dev)
    assert not torch.equal(torch.rand(8, generator=gr1, device=dev), torch.rand(8, generator=gr0, device=dev)), "(f6) SR seed fields collide"
    print("CHECK fp8x smoke (f1-f6): OK")
    print("CHECK attention_teconsistent smoke: OK")
