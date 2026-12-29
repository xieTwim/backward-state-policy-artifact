import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def _e4m3_rtn(x, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SUB: tl.constexpr):

    xs = tl.reshape(x, (BLOCK_M // SUB, SUB, BLOCK_N // SUB, SUB))
    a = tl.max(tl.max(tl.abs(xs), axis=3), axis=1)
    scale = tl.where(a > 0, a / 448.0, 1.0)
    sc = tl.reshape(tl.broadcast_to(scale[:, None, :, None], (BLOCK_M // SUB, SUB, BLOCK_N // SUB, SUB)), (BLOCK_M, BLOCK_N))
    y = x / sc
    ay = tl.abs(y)
    e = libdevice.floor(libdevice.log2(tl.maximum(ay, 1e-30)))
    e = tl.maximum(e, -6.0)
    delta = libdevice.ldexp(tl.full(ay.shape, 1.0, tl.float32), (e - 3.0).to(tl.int32))
    qv = tl.minimum(libdevice.nearbyint(ay / delta) * delta, 448.0)
    return tl.where(y < 0, -qv, qv) * sc

@triton.jit
def _pre_kernel(Q, K, V, DO, LSE, DOUT, ZOUT,
                stride_qz, stride_qh, stride_qm, stride_qd,
                stride_kz, stride_kh, stride_kn, stride_kd,
                stride_lz, stride_lh, stride_lm,
                H, N_CTX, sm_scale,
                HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    off_zh = tl.program_id(1)
    off_z = off_zh // H
    off_h = off_zh % H
    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_kz + off_h * stride_kh
    do_base = DO + off_z * stride_qz + off_h * stride_qh
    l_base = LSE + off_z * stride_lz + off_h * stride_lh
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < N_CTX
    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0).to(tl.float32)
    lse = tl.load(l_base + offs_m * stride_lm, mask=m_mask, other=float("inf"))
    dsum = tl.zeros([BLOCK_M], dtype=tl.float32)
    zsum = tl.zeros([BLOCK_M], dtype=tl.float32)
    hi = (start_m + 1) * BLOCK_M
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N_CTX
        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0).to(tl.float32)
        p = tl.exp(tl.dot(q, tl.trans(k)) * sm_scale - lse[:, None])
        causal = offs_m[:, None] >= offs_n[None, :]
        p = tl.where(causal & m_mask[:, None] & n_mask[None, :], p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        dsum += tl.sum(p * dp, 1)
        zsum += tl.sum(p, 1)
    tl.store(DOUT + off_zh * N_CTX + offs_m, dsum, mask=m_mask)
    tl.store(ZOUT + off_zh * N_CTX + offs_m, zsum, mask=m_mask)

@triton.jit
def _dq_kernel(Q, K, V, DO, D, LSE, DQ, TAU, PK,
               stride_qz, stride_qh, stride_qm, stride_qd,
               stride_kz, stride_kh, stride_kn, stride_kd,
               stride_lz, stride_lh, stride_lm,
               H, N_CTX, sm_scale,
               HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SUB: tl.constexpr,
               QUANT: tl.constexpr, WANT_PK: tl.constexpr):
    start_m = tl.program_id(0)
    off_zh = tl.program_id(1)
    off_z = off_zh // H
    off_h = off_zh % H
    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_kz + off_h * stride_kh
    do_base = DO + off_z * stride_qz + off_h * stride_qh
    dq_base = DQ + off_z * stride_qz + off_h * stride_qh
    pk_base = PK + off_z * stride_qz + off_h * stride_qh
    l_base = LSE + off_z * stride_lz + off_h * stride_lh
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < N_CTX
    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0).to(tl.float32)
    Di = tl.load(D + off_zh * N_CTX + offs_m, mask=m_mask, other=0.0)
    lse = tl.load(l_base + offs_m * stride_lm, mask=m_mask, other=float("inf"))
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    pk = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    tau = tl.zeros([BLOCK_M], dtype=tl.float32)
    hi = (start_m + 1) * BLOCK_M
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N_CTX
        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0).to(tl.float32)
        p = tl.exp(tl.dot(q, tl.trans(k)) * sm_scale - lse[:, None])
        causal = offs_m[:, None] >= offs_n[None, :]
        p = tl.where(causal & m_mask[:, None] & n_mask[None, :], p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - Di[:, None])
        if QUANT:
            ds = _e4m3_rtn(ds, BLOCK_M, BLOCK_N, SUB)
        dq += tl.dot(ds, k)
        tau += tl.sum(ds, 1)
        if WANT_PK:
            pk += tl.dot(p, k)
    tl.store(dq_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, dq * sm_scale, mask=m_mask[:, None])
    tl.store(TAU + off_zh * N_CTX + offs_m, tau, mask=m_mask)
    if WANT_PK:
        tl.store(pk_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, pk, mask=m_mask[:, None])

@triton.jit
def _dkdv_kernel(Q, K, V, DO, D, LSE, DK, DV, C, DKC,
                 stride_qz, stride_qh, stride_qm, stride_qd,
                 stride_kz, stride_kh, stride_kn, stride_kd,
                 stride_lz, stride_lh, stride_lm,
                 H, N_CTX, sm_scale,
                 HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SUB: tl.constexpr,
                 QUANT: tl.constexpr, WANT_RP: tl.constexpr):
    start_n = tl.program_id(0)
    off_zh = tl.program_id(1)
    off_z = off_zh // H
    off_h = off_zh % H
    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_kz + off_h * stride_kh
    do_base = DO + off_z * stride_qz + off_h * stride_qh
    dk_base = DK + off_z * stride_kz + off_h * stride_kh
    dv_base = DV + off_z * stride_kz + off_h * stride_kh
    dkc_base = DKC + off_z * stride_kz + off_h * stride_kh
    l_base = LSE + off_z * stride_lz + off_h * stride_lh
    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    n_mask = offs_n < N_CTX
    k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0).to(tl.float32)
    v = tl.load(v_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0).to(tl.float32)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dkc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    lo = (start_n * BLOCK_N // BLOCK_M) * BLOCK_M
    for start_m in range(lo, N_CTX, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        m_mask = offs_m < N_CTX
        q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0).to(tl.float32)
        Di = tl.load(D + off_zh * N_CTX + offs_m, mask=m_mask, other=0.0)
        lse = tl.load(l_base + offs_m * stride_lm, mask=m_mask, other=float("inf"))
        p = tl.exp(tl.dot(q, tl.trans(k)) * sm_scale - lse[:, None])
        causal = offs_m[:, None] >= offs_n[None, :]
        p = tl.where(causal & m_mask[:, None] & n_mask[None, :], p, 0.0)
        dv += tl.dot(tl.trans(p), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - Di[:, None])
        if QUANT:
            ds = _e4m3_rtn(ds, BLOCK_M, BLOCK_N, SUB)
        dk += tl.dot(tl.trans(ds), q)
        if WANT_RP:
            ci = tl.load(C + off_zh * N_CTX + offs_m, mask=m_mask, other=0.0)
            dkc += tl.dot(tl.trans(p * ci[:, None]), q)
    tl.store(dk_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, dk * sm_scale, mask=n_mask[:, None])
    tl.store(dv_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, dv, mask=n_mask[:, None])
    if WANT_RP:
        tl.store(dkc_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, dkc * sm_scale, mask=n_mask[:, None])

def fp8_backward(q, k, v, do, lse, o=None, mult="consistent", rep="e4m3", fix="closure", BLOCK=64, SUB=8, diag=None):

    assert mult in ("stored", "consistent") and rep in ("fp32", "e4m3") and fix in ("none", "closure", "rp")
    assert BLOCK % SUB == 0
    Z, H, N, Dh = q.shape
    Hkv = k.shape[1]
    g = H // Hkv
    s = 1.0 / math.sqrt(Dh)
    kx = k.repeat_interleave(g, dim=1) if g > 1 else k
    vx = v.repeat_interleave(g, dim=1) if g > 1 else v
    q, kx, vx, do = (t.contiguous() for t in (q, kx, vx, do))
    lse = lse.contiguous().float()
    dev = q.device
    grid = (triton.cdiv(N, BLOCK), Z * H)
    common = dict(HEAD_DIM=Dh, BLOCK_M=BLOCK, BLOCK_N=BLOCK, num_warps=8, num_stages=2)
    strides = (q.stride(0), q.stride(1), q.stride(2), q.stride(3), kx.stride(0), kx.stride(1), kx.stride(2), kx.stride(3),
               lse.stride(0), lse.stride(1), lse.stride(2))
    Zrow = torch.ones((Z, H, N), device=dev, dtype=torch.float32)
    if mult == "consistent":
        D = torch.empty((Z, H, N), device=dev, dtype=torch.float32)
        _pre_kernel[grid](q, kx, vx, do, lse, D, Zrow, *strides, H, N, s, **common)
    else:
        D = (do.float() * o.float()).sum(-1).contiguous()
    dq = torch.empty(q.shape, device=dev, dtype=torch.float32)
    tau = torch.empty((Z, H, N), device=dev, dtype=torch.float32)
    pk = torch.empty(q.shape, device=dev, dtype=torch.float32) if fix == "rp" else dq
    quant = 1 if rep == "e4m3" else 0
    _dq_kernel[grid](q, kx, vx, do, D, lse, dq, tau, pk, *strides, H, N, s, SUB=SUB, QUANT=quant,
                     WANT_PK=1 if fix == "rp" else 0, **common)
    dk = torch.empty(kx.shape, device=dev, dtype=torch.float32)
    dv = torch.empty(vx.shape, device=dev, dtype=torch.float32)
    if fix == "rp":
        if mult != "consistent":
            Dtmp = torch.empty((Z, H, N), device=dev, dtype=torch.float32)
            _pre_kernel[grid](q, kx, vx, do, lse, Dtmp, Zrow, *strides, H, N, s, **common)
        cvec = (tau / Zrow).contiguous()
        dkc = torch.empty(kx.shape, device=dev, dtype=torch.float32)
    else:
        cvec, dkc = tau, dk
    _dkdv_kernel[grid](q, kx, vx, do, D, lse, dk, dv, cvec, dkc, *strides, H, N, s, SUB=SUB, QUANT=quant,
                       WANT_RP=1 if fix == "rp" else 0, **common)
    if fix == "closure":
        kidx = torch.arange(1, N + 1, device=dev, dtype=torch.float32)
        c = (tau / kidx).unsqueeze(-1)
        pre = torch.cumsum(kx.float(), dim=-2)
        dq = dq - s * c * pre
        suf = torch.flip(torch.cumsum(torch.flip(c * q.float(), dims=[-2]), dim=-2), dims=[-2])
        dk = dk - s * suf
    elif fix == "rp":
        dq = dq - s * cvec.unsqueeze(-1) * pk
        dk = dk - dkc
    if diag is not None:
        diag.update(tau=tau, D=D, Z=Zrow)
    if g > 1:
        dk = dk.view(Z, Hkv, g, N, Dh).sum(2)
        dv = dv.view(Z, Hkv, g, N, Dh).sum(2)
    return dq, dk, dv

def dense_reference(q, k, v, do, o=None, mult="consistent", rep="e4m3", fix="closure", SUB=8):

    import attention_teconsistent as ATC
    Z, H, N, Dh = q.shape
    g = H // k.shape[1]
    s = 1.0 / math.sqrt(Dh)
    Q, K, V, dO = q.float(), k.float().repeat_interleave(g, 1), v.float().repeat_interleave(g, 1), do.float()
    mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), 1)
    P = F.softmax(((Q @ K.transpose(-2, -1)) * s).masked_fill(mask, float("-inf")), -1)
    dP = dO @ V.transpose(-2, -1)
    D = (P * dP).sum(-1, keepdim=True) if mult == "consistent" else (dO * o.float()).sum(-1, keepdim=True)
    dS = P * (dP - D)
    if rep == "e4m3":
        dS = ATC._fp8x_roundtrip(dS, mask, ("e4m3", SUB, "rtn", "nf"))
    tau = dS.sum(-1)
    if fix == "closure":
        vis = (~mask).float().view(1, 1, N, N)
        dS = dS - (tau.unsqueeze(-1) / vis.sum(-1, keepdim=True)) * vis
    elif fix == "rp":
        dS = dS - (tau / P.sum(-1)).unsqueeze(-1) * P
    dQ = (dS @ K) * s
    dK = (dS.transpose(-2, -1) @ Q) * s
    dV = P.transpose(-2, -1) @ dO
    dK = dK.view(Z, H // g, g, N, Dh).sum(2)
    dV = dV.view(Z, H // g, g, N, Dh).sum(2)
    return dQ, dK, dV, tau

if __name__ == "__main__":
    import json, statistics, sys, time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    torch.manual_seed(0)
    dev = "cuda"
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))
    Z, H, Hkv, N, Dh = 2, 4, 2, 512, 128
    q = torch.randn(Z, H, N, Dh, device=dev, dtype=torch.bfloat16) * 2
    k = torch.randn(Z, Hkv, N, Dh, device=dev, dtype=torch.bfloat16) * 2
    v = torch.randn(Z, Hkv, N, Dh, device=dev, dtype=torch.bfloat16)
    do = (torch.randn(Z, H, N, Dh, device=dev) * 1e-3).bfloat16()
    kx, vx = k.repeat_interleave(H // Hkv, 1), v.repeat_interleave(H // Hkv, 1)
    o, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, kx, vx, 0.0, True, False)[:2]
    out = {}

    for mult in ("consistent", "stored"):
        for rep in ("fp32", "e4m3"):
            for fix in ("none", "closure", "rp"):
                dg = {}
                a = fp8_backward(q, k, v, do, lse, o=o, mult=mult, rep=rep, fix=fix, diag=dg)
                b = dense_reference(q, k, v, do, o=o, mult=mult, rep=rep, fix=fix)
                r = {"dq": rel(a[0], b[0]), "dk": rel(a[1], b[1]), "dv": rel(a[2], b[2]), "tau": rel(dg["tau"], b[3])}
                out[f"{mult}/{rep}/{fix}"] = r
                print(mult, rep, fix, {x: "%.2e" % y for x, y in r.items()}, flush=True)

    a_rp = fp8_backward(q, k, v, do, lse, o=o, mult="stored", rep="fp32", fix="rp")
    a_c = fp8_backward(q, k, v, do, lse, o=o, mult="consistent", rep="fp32", fix="none")
    out["rp_restores_consistent"] = {"dq": rel(a_rp[0], a_c[0]), "dk": rel(a_rp[1], a_c[1])}
    print("R_P(stored, fp32) vs consistent:", out["rp_restores_consistent"], flush=True)

    bad = {kk: vv for kk, vv in out.items() if kk.count("/") == 2 and
           max(x for n_, x in vv.items() if n_ != "tau" or not kk.startswith("consistent/fp32")) > 2e-3}
    assert not bad, f"kernel vs dense reference mismatch: {bad}"
    assert max(out["rp_restores_consistent"].values()) < 2e-3

    def bench(fn, it=5):
        fn(); torch.cuda.synchronize(); ts = []
        for _ in range(it):
            torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(ts)
    N = 4096
    q = torch.randn(1, 8, N, Dh, device=dev, dtype=torch.bfloat16); k = torch.randn(1, 4, N, Dh, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 4, N, Dh, device=dev, dtype=torch.bfloat16); do = (torch.randn(1, 8, N, Dh, device=dev) * 1e-3).bfloat16()
    kx, vx = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
    o, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, kx, vx, 0.0, True, False)[:2]
    tim = {}
    for cell in [("stored", "fp32", "none"), ("consistent", "fp32", "none"), ("consistent", "e4m3", "none"), ("consistent", "e4m3", "closure"),
                 ("stored", "e4m3", "rp")]:
        tim["/".join(cell)] = bench(lambda: fp8_backward(q, k, v, do, lse, o=o, mult=cell[0], rep=cell[1], fix=cell[2]))
    from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_backward
    qq, kk_, vv = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    oo, ll, _, rng = _flash_attn_forward(qq, kk_, vv, 0.0, 1 / math.sqrt(Dh), True, -1, -1, 0.0, None, False)
    dd = do.transpose(1, 2).contiguous()
    gq, gk, gv = torch.empty_like(qq), torch.empty_like(kk_), torch.empty_like(vv)
    tim["fa2_bwd"] = bench(lambda: _flash_attn_backward(dd, qq, kk_, vv, oo, ll, gq, gk, gv, 0.0, 1 / math.sqrt(Dh), True, -1, -1, 0.0, None, False, rng))
    tim["fa2_fwd"] = bench(lambda: _flash_attn_forward(qq, kk_, vv, 0.0, 1 / math.sqrt(Dh), True, -1, -1, 0.0, None, False))
    out["ms_N4096"] = tim
    print(json.dumps(tim), flush=True)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("attention_triton_fp8 self-test: OK", flush=True)
