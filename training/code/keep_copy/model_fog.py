import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer_engine.pytorch as te

_HERE = os.path.dirname(os.path.abspath(__file__))

@dataclass
class FogConfig:
    vocab_size: int = 131072
    n_layer: int = 16
    n_embd: int = 1024
    n_head: int = 8
    n_kv_head: int = 4
    ffn_hidden: int = 4096
    block_size: int = 4096
    rope_theta: float = 500000.0
    rope_scaling: bool = True
    norm_eps: float = 1e-5
    init_std: float = 0.02
    tie_embeddings: bool = True
    attn: str = "te"

def _llama3_scale_inv_freq(freqs, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192):

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    wavelen = 2 * math.pi / freqs
    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, freqs / factor, freqs)
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium, smoothed, inv_freq_llama)

def rope_cache(cfg, device):
    hd = cfg.n_embd // cfg.n_head
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))
    if cfg.rope_scaling:
        inv_freq = _llama3_scale_inv_freq(inv_freq)
    t = torch.arange(cfg.block_size, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def apply_rope(x, cos, sin):

    T = x.shape[1]
    c = cos[:T].view(1, T, 1, -1)
    s = sin[:T].view(1, T, 1, -1)
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return (xf * c + rot * s).to(x.dtype)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        return (y * self.weight.float()).to(dt)

def _fp8_live_qkv_scale(dpa):

    from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
    qz = dpa.quantizers["scaling_fwd"][_u.META_QKV]
    return qz.scale.detach().clone(), qz.dtype

def _deq_with_scale(x, scale, fp8_dtype):

    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    qz = Float8Quantizer(scale=scale, amax=torch.zeros(1, device=x.device, dtype=torch.float32), fp8_dtype=fp8_dtype)
    x8 = qz(x.contiguous())
    return x8.dequantize()

class TEConsFA2(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, scale_softmax, operands):
        B, T, H, hd = q.shape
        training_call = any(t.requires_grad for t in (q, k, v))
        with (torch.enable_grad() if training_call else torch.no_grad()):
            y = dpa(q.detach(), k.detach(), v.detach())
        y = y.detach().view(B, T, H, hd)
        if operands == "quant":
            scale, dt = _fp8_live_qkv_scale(dpa)
            qs, ks, vs = (_deq_with_scale(t, scale, dt).to(torch.bfloat16) for t in (q, k, v))
        else:
            qs, ks, vs = q.detach(), k.detach(), v.detach()
        ctx.save_for_backward(qs, ks, vs)
        ctx.scale_softmax = scale_softmax
        return y

    @staticmethod
    def backward(ctx, dy):
        from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_backward
        qs, ks, vs = ctx.saved_tensors
        s = ctx.scale_softmax
        with torch.no_grad():
            out, lse, _, rng = _flash_attn_forward(qs, ks, vs, 0.0, s, True, -1, -1, 0.0, None, False)
            dq, dk, dv = torch.empty_like(qs), torch.empty_like(ks), torch.empty_like(vs)
            _flash_attn_backward(dy.to(torch.bfloat16).contiguous(), qs, ks, vs, out, lse, dq, dk, dv,
                                 0.0, s, True, -1, -1, 0.0, None, False, rng)
        return dq, dk, dv, None, None, None

class TEDense(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, scale_softmax):
        B, T, H, hd = q.shape
        training_call = any(t.requires_grad for t in (q, k, v))
        with (torch.enable_grad() if training_call else torch.no_grad()):
            y = dpa(q.detach(), k.detach(), v.detach())
        y = y.detach().view(B, T, H, hd)
        scale, dt = _fp8_live_qkv_scale(dpa)
        qs, ks, vs = (_deq_with_scale(t, scale, dt).float() for t in (q, k, v))
        ctx.save_for_backward(qs, ks, vs)
        ctx.dpa, ctx.s = dpa, scale_softmax
        return y

    @staticmethod
    def backward(ctx, dy):
        qs, ks, vs = ctx.saved_tensors
        B, T, H, hd = qs.shape
        g = H // ks.shape[2]
        with torch.no_grad():
            Q = qs.transpose(1, 2)
            K = ks.transpose(1, 2).repeat_interleave(g, dim=1)
            V = vs.transpose(1, 2).repeat_interleave(g, dim=1)
            dO = dy.float().transpose(1, 2)
            mask = torch.triu(torch.ones(T, T, device=Q.device, dtype=torch.bool), 1)
            att = ((Q @ K.transpose(-2, -1)) * ctx.s).masked_fill(mask, float("-inf"))
            P = F.softmax(att, dim=-1)
            del att
            from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
            Sz = ctx.dpa.quantizers["scaling_fwd"][_u.META_S]
            P8 = Sz(P.contiguous()).dequantize().float()
            dV = P8.transpose(-2, -1) @ dO
            del P8
            dP = dO @ V.transpose(-2, -1)
            D = (P * dP).sum(-1, keepdim=True)
            dS = P * (dP - D)
            del dP, P
            dQ = (dS @ K) * ctx.s
            dK = (dS.transpose(-2, -1) @ Q) * ctx.s
            del dS
            dK = dK.view(B, H // g, g, T, hd).sum(2)
            dV = dV.view(B, H // g, g, T, hd).sum(2)
        return (dQ.transpose(1, 2).to(torch.bfloat16), dK.transpose(1, 2).to(torch.bfloat16),
                dV.transpose(1, 2).to(torch.bfloat16), None, None)

class TEDenseX(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, scale_softmax):
        from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
        B, T, H, hd = q.shape
        training_call = any(t.requires_grad for t in (q, k, v))
        with (torch.enable_grad() if training_call else torch.no_grad()):
            y = dpa(q.detach(), k.detach(), v.detach())
        y = y.detach().view(B, T, H, hd)
        fw = dpa.quantizers["scaling_fwd"]
        sq, dq_ = fw[_u.META_QKV].scale.detach().clone(), fw[_u.META_QKV].dtype
        qs, ks, vs = (_deq_with_scale(t, sq, dq_).float() for t in (q, k, v))
        center = os.environ["DX_CENTER"]
        if center == "fwdO8":
            so, do_ = fw[_u.META_O].scale.detach().clone(), fw[_u.META_O].dtype
            O_used = _deq_with_scale(y, so, do_).float()
        elif center == "fwdO":
            O_used = y.float()
        elif center == "consistent":
            O_used = torch.empty(0, device=y.device)
        else:
            raise ValueError(f"DX_CENTER={center!r}")
        ss, ds_ = fw[_u.META_S].scale.detach().clone(), fw[_u.META_S].dtype
        ctx.save_for_backward(qs, ks, vs, O_used)
        ctx.s, ctx.center, ctx.ss, ctx.ds_ = scale_softmax, center, ss, ds_
        ctx.layer_key = id(dpa)
        return y

    @staticmethod
    def backward(ctx, dy):
        import attention_teconsistent as ATC
        qs, ks, vs, O_used = ctx.saved_tensors
        B, T, H, hd = qs.shape
        g = H // ks.shape[2]
        rep = os.environ["DX_DS"]; cast = os.environ["DX_CAST"]
        assert rep in ("fp32", "fp8x", "tds") and cast in ("raw", "project_mean", "project"), (rep, cast)
        spec = ATC.parse_fp8x_spec(os.environ["DX_DS_SPEC"]) if rep == "fp8x" else None
        if rep == "tds":
            hist = _TDS_HIST.setdefault(ctx.layer_key, [])
            tds_scale = (57344.0 / max(hist)) if (hist and max(hist) > 0) else 1.0
            tds_amax = 0.0
        dQ = torch.empty(B, T, H, hd, device=qs.device); dK = torch.empty(B, T, H // g, hd, device=qs.device)
        dV = torch.empty_like(dK)
        mask = torch.triu(torch.ones(T, T, device=qs.device, dtype=torch.bool), 1)
        vis = (~mask).float().view(1, 1, T, T)
        n_i = vis.sum(-1, keepdim=True)
        with torch.no_grad():
            for b in range(B):
                Q = qs[b:b + 1].transpose(1, 2)
                K = ks[b:b + 1].transpose(1, 2).repeat_interleave(g, dim=1)
                V = vs[b:b + 1].transpose(1, 2).repeat_interleave(g, dim=1)
                dO = dy[b:b + 1].float().transpose(1, 2)
                P = F.softmax(((Q @ K.transpose(-2, -1)) * ctx.s).masked_fill(mask, float("-inf")), dim=-1)
                P8 = _deq_with_scale(P.contiguous(), ctx.ss, ctx.ds_).float()
                dVb = P8.transpose(-2, -1) @ dO
                del P8
                dP = dO @ V.transpose(-2, -1)
                if ctx.center == "consistent":
                    D = (P * dP).sum(-1, keepdim=True)
                else:
                    D = (dO * O_used[b:b + 1].transpose(1, 2)).sum(-1, keepdim=True)
                dS = P * (dP - D)
                del dP
                if rep == "fp8x":
                    gen = ATC._sr_generator(qs.device) if spec[2] == "sr" else None
                    dS = ATC._fp8x_roundtrip(dS, mask, spec, gen)
                elif rep == "tds":
                    tds_amax = max(tds_amax, float(dS.abs().max()))
                    dS = (dS * tds_scale).clamp(-57344.0, 57344.0).to(torch.float8_e5m2).float() / tds_scale
                if cast == "project_mean":
                    dS = dS - (dS.sum(-1, keepdim=True) / n_i) * vis
                elif cast == "project":
                    dS = dS - (dS.sum(-1, keepdim=True) / P.sum(-1, keepdim=True)) * P
                del P
                dQb = (dS @ K) * ctx.s
                dKb = (dS.transpose(-2, -1) @ Q) * ctx.s
                del dS
                dQ[b] = dQb[0].transpose(0, 1)
                dK[b] = dKb.view(1, H // g, g, T, hd).sum(2)[0].transpose(0, 1)
                dV[b] = dVb.view(1, H // g, g, T, hd).sum(2)[0].transpose(0, 1)
        if rep == "tds":
            hist.append(tds_amax)
            del hist[:-int(os.environ.get("DX_TDS_HIST", "1024"))]
        return dQ.to(torch.bfloat16), dK.to(torch.bfloat16), dV.to(torch.bfloat16), None, None

_TDS_HIST = {}

_NAT_HIST = {}
_NAT_RAND_CALLS = [0]

def _nat_gen(device):

    base = int(os.environ["NX_RAND_SEED"])
    rank = int(os.environ.get("RANK", "0"))
    n = _NAT_RAND_CALLS[0]
    _NAT_RAND_CALLS[0] += 1
    assert 0 <= base < 2 ** 16 and 0 <= rank < 2 ** 8 and 0 <= n < 2 ** 38, (base, rank, n)
    return torch.Generator(device=device).manual_seed((base << 46) | (rank << 38) | n)

def _nat_seed(key, kind, te_hist):

    if (key, kind) not in _NAT_HIST and te_hist is not None:
        _NAT_HIST[(key, kind)] = list(te_hist)[-int(os.environ.get("NX_HIST", os.environ.get("FP8_HIST", "1024"))):]

def _nat_scale(key, kind):

    h = _NAT_HIST.get((key, kind))
    return (57344.0 / max(h)) if (h and max(h) > 0) else 1.0

def _nat_push(key, kind, amax):

    t = torch.tensor([float(amax)], device="cuda", dtype=torch.float64)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    h = _NAT_HIST.setdefault((key, kind), [])
    h.append(float(t))
    del h[:-int(os.environ.get("NX_HIST", os.environ.get("FP8_HIST", "1024")))]

def _e5(x, scale):

    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    import transformer_engine_torch as _tex
    qz = Float8Quantizer(scale=torch.tensor([scale], device=x.device, dtype=torch.float32),
                         amax=torch.zeros(1, device=x.device, dtype=torch.float32), fp8_dtype=_tex.DType.kFloat8E5M2)
    return qz(x.contiguous()).dequantize()

class TENat(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, scale_softmax):
        from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
        B, T, H, hd = q.shape
        training_call = any(t.requires_grad for t in (q, k, v))
        with (torch.enable_grad() if training_call else torch.no_grad()):
            y = dpa(q.detach(), k.detach(), v.detach())
        y = y.detach().view(B, T, H, hd)
        fw = dpa.quantizers["scaling_fwd"]
        sq, dq_ = fw[_u.META_QKV].scale.detach().clone(), fw[_u.META_QKV].dtype
        qs, ks, vs = (_deq_with_scale(t, sq, dq_).float() for t in (q, k, v))
        so, do_ = fw[_u.META_O].scale.detach().clone(), fw[_u.META_O].dtype
        O8 = _deq_with_scale(y, so, do_).float()
        ss, ds_ = fw[_u.META_S].scale.detach().clone(), fw[_u.META_S].dtype
        ctx.layer_key = id(dpa)
        kinds = (("do", _u.META_DO), ("dp", _u.META_DP), ("dqkv", _u.META_DQKV))
        ctx.te_bwd_hist = None
        if os.environ.get("NX_CAST") == "native" and any((ctx.layer_key, n) not in _NAT_HIST for n, _ in kinds):
            ah = dpa.fp8_meta["scaling_bwd"].amax_history.detach().float().cpu()

            ctx.te_bwd_hist = {n: ah[1:, int(i)].tolist() + ([float(ah[0, int(i)])] if float(ah[0, int(i)]) != 0.0 else [])
                               for n, i in kinds}
        ctx.save_for_backward(qs, ks, vs, O8)
        ctx.s, ctx.ss, ctx.ds_ = scale_softmax, ss, ds_
        ctx.layer_idx = int(dpa.layer_number) - 1
        return y

    @staticmethod
    def backward(ctx, dy):
        qs, ks, vs, O8 = ctx.saved_tensors
        B, T, H, hd = qs.shape
        g = H // ks.shape[2]
        dmode, cast, fix = os.environ["NX_D"], os.environ["NX_CAST"], os.environ["NX_FIX"]
        assert dmode in ("o8", "b", "dose", "rand") and cast in ("native", "high") and \
            fix in ("none", "rp_post", "eu_post", "top1_post", "topk_post"), (dmode, cast, fix)
        alpha = float(os.environ["NX_DOSE"]) if dmode == "dose" else None
        topk = int(os.environ["NX_TOPK"]) if fix == "topk_post" else 1
        if dmode == "dose" and alpha == 0.0:
            dmode = "b"
        elif dmode == "dose" and alpha == 1.0:
            dmode = "o8"

        def selected(var):
            spec = os.environ.get(var, "all").strip()
            if spec == "all":
                return True
            neg = spec.startswith("!")
            ids = {int(x) for x in spec.lstrip("!").split(",") if x.strip()}
            return (ctx.layer_idx in ids) != neg
        if not selected("NX_FIX_LAYERS"):
            fix = "none"
        if not selected("NX_D_LAYERS"):
            dmode = "o8"
        nat = cast == "native"
        key, s = ctx.layer_key, ctx.s
        dO_all = dy.float()
        if nat and ctx.te_bwd_hist is not None:
            for kind, h in ctx.te_bwd_hist.items():
                _nat_seed(key, kind, h)
        if nat:
            s_do, s_dp, s_dq = _nat_scale(key, "do"), _nat_scale(key, "dp"), _nat_scale(key, "dqkv")
            amax_do = float(dO_all.abs().max())
            dO_all = _e5(dO_all, s_do).float()
            amax_dp = 0.0
        dQ = torch.empty(B, T, H, hd, device=qs.device); dK = torch.empty(B, T, H // g, hd, device=qs.device)
        dV = torch.empty_like(dK)
        mask = torch.triu(torch.ones(T, T, device=qs.device, dtype=torch.bool), 1)
        vis = (~mask).float().view(1, 1, T, T)
        n_i = vis.sum(-1, keepdim=True)
        with torch.no_grad():
            for b in range(B):
                Q = qs[b:b + 1].transpose(1, 2)
                K = ks[b:b + 1].transpose(1, 2).repeat_interleave(g, dim=1)
                V = vs[b:b + 1].transpose(1, 2).repeat_interleave(g, dim=1)
                dO = dO_all[b:b + 1].transpose(1, 2)
                P = F.softmax(((Q @ K.transpose(-2, -1)) * s).masked_fill(mask, float("-inf")), dim=-1)
                P8 = _deq_with_scale(P.contiguous(), ctx.ss, ctx.ds_).float()
                dVb = P8.transpose(-2, -1) @ dO
                del P8
                dP = dO @ V.transpose(-2, -1)
                if dmode == "b":
                    D = (P * dP).sum(-1, keepdim=True)
                elif dmode == "o8":
                    D = (dO * O8[b:b + 1].transpose(1, 2)).sum(-1, keepdim=True)
                else:
                    Db = (P * dP).sum(-1, keepdim=True)
                    Do = (dO * O8[b:b + 1].transpose(1, 2)).sum(-1, keepdim=True)
                    if dmode == "dose":
                        D = Db + alpha * (Do - Db)
                    else:
                        sg = torch.randint(0, 2, Db.shape, device=Db.device, generator=_nat_gen(Db.device)).float() * 2 - 1
                        D = Db + sg * (Do - Db)
                        del sg
                    del Db, Do
                dS = P * (dP - D)
                del dP
                if nat:
                    amax_dp = max(amax_dp, float(dS.abs().max()) * s)
                    dS = _e5(dS * s, s_dp).float() / s
                if fix == "rp_post":
                    dS = dS - (dS.sum(-1, keepdim=True) / P.sum(-1, keepdim=True)) * P
                elif fix == "eu_post":
                    dS = dS - (dS.sum(-1, keepdim=True) / n_i) * vis
                elif fix in ("top1_post", "topk_post"):
                    vals, idx = P.topk(topk, dim=-1)
                    w = torch.zeros_like(P).scatter_(-1, idx, vals / vals.sum(-1, keepdim=True))
                    dS = dS - dS.sum(-1, keepdim=True) * w
                    del w, vals, idx
                del P
                dQb = (dS @ K) * s
                dKb = (dS.transpose(-2, -1) @ Q) * s
                del dS
                dQ[b] = dQb[0].transpose(0, 1)
                dK[b] = dKb.view(1, H // g, g, T, hd).sum(2)[0].transpose(0, 1)
                dV[b] = dVb.view(1, H // g, g, T, hd).sum(2)[0].transpose(0, 1)
        if nat:
            amax_dq = max(float(dQ.abs().max()), float(dK.abs().max()), float(dV.abs().max()))
            dQ, dK, dV = (_e5(t, s_dq).float() for t in (dQ, dK, dV))
            _nat_push(key, "do", amax_do); _nat_push(key, "dp", amax_dp); _nat_push(key, "dqkv", amax_dq)
        return dQ.to(torch.bfloat16), dK.to(torch.bfloat16), dV.to(torch.bfloat16), None, None

class TEBridge(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, scale_softmax):
        from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
        B, T, H, hd = q.shape
        training_call = any(t.requires_grad for t in (q, k, v))
        if not training_call:
            with torch.no_grad():
                return dpa(q.detach(), k.detach(), v.detach()).view(B, T, H, hd)
        ql, kl, vl = (t.detach().requires_grad_(True) for t in (q, k, v))
        with torch.enable_grad():
            yg = dpa(ql, kl, vl)
        y = yg.detach().view(B, T, H, hd)
        fw = dpa.quantizers["scaling_fwd"]
        sq, dq_ = fw[_u.META_QKV].scale.detach().clone(), fw[_u.META_QKV].dtype
        qs, ks, vs = (_deq_with_scale(t, sq, dq_).float() for t in (q, k, v))
        so, do_ = fw[_u.META_O].scale.detach().clone(), fw[_u.META_O].dtype
        O8 = _deq_with_scale(y, so, do_).float()
        ctx.graph = (yg, ql, kl, vl)
        ctx.save_for_backward(qs, ks, O8)
        ctx.vs = vs
        ctx.s, ctx.dpa = scale_softmax, dpa
        return y

    @staticmethod
    def backward(ctx, dy):
        from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
        fixm = os.environ["BR_FIX"]
        assert fixm in ("none", "rp", "top1", "dcons"), fixm
        bw = ctx.dpa.quantizers["scaling_bwd"]
        s_do, s_dp = float(bw[_u.META_DO].scale), float(bw[_u.META_DP].scale)
        yg, ql, kl, vl = ctx.graph
        ctx.graph = None
        with torch.enable_grad():
            dq_n, dk_n, dv_n = torch.autograd.grad(yg, (ql, kl, vl), grad_outputs=dy.reshape(yg.shape).to(yg.dtype))
        if fixm == "none":
            return dq_n, dk_n, dv_n, None, None
        qs, ks, O8 = ctx.saved_tensors
        vs = ctx.vs
        ctx.vs = None
        B, T, H, hd = qs.shape
        g = H // ks.shape[2]
        s = ctx.s
        dO_all = _e5(dy.float(), s_do).float()
        dQc = torch.zeros(B, T, H, hd, device=qs.device); dKc = torch.zeros(B, T, H // g, hd, device=qs.device)
        mask = torch.triu(torch.ones(T, T, device=qs.device, dtype=torch.bool), 1)
        with torch.no_grad():
            for b in range(B):
                Q = qs[b:b + 1].transpose(1, 2)
                K = ks[b:b + 1].transpose(1, 2).repeat_interleave(g, dim=1)
                V = vs[b:b + 1].transpose(1, 2).repeat_interleave(g, dim=1)
                dO = dO_all[b:b + 1].transpose(1, 2)
                P = F.softmax(((Q @ K.transpose(-2, -1)) * s).masked_fill(mask, float("-inf")), dim=-1)
                dP = dO @ V.transpose(-2, -1)
                D = (dO * O8[b:b + 1].transpose(1, 2)).sum(-1, keepdim=True)
                if fixm == "dcons":
                    dSc = (D - (P * dP).sum(-1, keepdim=True)) * P
                    del dP, P
                else:
                    dS = P * (dP - D)
                    del dP
                    tau = (_e5(dS * s, s_dp).float() / s).sum(-1, keepdim=True)
                    del dS
                    if fixm == "rp":
                        dSc = -(tau / P.sum(-1, keepdim=True)) * P
                    else:
                        dSc = torch.zeros_like(P).scatter_(-1, P.argmax(-1, keepdim=True), 1.0) * (-tau)
                    del P
                dQc[b] = ((dSc @ K) * s)[0].transpose(0, 1)
                dKc[b] = ((dSc.transpose(-2, -1) @ Q) * s).view(1, H // g, g, T, hd).sum(2)[0].transpose(0, 1)
                del dSc
        return ((dq_n.float() + dQc).to(dq_n.dtype), (dk_n.float() + dKc).to(dk_n.dtype), dv_n, None, None)

class TEFp8X(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, dpa, scale_softmax):
        from transformer_engine.pytorch.attention.dot_product_attention import utils as _u
        B, T, H, hd = q.shape
        training_call = any(t.requires_grad for t in (q, k, v))
        with (torch.enable_grad() if training_call else torch.no_grad()):
            y = dpa(q.detach(), k.detach(), v.detach())
        y = y.detach().view(B, T, H, hd)
        fw = dpa.quantizers["scaling_fwd"]
        sq, dq_ = fw[_u.META_QKV].scale.detach().clone(), fw[_u.META_QKV].dtype
        qs, ks, vs = (_deq_with_scale(t, sq, dq_).to(torch.bfloat16) for t in (q, k, v))
        mult = os.environ["FX_MULT"]
        if mult == "stored8":
            so, do_ = fw[_u.META_O].scale.detach().clone(), fw[_u.META_O].dtype
            O_used = _deq_with_scale(y, so, do_).to(torch.bfloat16)
        elif mult == "stored":
            O_used = y
        elif mult == "consistent":
            O_used = torch.empty(0, device=y.device)
        else:
            raise ValueError(f"FX_MULT={mult!r}")
        ctx.save_for_backward(qs, ks, vs, O_used)
        ctx.s, ctx.mult = scale_softmax, mult
        return y

    @staticmethod
    def backward(ctx, dy):
        from flash_attn.flash_attn_interface import _flash_attn_forward
        import attention_triton_fp8 as AT8
        qs, ks, vs, O_used = ctx.saved_tensors
        with torch.no_grad():
            _, lse, _, _ = _flash_attn_forward(qs, ks, vs, 0.0, ctx.s, True, -1, -1, 0.0, None, False)
            tq = lambda t: t.transpose(1, 2)
            dq, dk, dv = AT8.fp8_backward(tq(qs), tq(ks), tq(vs), tq(dy.to(torch.bfloat16)), lse,
                                          o=(tq(O_used) if ctx.mult != "consistent" else None),
                                          mult="consistent" if ctx.mult == "consistent" else "stored",
                                          rep=os.environ["FX_REP"], fix=os.environ["FX_FIX"], SUB=int(os.environ.get("FX_SUB", "8")))
        return (tq(dq).to(torch.bfloat16), tq(dk).to(torch.bfloat16), tq(dv).to(torch.bfloat16), None, None)

class _Keep16(torch.autograd.Function):

    @staticmethod
    def forward(ctx, y):
        ctx.keep = y.detach().clone()
        return y.view_as(y)

    @staticmethod
    def backward(ctx, g):
        ctx.keep = None
        return g

class Attention(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        self.H, self.Hkv = cfg.n_head, cfg.n_kv_head
        self.hd = cfg.n_embd // cfg.n_head
        self.qkv = te.Linear(cfg.n_embd, (self.H + 2 * self.Hkv) * self.hd, bias=False, params_dtype=torch.float32)
        self.proj = te.Linear(cfg.n_embd, cfg.n_embd, bias=False, params_dtype=torch.float32)
        self.scale = 1.0 / math.sqrt(self.hd)
        if cfg.attn in ("te", "te_cons", "te_dense", "te_densex", "te_fp8x", "te_nat", "te_bridge"):
            self.dpa = te.DotProductAttention(num_attention_heads=self.H, kv_channels=self.hd, num_gqa_groups=self.Hkv,
                                              attention_dropout=0.0, qkv_format="bshd", attn_mask_type="causal",
                                              layer_number=layer_idx + 1, softmax_scale=self.scale)
        self.probe = None

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split([self.H * self.hd, self.Hkv * self.hd, self.Hkv * self.hd], dim=-1)
        q = q.view(B, T, self.H, self.hd)
        k = k.view(B, T, self.Hkv, self.hd)
        v = v.view(B, T, self.Hkv, self.hd)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        dt = torch.bfloat16
        q, k, v = q.to(dt).contiguous(), k.to(dt).contiguous(), v.to(dt).contiguous()
        if self.probe is not None:
            self._record(q, k, v)
        a = self.cfg.attn
        if a == "te":
            y = self.dpa(q, k, v).view(B, T, self.H, self.hd)
            if os.environ.get("NX_KEEP16", "0") == "1" and y.requires_grad:
                y = _Keep16.apply(y)
        elif a == "te_cons":
            y = TEConsFA2.apply(q, k, v, self.dpa, self.scale, os.environ.get("CONS_OPERANDS", "quant"))
        elif a == "te_dense":
            y = TEDense.apply(q, k, v, self.dpa, self.scale)
        elif a == "te_densex":
            y = TEDenseX.apply(q, k, v, self.dpa, self.scale)
        elif a == "te_nat":
            y = TENat.apply(q, k, v, self.dpa, self.scale)
        elif a == "te_bridge":
            y = TEBridge.apply(q, k, v, self.dpa, self.scale)
        elif a == "te_fp8x":
            y = TEFp8X.apply(q, k, v, self.dpa, self.scale)
        elif a == "fa2":
            from flash_attn import flash_attn_func
            y = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=self.scale, causal=True)
        else:
            raise ValueError(f"ATTN={a!r}")
        return self.proj(y.reshape(B, T, C))

    @torch.no_grad()
    def _record(self, q, k, v):

        st = {}
        for name, t in (("q", q), ("k", k), ("v", v)):
            tf = t.float().flatten()
            m = tf.mean(); d = tf - m
            var = d.pow(2).mean()
            st[f"{name}_rms"] = float(tf.pow(2).mean().sqrt())
            st[f"{name}_kurt"] = float(d.pow(4).mean() / var.pow(2).clamp_min(1e-30))
            st[f"{name}_absmax"] = float(tf.abs().max())
        Tp = min(int(os.environ.get("PROBE_T", "1024")), q.shape[1])
        g = self.H // self.Hkv
        Q = q[:1, :Tp].float().transpose(1, 2)
        K = k[:1, :Tp].float().transpose(1, 2).repeat_interleave(g, dim=1)
        S = (Q @ K.transpose(-2, -1)) * self.scale
        mask = torch.triu(torch.ones(Tp, Tp, device=q.device, dtype=torch.bool), 1)
        Sm = S.masked_fill(mask, float("-inf"))
        st["lmax"] = float(S.masked_fill(mask, float("-inf")).max())
        st["lmin"] = float(S.masked_fill(mask, float("inf")).min())
        P = F.softmax(Sm, dim=-1)
        ent = -(P * torch.log(P.clamp_min(1e-30))).sum(-1)
        st["ent_min"] = float(ent[..., 16:].min())
        st["pmax_mean"] = float(P.max(-1).values[..., 16:].mean())
        self.probe[self.layer_idx] = st

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = te.Linear(cfg.n_embd, 2 * cfg.ffn_hidden, bias=False, params_dtype=torch.float32)
        self.fc2 = te.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False, params_dtype=torch.float32)

    def forward(self, x):
        g, u = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * u)

class Block(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.n1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg, i)
        self.n2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        x = x + self.mlp(self.n2(x))
        return x

class FogGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd, cfg.norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        cos, sin = rope_cache(cfg, "cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init()

    @torch.no_grad()
    def _init(self):
        std = self.cfg.init_std
        scaled = std / math.sqrt(2 * self.cfg.n_layer)
        for n, p in self.named_parameters():
            if p.dim() == 1:
                continue
            if n.endswith("attn.proj.weight") or n.endswith("mlp.fc2.weight"):
                nn.init.normal_(p, 0.0, scaled)
            else:
                nn.init.normal_(p, 0.0, std)

    def forward(self, idx, targets=None, fp8_ctx=None):
        x = self.wte(idx).to(torch.bfloat16)
        cos, sin = self.rope_cos, self.rope_sin
        from contextlib import nullcontext
        with (fp8_ctx() if fp8_ctx is not None else nullcontext()):
            for b in self.blocks:
                x = b(x, cos, sin)
        x = self.norm_f(x)
        W = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight
        logits = F.linear(x, W)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def param_groups(self, weight_decay):

        decay, no_decay = [], []
        for n, p in self.named_parameters():
            (no_decay if p.dim() < 2 or n.endswith(".bias") else decay).append(p)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
