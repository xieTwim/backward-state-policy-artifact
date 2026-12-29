import torch

POLICIES = ("REPLAY", "REFRESH", "ROLE", "REVERSED", "REFERENCE")

POLICIES_EXT = POLICIES + ("SOURCE", "NOISE", "SF")

_NEEDS_FRESH = {"REFRESH", "ROLE", "REVERSED", "NOISE", "SF"}

def sr_uniform(u, bits, gen):

    L = float(2 ** (bits - 1) - 1)
    amax = u.abs().amax(dim=-1, keepdim=True)
    s = amax / L
    safe = s > 0
    s_d = torch.where(safe, s, torch.ones_like(s))
    v = u / s_d
    U = torch.rand(u.shape, generator=gen, device=u.device, dtype=u.dtype)
    q = torch.floor(v + U)
    uq = q * s_d
    return torch.where(safe, uq, u), s

def _rmsnorm_fwd(x, eps):
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * rstd, rstd

def _rmsnorm_vjp(z, rstd, dz):

    d = z.shape[-1]
    return rstd * (dz - z * (dz * z).sum(-1, keepdim=True) / d)

class NormLinearPolicy(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, gamma, W, eps, bits, policy, gen_store, gen_fresh, consumed, stats,
                gemm_dtype=None):
        if policy not in POLICIES_EXT:
            raise ValueError(f"unknown policy {policy!r}")

        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        z, rstd = _rmsnorm_fwd(xf, eps)
        u = z * gamma
        uq, s = sr_uniform(u, bits, gen_store)
        uf = sr_uniform(u, bits, gen_fresh)[0] if policy in _NEEDS_FRESH else None
        u_fwd = uq if consumed else u
        gd = gemm_dtype or u_fwd.dtype

        if u_fwd.is_cuda:
            with torch.autocast("cuda", enabled=False):
                y = u_fwd.to(gd) @ W.to(gd)
        else:
            y = u_fwd.to(gd) @ W.to(gd)
        ctx.save_for_backward(z, rstd, gamma, W, uq, uf, u_fwd)
        ctx.policy, ctx.consumed, ctx.xdt = policy, consumed, x.dtype
        if stats is not None:
            d_ = u.shape[-1]
            sd_ = torch.where(s > 0, s, torch.ones_like(s))
            fr = (u / sd_) - torch.floor(u / sd_)

            stats["sigma2_j"] = (fr * (1 - fr) * sd_.pow(2)).reshape(-1, d_).sum(0).detach()
            stats["step_mean"] = float(s.mean())
        return y

    @staticmethod
    def backward(ctx, dy):
        z, rstd, gamma, W, uq, uf, u_fwd = ctx.saved_tensors
        p = ctx.policy
        dyf = dy.to(z.dtype)
        du = dyf @ W.t()

        if p == "REFERENCE":
            u_W, z_g = u_fwd, z
        elif p == "SOURCE":
            u_W, z_g = z * gamma, z
        elif p == "NOISE":

            u_W, z_g = uq + (uf - z * gamma), z
        elif p == "SF":

            u_W, z_g = uf, z
        else:
            u_W = uq if p in ("REPLAY", "ROLE") else uf
            z_g = (uq if p in ("REPLAY", "REVERSED") else uf) / gamma

        d = z.shape[-1]
        dW = u_W.reshape(-1, d).t() @ dyf.reshape(-1, dyf.shape[-1])
        dgamma = (z_g * du).reshape(-1, d).sum(0)
        dx = _rmsnorm_vjp(z, rstd, du * gamma)
        return (dx.to(ctx.xdt), dgamma, dW,
                None, None, None, None, None, None, None, None)

def reference_grads(x, gamma, W, eps, uq, dy, consumed):

    xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    z, rstd = _rmsnorm_fwd(xf, eps)
    u_fwd = uq if consumed else z * gamma
    du = dy @ W.t()
    return (_rmsnorm_vjp(z, rstd, du * gamma), (z * du).sum(0), u_fwd.t() @ dy)
