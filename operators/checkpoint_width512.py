#!/usr/bin/env python3
'PyTorch non-reentrant checkpointing experiment at width 512 (Appendix D), including the configuration with dropout removed.'

from __future__ import annotations
import argparse
import json
import math
import warnings
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
B = 32
D = 512
T = 1024
P_DROP = 0.5
DELTA = 0.05
SEED0 = 226100
_DD: list[torch.Tensor] = []
_FWD_MASKS: list[torch.Tensor] = []
_BWD_MASKS: list[torch.Tensor] = []

def _reset() -> None:
    _DD.clear()
    _FWD_MASKS.clear()
    _BWD_MASKS.clear()

class ReconSite(torch.autograd.Function):

    @staticmethod
    def forward(ctx, S, y):
        ctx.save_for_backward(S, y)
        return S.clone()

    @staticmethod
    def backward(ctx, dS):
        S, y = ctx.saved_tensors
        _DD.append(((dS * S).sum(-1) - (dS * y).sum(-1)).detach().clone())
        return (dS, None)

class ReplaySite(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, p):
        mask = (torch.rand_like(x) >= p).to(x.dtype) / (1.0 - p)
        ctx.save_for_backward(mask)
        _FWD_MASKS.append(mask.detach().clone())
        return x * mask

    @staticmethod
    def backward(ctx, g):
        mask, = ctx.saved_tensors
        _BWD_MASKS.append(mask.detach().clone())
        return (g * mask, None)

def srq(y: torch.Tensor, delta: float, stochastic: bool) -> torch.Tensor:
    if stochastic:
        q = torch.floor(y / delta + torch.rand_like(y)) * delta
    else:
        q = torch.round(y / delta) * delta
    return y + (q - y).detach()

def _region_out(x, W1, W2, stochastic, replay):
    h = F.gelu(x @ W1)
    if replay:
        h = ReplaySite.apply(h, P_DROP)
    y = h @ W2
    return ReconSite.apply(srq(y, DELTA, stochastic), y)

def _run_trial(cond: str, t: int, stochastic: bool, replay: bool=True) -> dict:
    torch.manual_seed(SEED0 + t)
    x = torch.randn(B, D)
    W1 = torch.randn(D, D, requires_grad=True) / math.sqrt(D)
    W2 = torch.randn(D, D, requires_grad=True) / math.sqrt(D)
    W3 = torch.randn(D, D) / math.sqrt(D)
    W1.retain_grad()
    W2.retain_grad()
    with torch.no_grad():
        g = torch.Generator().manual_seed(SEED0 + t)
        y0 = F.gelu(x @ W1) @ W2
        u = torch.rand(y0.shape, generator=g)
        e0 = torch.floor(y0 / DELTA + u) * DELTA - y0
        rel_rms = (e0.pow(2).mean().sqrt() / y0.pow(2).mean().sqrt()).item()
    ckpt_kw = dict(use_reentrant=False, determinism_check='default')
    keep = cond.endswith('_T')
    if cond == 'BASE':
        (_region_out(x, W1, W2, stochastic, replay) @ W3).pow(2).mean().backward()
    elif cond.startswith('OUT'):
        S = checkpoint(_region_out, x, W1, W2, stochastic, replay, preserve_rng_state=keep, **ckpt_kw)
        (S @ W3).pow(2).mean().backward()
    elif cond.startswith('IN_LIN'):
        z = checkpoint(lambda *a: _region_out(*a) @ W3, x, W1, W2, stochastic, replay, preserve_rng_state=keep, **ckpt_kw)
        z.pow(2).mean().backward()
    elif cond.startswith('IN'):
        loss = checkpoint(lambda *a: (_region_out(*a) @ W3).pow(2).mean(), x, W1, W2, stochastic, replay, preserve_rng_state=keep, **ckpt_kw)
        loss.backward()
    else:
        raise ValueError(cond)
    return {'rel_rms': rel_rms}

def run_condition(cond: str, stochastic: bool, replay: bool=True) -> dict:
    _reset()
    rel_rms = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for t in range(T):
            rel_rms.append(_run_trial(cond, t, stochastic, replay)['rel_rms'])
        warn_texts = [str(w.message) for w in caught]
    assert len(_DD) == T, f'{cond}: ReconSite.backward fired {len(_DD)} times, expected {T}'
    dd = torch.stack(_DD)
    per_trial = dd.mean(dim=1)
    m = per_trial.mean().item()
    se = (per_trial.std(unbiased=True) / math.sqrt(T)).item()
    if replay:
        n_fwd = len(_FWD_MASKS) // T
        assert len(_FWD_MASKS) == n_fwd * T and len(_BWD_MASKS) == T, f'{cond}: fwd {len(_FWD_MASKS)} bwd {len(_BWD_MASKS)} for T={T}'
        agree = [(_BWD_MASKS[t] == _FWD_MASKS[t * n_fwd]).to(torch.float64).mean().item() for t in range(T)]
    else:
        assert not _FWD_MASKS and (not _BWD_MASKS), f'{cond}: replay site ran with replay=False'
        n_fwd, agree = (0, [float('nan')])
    return {'cond': cond, 'stochastic': stochastic, 'm': m, 'se': se, 'z': abs(m) / se if se > 0 else float('inf'), 'n_forward_executions_per_trial': n_fwd, 'mask_agreement_mean': sum(agree) / len(agree) if replay else None, 'mask_agreement_min': min(agree) if replay else None, 'mask_agreement_max': max(agree) if replay else None, 'rel_rms_mean': sum(rel_rms) / len(rel_rms), 'warnings': warn_texts, '_dd': dd}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    conds = ['BASE', 'OUT_T', 'OUT_F', 'IN_T', 'IN_F']
    R = {c: run_condition(c, stochastic=True, replay=True) for c in conds}
    I = {c: run_condition(c, stochastic=True, replay=False) for c in conds}
    rtn_I = {c: run_condition(c, stochastic=False, replay=False) for c in ['BASE', 'OUT_F', 'IN_F']}

    def beq(d, a, b) -> bool:
        return torch.equal(d[a]['_dd'], d[b]['_dd'])

    def equiv(c, M) -> bool:
        return abs(c['m']) + 1.96 * c['se'] < M
    notes: list[str] = []
    cfg_ok = 0.01 <= R['BASE']['rel_rms_mean'] <= 0.1
    if not cfg_ok:
        notes.append(f"CONFIG GATE FAILS: rel_rms {R['BASE']['rel_rms_mean']:.4f} outside [0.01, 0.10]")
    nondegenerate = all((x > 0 for L in (R, I) for x in (L['BASE']['se'], abs(L['BASE']['m']))))
    kb_w2_R = not equiv(R['IN_F'], 0.1 * abs(R['BASE']['m']))
    kb_w2_I = not equiv(I['IN_F'], 0.1 * abs(I['BASE']['m']))
    kb_w1 = not beq(R, 'BASE', 'OUT_F')
    calib_ok = nondegenerate and kb_w2_R and kb_w2_I and kb_w1
    if not calib_ok:
        notes.append(f'KNOWN-BAD CALIBRATION FAILS (nondeg={nondegenerate}, w2R={kb_w2_R}, w2I={kb_w2_I}, w1={kb_w1}); statements NOT read')
    st: dict[str, dict] = {}
    if cfg_ok and calib_ok:
        st['W1_IDENTITY_R'] = {'fires': beq(R, 'BASE', 'OUT_T') and beq(R, 'BASE', 'IN_T') and (R['OUT_T']['mask_agreement_min'] == 1.0) and (R['IN_T']['mask_agreement_min'] == 1.0), 'dd_bitwise_OUT_T': beq(R, 'BASE', 'OUT_T'), 'dd_bitwise_IN_T': beq(R, 'BASE', 'IN_T')}
        for tag, L in (('R', R), ('I', I)):
            M = 0.1 * abs(L['BASE']['m'])
            st[f'W2_BOUNDARY_OUT_{tag}'] = {'fires': equiv(L['OUT_F'], M) and L['BASE']['z'] > 5.0, 'OUT_F': {k: L['OUT_F'][k] for k in ('m', 'se', 'z')}, 'margin': M, 'z_BASE': L['BASE']['z'], 'ratio_to_base': abs(L['OUT_F']['m']) / abs(L['BASE']['m'])}
            ratio = L['IN_F']['m'] / L['BASE']['m']
            st[f'W3_BOUNDARY_IN_{tag}'] = {'fires': L['IN_F']['z'] > 5.0 and (L['IN_F']['m'] > 0) == (L['BASE']['m'] > 0) and (abs(ratio - 1.0) < 0.15), 'IN_F': {k: L['IN_F'][k] for k in ('m', 'se', 'z')}, 'BASE_m': L['BASE']['m'], 'ratio_to_base': ratio}
        st['W4_BREAK_R'] = {'fires': all((0.3 < R[c]['mask_agreement_mean'] < 0.85 for c in ['OUT_F', 'IN_F'])) and all((R[c]['mask_agreement_min'] == 1.0 for c in ['BASE', 'OUT_T', 'IN_T'])), 'agree_OUT_F': R['OUT_F']['mask_agreement_mean'], 'agree_IN_F': R['IN_F']['mask_agreement_mean']}
        st['W5_SILENT'] = {'fires': all((len(L[c]['warnings']) == 0 for L in (R, I) for c in conds)) and all((len(rtn_I[c]['warnings']) == 0 for c in rtn_I)), 'warnings': {f'{t}:{c}': L[c]['warnings'] for t, L in (('R', R), ('I', I)) for c in conds if L[c]['warnings']}}
        st['W6_RTN_NULL_I'] = {'fires': beq(rtn_I, 'BASE', 'OUT_F') and beq(rtn_I, 'BASE', 'IN_F') and (rtn_I['BASE']['z'] > 5.0), 'dd_bitwise_OUT_F': beq(rtn_I, 'BASE', 'OUT_F'), 'dd_bitwise_IN_F': beq(rtn_I, 'BASE', 'IN_F'), 'z_BASE_rtn': rtn_I['BASE']['z'], 'm_BASE_rtn': rtn_I['BASE']['m']}
    strip = lambda d: {c: {k: v for k, v in d[c].items() if k != '_dd'} for c in d}
    out = {'config': {'B': B, 'D': D, 'T': T, 'P_DROP': P_DROP, 'DELTA': DELTA, 'SEED0': SEED0, 'torch': torch.__version__, 'rel_rms_mean': R['BASE']['rel_rms_mean'], 'config_gate_ok': cfg_ok}, 'calibration': {'nondegenerate': nondegenerate, 'kb_w2_R_fails_on_IN_F': kb_w2_R, 'kb_w2_I_fails_on_IN_F': kb_w2_I, 'kb_w1_SR_OUT_F_not_bitwise': kb_w1, 'ok': calib_ok}, 'conditions_R': strip(R), 'conditions_I': strip(I), 'conditions_rtn_I': strip(rtn_I), 'statements': st, 'notes': notes}
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, 'w') as f:
            f.write(text)
    print(text)
if __name__ == '__main__':
    main()
