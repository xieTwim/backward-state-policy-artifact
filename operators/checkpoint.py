"""PyTorch non-reentrant checkpointing experiment at width 256 (Appendix D). Preserves every registered reading, including the deterministic-rounding control that misses."""
from __future__ import annotations
import argparse
import json
import math
import warnings
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
B = 32
D = 256
T = 512
P_DROP = 0.5
DELTA = 0.05
SEED0 = 191000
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
    sr = {c: run_condition(c, stochastic=True) for c in conds}
    rtn = {c: run_condition(c, stochastic=False) for c in ['BASE', 'OUT_F', 'IN_F']}

    def beq(d, a, b) -> bool:
        return torch.equal(d[a]['_dd'], d[b]['_dd'])

    def bitwise(a, b) -> bool:
        return beq(sr, a, b)
    base = sr['BASE']
    notes: list[str] = []
    cfg_ok = 0.01 <= base['rel_rms_mean'] <= 0.1
    if not cfg_ok:
        notes.append(f"CONFIG GATE FAILS: rel_rms {base['rel_rms_mean']:.4f} outside [0.01, 0.10]")
    decouple_pred = lambda c: c['z'] < 2.0 and abs(c['m']) < 0.1 * abs(base['m'])
    kb_s2 = not decouple_pred(base)
    kb_s6 = not bitwise('BASE', 'OUT_F')
    calib_ok = kb_s2 and kb_s6
    if not calib_ok:
        notes.append(f'KNOWN-BAD CALIBRATION FAILS (s2={kb_s2}, s6={kb_s6}); statements NOT read')
    st: dict[str, dict] = {}
    if cfg_ok and calib_ok:
        st['S1_CKPT_IDENTITY'] = {'fires': bitwise('BASE', 'OUT_T') and bitwise('BASE', 'IN_T') and (sr['OUT_T']['mask_agreement_min'] == 1.0) and (sr['IN_T']['mask_agreement_min'] == 1.0), 'dd_bitwise_OUT_T_vs_BASE': bitwise('BASE', 'OUT_T'), 'dd_bitwise_IN_T_vs_BASE': bitwise('BASE', 'IN_T'), 'mask_min_OUT_T': sr['OUT_T']['mask_agreement_min'], 'mask_min_IN_T': sr['IN_T']['mask_agreement_min']}
        st['S2_CKPT_BOUNDARY_OUT'] = {'fires': decouple_pred(sr['OUT_F']) and base['z'] > 5.0, 'z_OUT_F': sr['OUT_F']['z'], 'm_OUT_F': sr['OUT_F']['m'], 'ratio_to_base': abs(sr['OUT_F']['m']) / abs(base['m']), 'z_BASE': base['z']}
        st['S3_CKPT_BOUNDARY_IN'] = {'fires': sr['IN_F']['z'] > 5.0 and (sr['IN_F']['m'] > 0) == (base['m'] > 0) and (abs(sr['IN_F']['m']) > 0.3 * abs(base['m'])), 'z_IN_F': sr['IN_F']['z'], 'm_IN_F': sr['IN_F']['m'], 'm_BASE': base['m'], 'ratio_to_base': abs(sr['IN_F']['m']) / abs(base['m'])}
        st['S4_CKPT_BREAK'] = {'fires': all((0.3 < sr[c]['mask_agreement_mean'] < 0.85 for c in ['OUT_F', 'IN_F'])) and all((sr[c]['mask_agreement_min'] == 1.0 for c in ['BASE', 'OUT_T', 'IN_T'])), 'agree_OUT_F': sr['OUT_F']['mask_agreement_mean'], 'agree_IN_F': sr['IN_F']['mask_agreement_mean'], 'agree_BASE': base['mask_agreement_mean']}
        st['S5_CKPT_SILENT'] = {'fires': all((len(sr[c]['warnings']) == 0 for c in conds)) and all((len(rtn[c]['warnings']) == 0 for c in rtn)), 'warnings': {c: sr[c]['warnings'] for c in conds if sr[c]['warnings']}}
        st['S6_CKPT_RTN_NULL'] = {'fires': beq(rtn, 'BASE', 'OUT_F') and beq(rtn, 'BASE', 'IN_F') and (rtn['BASE']['z'] > 5.0), 'dd_bitwise_OUT_F_vs_BASE_rtn': beq(rtn, 'BASE', 'OUT_F'), 'dd_bitwise_IN_F_vs_BASE_rtn': beq(rtn, 'BASE', 'IN_F'), 'z_BASE_rtn': rtn['BASE']['z'], 'm_BASE_rtn': rtn['BASE']['m']}
    out = {'config': {'B': B, 'D': D, 'T': T, 'P_DROP': P_DROP, 'DELTA': DELTA, 'SEED0': SEED0, 'torch': torch.__version__, 'rel_rms_mean': base['rel_rms_mean'], 'config_gate_ok': cfg_ok}, 'calibration': {'known_bad_S2_decouple_fails_on_BASE': kb_s2, 'known_bad_S6_bitwise_fails_on_SR_OUT_F': kb_s6, 'ok': calib_ok}, 'conditions_sr': {c: {k: v for k, v in sr[c].items() if k != '_dd'} for c in conds}, 'conditions_rtn': {c: {k: v for k, v in rtn[c].items() if k != '_dd'} for c in rtn}, 'statements': st}
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, 'w') as f:
            f.write(text)
    print(text)
if __name__ == '__main__':
    main()
