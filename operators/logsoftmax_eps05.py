#!/usr/bin/env python3
'Native PyTorch log-softmax backward experiment with symmetric error amplitude 0.5 (Appendix D).'

from __future__ import annotations
import argparse
import json
import math
import torch
V = 128
N = 64
T = 4096
EPS = 0.5
SEED0 = 226000
DT = torch.float64
COSH = math.cosh(EPS)
PRED_A_MEAN = COSH - 1.0
PRED_B_COUPLING = -EPS * math.sinh(EPS)
LOG_COSH = math.log(COSH)
LEAD_A = EPS ** 2 / 2.0
LEAD_B = -EPS ** 2
WRONG_A = math.cosh(2 * EPS) - 1.0

def native(h: torch.Tensor, saved: torch.Tensor) -> torch.Tensor:
    return torch.ops.aten._log_softmax_backward_data(h, saved, -1, saved.dtype)

def trial(t: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED0 + t)
    x = torch.randn(N, V, generator=g, dtype=DT)
    ell = torch.log_softmax(x, dim=-1)
    p = torch.exp(ell)
    sgn = lambda: torch.randint(0, 2, (N, V), generator=g, dtype=torch.int64).to(DT) * 2 - 1
    r = sgn() * EPS
    rp = sgn() * EPS
    S, Sp = (ell + r, ell + rp)
    y = torch.randint(0, V, (N,), generator=g)
    h_A = -torch.nn.functional.one_hot(y, V).to(DT)
    h_B = r.clone()
    out: dict[str, torch.Tensor] = {}
    for tag, h in (('A', h_A), ('B', h_B)):
        ref = native(h, ell)
        for cond, saved in (('shared', S), ('indep', Sp), ('calib_shared', S - LOG_COSH), ('calib_indep', Sp - LOG_COSH)):
            out[f'{tag}_{cond}'] = ((native(h, saved) - ref) / p).mean()
    S_bf = ell.to(torch.bfloat16).to(DT)
    r_real = S_bf - ell
    out['REAL_A'] = ((native(h_A, S_bf) - native(h_A, ell)) / p).mean()
    out['REAL_A_identity'] = (torch.exp(r_real) - 1.0).mean()
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    acc: dict[str, list[torch.Tensor]] = {}
    for t in range(T):
        for k, v in trial(t).items():
            acc.setdefault(k, []).append(v)
    stats = {}
    for k, vs in acc.items():
        v = torch.stack(vs)
        m = v.mean().item()
        se = (v.std(unbiased=True) / math.sqrt(T)).item()
        stats[k] = {'m': m, 'se': se, 'z': abs(m) / se if se > 0 else float('inf')}

    def contrast(tag: str, pre: str='') -> dict:
        a = torch.stack(acc[f'{tag}_{pre}shared']) - torch.stack(acc[f'{tag}_{pre}indep'])
        m = a.mean().item()
        se = (a.std(unbiased=True) / math.sqrt(T)).item()
        return {'m': m, 'se': se, 'z': abs(m) / se if se > 0 else float('inf')}
    cA, cB = (contrast('A'), contrast('B'))
    cBc = contrast('B', 'calib_')

    def equiv(c: dict, M: float) -> bool:
        return abs(c['m']) + 1.96 * c['se'] < M
    nondegenerate = all((x > 0 for x in (cB['se'], abs(cB['m']), stats['A_shared']['se'], abs(stats['A_shared']['m']), stats['B_shared']['se'], abs(stats['B_shared']['m']))))
    M_LS1 = 0.05 * abs(cB['m'])
    M_LS4 = 0.1 * abs(stats['A_shared']['m'])
    M_LS5 = 0.05 * abs(stats['A_shared']['m'])
    kb_equiv_1 = not equiv(stats['A_shared'], M_LS1)
    kb_equiv_4 = not equiv(stats['B_shared'], M_LS4)
    kb_point = not abs(stats['A_shared']['m'] / WRONG_A - 1.0) < 0.01
    calib_ok = nondegenerate and kb_equiv_1 and kb_equiv_4 and kb_point
    st = {}
    if calib_ok:
        st['LS1p_A_COUPLING_NULL'] = {'fires': equiv(cA, M_LS1), 'contrast_A': cA, 'margin': M_LS1, 'limit': 'any deterministic backward passes this'}
        rA = stats['A_shared']['m'] / PRED_A_MEAN - 1.0
        st['LS2p_A_MEAN_POINT'] = {'fires': abs(rA) < 0.01 and stats['A_shared']['z'] > 5.0, 'measured': stats['A_shared']['m'], 'predicted': PRED_A_MEAN, 'rel_err': rA, 'z': stats['A_shared']['z']}
        rA_lead = stats['A_shared']['m'] / LEAD_A - 1.0
        st['LS2p_D_DISCRIMINATION'] = {'fires': abs(rA_lead) >= 0.01, 'leading_order': LEAD_A, 'rel_err_vs_leading': rA_lead}
        rB = cB['m'] / PRED_B_COUPLING - 1.0
        st['LS3p_B_COUPLING_POINT'] = {'fires': abs(rB) < 0.02 and cB['z'] > 5.0, 'measured': cB['m'], 'predicted': PRED_B_COUPLING, 'rel_err': rB, 'z': cB['z']}
        rB_lead = cB['m'] / LEAD_B - 1.0
        st['LS3p_D_DISCRIMINATION'] = {'fires': abs(rB_lead) >= 0.02, 'leading_order': LEAD_B, 'rel_err_vs_leading': rB_lead}
        st['LS4p_B_MEAN_NULL'] = {'fires': equiv(stats['B_indep'], M_LS4), 'B_indep': stats['B_indep'], 'margin': M_LS4}
        st['LS5p_A_CALIBRATION'] = {'fires': equiv(stats['A_calib_indep'], M_LS5), 'A_calib_indep': stats['A_calib_indep'], 'margin': M_LS5}
        st['LS6p_REAL_BF16_IDENTITY'] = {'fires': abs(stats['REAL_A']['m'] / stats['REAL_A_identity']['m'] - 1.0) < 0.01 and abs(stats['REAL_A_identity']['m']) > 0.0, 'native_statistic': stats['REAL_A']['m'], 'realized_identity': stats['REAL_A_identity']['m'], 'rel_err': stats['REAL_A']['m'] / stats['REAL_A_identity']['m'] - 1.0}
    reported = {'LS5B_identity_not_a_statement': {'B_calib_contrast': cBc, 'ratio_to_uncalibrated': cBc['m'] / cB['m'] if cB['m'] != 0 else None, 'one_over_cosh_eps': 1.0 / COSH, 'note': 'structurally forced; reported without a prediction'}}
    out = {'config': {'V': V, 'N': N, 'T': T, 'EPS': EPS, 'SEED0': SEED0, 'dtype': str(DT), 'torch': torch.__version__, 'predictions': {'A_mean_cosh_minus_1': PRED_A_MEAN, 'B_coupling_minus_eps_sinh_eps': PRED_B_COUPLING, 'A_leading_eps2_over_2': LEAD_A, 'B_leading_minus_eps2': LEAD_B}}, 'calibration': {'nondegenerate': nondegenerate, 'kb_equiv_LS1_fails_on_A_shared': kb_equiv_1, 'kb_equiv_LS4_fails_on_B_shared': kb_equiv_4, 'kb_point_wrong_constant_rejected': kb_point, 'ok': calib_ok}, 'conditions': stats, 'contrasts': {'A_shared_minus_indep': cA, 'B_shared_minus_indep': cB, 'B_calib_shared_minus_indep': cBc}, 'statements': st, 'reported': reported}
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, 'w') as f:
            f.write(text)
    print(text)
if __name__ == '__main__':
    main()
