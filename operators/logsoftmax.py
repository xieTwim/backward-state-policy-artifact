#!/usr/bin/env python3
'Native PyTorch log-softmax backward experiment with symmetric error amplitude 0.1 (Appendix D). Includes the null that misses and the predicted calibration miss.'

from __future__ import annotations
import argparse
import json
import math
import torch
V = 128
N = 64
T = 4096
EPS = 0.1
SEED0 = 192000
DT = torch.float64
COSH = math.cosh(EPS)
PRED_A_MEAN = COSH - 1.0
PRED_B_COUPLING = -EPS * math.sinh(EPS)
LOG_COSH = math.log(COSH)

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
    nullish = lambda c, ref: c['z'] < 2.0 and abs(c['m']) < 0.05 * abs(ref)
    nondegenerate = all((x > 0 for x in (cB['se'], abs(cB['m']), stats['A_shared']['se'], abs(stats['A_shared']['m']), stats['B_shared']['se'], abs(stats['B_shared']['m']))))
    kb1 = nondegenerate and (not nullish(cB, cB['m'])) and (cB['z'] >= 2.0)
    kb4 = nondegenerate and (not nullish(stats['B_shared'], stats['A_shared']['m'])) and (stats['B_shared']['z'] >= 2.0) and (abs(stats['B_shared']['m']) >= 0.05 * abs(stats['A_shared']['m']))
    calib_ok = kb1 and kb4
    st = {}
    if calib_ok:
        st['LS1_A_COUPLING_NULL'] = {'fires': cA['z'] < 2.0 and abs(cA['m']) < 0.05 * abs(cB['m']), 'contrast_A': cA, 'contrast_B_for_scale': cB['m']}
        st['LS2_A_MEAN_POINT'] = {'fires': abs(stats['A_shared']['m'] / PRED_A_MEAN - 1.0) < 0.02 and stats['A_shared']['z'] > 5.0, 'measured': stats['A_shared']['m'], 'predicted': PRED_A_MEAN, 'rel_err': stats['A_shared']['m'] / PRED_A_MEAN - 1.0, 'z': stats['A_shared']['z']}
        st['LS3_B_COUPLING_POINT'] = {'fires': abs(cB['m'] / PRED_B_COUPLING - 1.0) < 0.05 and cB['z'] > 5.0, 'measured': cB['m'], 'predicted': PRED_B_COUPLING, 'rel_err': cB['m'] / PRED_B_COUPLING - 1.0, 'z': cB['z']}
        st['LS4_B_MEAN_NULL'] = {'fires': stats['B_indep']['z'] < 2.0 and abs(stats['B_indep']['m']) < 0.05 * abs(stats['A_shared']['m']), 'B_indep': stats['B_indep'], 'A_shared_for_scale': stats['A_shared']['m']}
        st['LS5_CALIBRATION'] = {'fires_A': stats['A_calib_indep']['z'] < 2.0 and abs(stats['A_calib_indep']['m']) < 0.05 * abs(stats['A_shared']['m']), 'fires_B_contrast': cBc['z'] < 2.0 and abs(cBc['m']) < 0.05 * abs(cB['m']), 'A_calib_indep': stats['A_calib_indep'], 'B_calib_contrast': cBc, 'note': 'the B half is predicted to miss (mean certificate vs covariance defect)'}
        st['LS6_REAL_BF16_IDENTITY'] = {'fires': abs(stats['REAL_A']['m'] / stats['REAL_A_identity']['m'] - 1.0) < 0.01 and abs(stats['REAL_A_identity']['m']) > 0.0, 'native_statistic': stats['REAL_A']['m'], 'realized_identity': stats['REAL_A_identity']['m'], 'rel_err': stats['REAL_A']['m'] / stats['REAL_A_identity']['m'] - 1.0}
    out = {'config': {'V': V, 'N': N, 'T': T, 'EPS': EPS, 'SEED0': SEED0, 'dtype': str(DT), 'torch': torch.__version__, 'predictions': {'A_mean_cosh_minus_1': PRED_A_MEAN, 'B_coupling_minus_eps_sinh_eps': PRED_B_COUPLING}}, 'calibration': {'known_bad_LS1_null_fails_on_B': kb1, 'known_bad_LS4_null_fails_on_A_shared': kb4, 'ok': calib_ok}, 'conditions': stats, 'contrasts': {'A_shared_minus_indep': cA, 'B_shared_minus_indep': cB, 'B_calib_shared_minus_indep': cBc}, 'statements': st}
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, 'w') as f:
            f.write(text)
    print(text)
if __name__ == '__main__':
    main()
