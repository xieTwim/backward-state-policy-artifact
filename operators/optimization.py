#!/usr/bin/env python3
'Exact enumeration of the two-parameter model in Appendix A. S means U (original); F means N (new rounding).'

import argparse
import itertools
import json
import sys
from fractions import Fraction as Fr
H = Fr(1, 2)

def l(q, gam, w):
    return H * (w * q - 1) ** 2 + 2 * (gam - Fr(3, 8)) ** 2 + (w - 1) ** 2

def J(gam, w):
    return Fr(9, 32) + 2 * (gam - H) ** 2 + (1 + gam / 2) * (w - 1) ** 2

def J_enum(gam, w):
    return gam * l(Fr(1), gam, w) + (1 - gam) * l(Fr(0), gam, w)

def gradJ(gam, w):
    return (4 * (gam - H) + H * (w - 1) ** 2, 2 * (1 + gam / 2) * (w - 1))

def outcomes(gam):
    return [(Fr(1), gam), (Fr(0), 1 - gam)]

def mean_update(rP, rW, gam, w, sampler=True):
    eg = ew = Fr(0)
    for (q, pq), (f, pf) in itertools.product(outcomes(gam), outcomes(gam)):
        p = pq * pf
        hq = w * (w * q - 1)
        gg = hq * rP(q, f, gam) / gam + 4 * (gam - Fr(3, 8)) + (w * w * (H - gam) if sampler else 0)
        gw = (w * q - 1) * rW(q, f, gam) + 2 * (w - 1)
        eg += p * gg
        ew += p * gw
    return (eg, ew)
PLUG = {'S': lambda q, f, g: g, 'R': lambda q, f, g: q, 'F': lambda q, f, g: f}
POLICIES = ['S/R', 'F/R', 'R/R', 'S/S', 'F/F', 'R/S']
FAMILY = {'r=q (realised)': lambda q, f, g: q, 'r=gamma (source)': lambda q, f, g: g, 'r=fresh': lambda q, f, g: f, 'r=0': lambda q, f, g: Fr(0), 'r=1': lambda q, f, g: Fr(1), 'r=3q-1': lambda q, f, g: 3 * q - 1, 'r=q*f': lambda q, f, g: q * f, 'r=37/100': lambda q, f, g: Fr(37, 100)}
GRID = [(Fr(a, 20), Fr(b, 10)) for a in (4, 7, 10, 13, 16) for b in (6, 9, 10, 13)]

def s(x):
    return {'exact': f'{x.numerator}/{x.denominator}' if x.denominator != 1 else str(x.numerator), 'float': float(x)}

def compute(mut=None):
    sampler = mut != 'drop-sampler'
    plug = dict(PLUG)
    fam = dict(FAMILY)
    if mut == 'shared-is-role-aware':
        fam = {k: None for k in FAMILY}
    Jf = lambda g, w: J(g, w) + (Fr(1, 1000) if mut == 'perturb-J' else 0)
    out = {'model': 'Two-parameter normalization-affine model (Appendix A)', 'grid_points': len(GRID)}
    out['closed_form_equals_enumeration'] = all((Jf(g, w) == J_enum(g, w) for g, w in GRID))
    opt = (H, Fr(1))
    out['optimum'] = {'gamma': s(opt[0]), 'w': s(opt[1]), 'J': s(J(*opt))}
    out['optimum_is_grid_minimum'] = all((J(g, w) >= J(*opt) for g, w in GRID))
    dev = [max((abs(a - b) for a, b in zip(mean_update(plug['S'], plug['R'], g, w, sampler), gradJ(g, w)))) for g, w in GRID]
    out['role_aware_max_abs_bias_on_grid'] = s(max(dev))
    at = {}
    for pol in POLICIES:
        pP, pW = pol.split('/')
        eg, ew = mean_update(plug[pP], plug[pW], *opt, sampler)
        at[pol] = {'g_gamma': s(eg), 'g_w': s(ew), 'stationary': eg == 0 and ew == 0}
    out['mean_update_at_optimum'] = at
    rows, form_ok, none_stationary = ({}, True, True)
    for nm, rf in fam.items():
        if rf is None:
            eg, ew = mean_update(plug['S'], plug['R'], *opt, sampler)
            u = sum((pq * pf * (q - 1) * q for (q, pq), (f, pf) in itertools.product(outcomes(H), outcomes(H))))
        else:
            eg, ew = mean_update(rf, rf, *opt, sampler)
            u = sum((pq * pf * (q - 1) * rf(q, f, H) for (q, pq), (f, pf) in itertools.product(outcomes(H), outcomes(H))))
        form_ok &= eg == 2 * u + H and ew == u
        none_stationary &= not (eg == 0 and ew == 0)
        rows[nm] = {'u': s(u), 'g_gamma': s(eg), 'g_w': s(ew)}
    out['shared_family'] = {'members': len(fam), 'rows': rows, 'form_2u_plus_half_u': form_ok, 'no_member_stationary': none_stationary}
    out['universal_system_inconsistent'] = Fr(0) != Fr(-1, 4)
    rr = (Fr(1, 3), Fr(1))
    eg, ew = mean_update(plug['R'], plug['R'], *rr, sampler)
    out['rr_stationary_point'] = {'gamma': s(rr[0]), 'w': s(rr[1]), 'mean_update_is_zero': eg == 0 and ew == 0, 'excess_J': s(J(*rr) - J(*opt))}
    return out

def verdicts(o):
    return {'V1 closed form = enumeration': o['closed_form_equals_enumeration'], 'V2 optimum (1/2,1) is the grid minimum': o['optimum_is_grid_minimum'], 'V3 role-aware S/R exactly unbiased on the grid': o['role_aware_max_abs_bias_on_grid']['exact'] == '0', 'V4 S/R and F/R stationary at the optimum': o['mean_update_at_optimum']['S/R']['stationary'] and o['mean_update_at_optimum']['F/R']['stationary'], 'V5 R/R, S/S, F/F, R/S not stationary': not any((o['mean_update_at_optimum'][p]['stationary'] for p in ('R/R', 'S/S', 'F/F', 'R/S'))), 'V6 shared family obeys (2u+1/2, u) and none is stationary': o['shared_family']['form_2u_plus_half_u'] and o['shared_family']['no_member_stationary'], 'V7 R/R stationary at (1/3, 1) with excess 1/18': o['rr_stationary_point']['mean_update_is_zero'] and o['rr_stationary_point']['excess_J']['exact'] == '1/18'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        ok = True
        base = verdicts(compute())
        ok &= all(base.values())
        print(f"  {('ok' if all(base.values()) else 'FAIL')}   the registered model passes all {len(base)} verdicts")
        for mut, must_fail in (('drop-sampler', 'V3 role-aware S/R exactly unbiased on the grid'), ('shared-is-role-aware', 'V6 shared family obeys (2u+1/2, u) and none is stationary'), ('perturb-J', 'V1 closed form = enumeration')):
            v = verdicts(compute(mut))
            caught = not v[must_fail]
            ok &= caught
            print(f"  {('ok' if caught else 'FAIL')}   mutation {mut}: {must_fail!r} -> {v[must_fail]}")
        print('OPTIMIZATION_SELFTEST', 'PASS' if ok else 'FAIL')
        return 0 if ok else 1
    o = compute()
    v = verdicts(o)
    for k, x in v.items():
        print(f"  {('ok' if x else 'FAIL')}   {k}")
    if not all(v.values()):
        print('OPTIMIZATION FAIL — nothing written')
        return 1
    o['verdicts'] = v
    if a.json:
        with open(a.json, 'x') as fh:
            json.dump(o, fh, indent=1)
            fh.write('\n')
        print('wrote', a.json)
    print('OPTIMIZATION PASS')
    return 0
if __name__ == '__main__':
    sys.exit(main())
