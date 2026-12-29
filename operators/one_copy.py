#!/usr/bin/env python3
'Exact null-cell and one-copy Jacobian checks for Appendix A.'

import argparse
import itertools
import json
import os
import sys
from fractions import Fraction as Q
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_enumeration import ARMS, dot, gram, jac, matvec, moments, outcomes, nonzeroS, nonzeroV, run_arm, two_copy_operator, kind_of, check, FAIL, fmt
EPS = Q(1, 8)

def sym_outcomes(n, eps=EPS):
    out = []
    for combo in itertools.product([eps, -eps], repeat=n):
        out.append((list(combo), Q(1, 2) ** n))
    return out

def simplex_outcomes(eps=EPS):
    return [([eps, -eps], Q(1, 2)), ([-eps, eps], Q(1, 2))]

def expect_sites(p, V, outs, piV, Jh, k=0):
    n, d = (len(p), len(V[0]))
    EV = [[Q(0)] * d for _ in range(n)]
    ES = [Q(0)] * n
    pwV = pwS = False
    Jref = jac(p)
    for r, w in outs:
        pq = [p[j] + r[j] for j in range(n)]
        h = [sum((pq[j] * V[j][c] for j in range(n)), Q(0)) for c in range(d)]
        dp = [dot(V[j], h) for j in range(n)]
        for extras in itertools.product(outs, repeat=k) if k else [()]:
            we = w
            el = []
            for eo, ew in extras:
                we *= ew
                el.append(eo)
            pv, JH = (piV(p, r, el), Jh(p, r, el))
            for j in range(n):
                c = pv[j] - pq[j]
                if c:
                    for cc in range(d):
                        if c * h[cc]:
                            pwV = True
                        EV[j][cc] += we * c * h[cc]
            dS = matvec([[JH[i][j] - Jref[i][j] for j in range(n)] for i in range(n)], dp)
            for i in range(n):
                if dS[i]:
                    pwS = True
                ES[i] += we * dS[i]
    return (EV, ES, pwV, pwS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json')
    args = ap.parse_args()
    out = {'checks': {}}
    print('=== X1  null cell: Gp = 0 and diag(G) = tr(G) p ===')
    p1 = [Q(1, 2), Q(1, 2)]
    V1 = [[Q(1)], [Q(-1)]]
    G1, g1 = (gram(V1), [dot(v, v) for v in V1])
    Gp1 = matvec(G1, p1)
    trG = sum(g1, Q(0))
    geom = not nonzeroS(Gp1) and all((g1[i] == trG * p1[i] for i in range(2)))
    check('X1a the fixture has Gp = 0 and diag(G) = tr(G) p', geom, f'Gp={fmt(Gp1)} g={fmt(g1)} trG*p={fmt([trG * x for x in p1])}')
    o1 = sym_outcomes(2)
    EV, ES, pwV, pwS = expect_sites(p1, V1, o1, ARMS['POLICY-REPLAY']['piV'], ARMS['POLICY-REPLAY']['Jh'])
    check('X1b POLICY-REPLAY has ZERO mean defect at BOTH sites here ', not nonzeroV(EV) and (not nonzeroS(ES)), f'E[dS]={fmt(ES)}  S-site zero is {kind_of(nonzeroS(ES), pwS)}')
    check('X1c and that zero is CANCELLING, not analytic -- the defect is nonzero per outcome', kind_of(nonzeroS(ES), pwS) == 'CANCELLING')
    V1b = [[Q(1)], [Q(2)]]
    EVb, ESb, _, _ = expect_sites(p1, V1b, o1, ARMS['POLICY-REPLAY']['piV'], ARMS['POLICY-REPLAY']['Jh'])
    check('X1d control: break the antisymmetry of V and the S-site defect returns', nonzeroS(ESb), fmt(ESb))
    out['checks']['X1'] = {'Gp': [str(x) for x in Gp1], 'g': [str(x) for x in g1], 'ES_replay': [str(x) for x in ES], 'ES_kind': kind_of(nonzeroS(ES), pwS), 'ES_control_asymmetric_V': [str(x) for x in ESb]}
    print('\n=== X2  ONE auxiliary copy suffices  ===')
    for cell, p, V in (('A', [Q(2, 5), Q(1, 4), Q(1, 5), Q(3, 20)], [[Q(1), Q(0), Q(2)], [Q(0), Q(1), Q(-1)], [Q(2), Q(-1), Q(1)], [Q(3), Q(1), Q(0)]]),):
        for qk in ('SR', 'SYM'):
            outs = outcomes(qk, p, Q(1, 8))
            n = len(p)
            _, m2, _ = moments(outs, n)
            s2 = [m2[i][i] for i in range(n)]

            def J_varcorr(p_, r_, e_, s2=s2, n=n):
                a = [p_[j] + e_[0][j] for j in range(n)]
                J = jac(a)
                return [[J[i][j] + (s2[i] if i == j else Q(0)) for j in range(n)] for i in range(n)]

            def J_lap(p_, r_, e_, n=n):
                a = [p_[j] + e_[0][j] for j in range(n)]
                sa = sum(a, Q(0))
                return [[(a[i] * sa if i == j else Q(0)) - a[i] * a[j] for j in range(n)] for i in range(n)]
            for nm, Jh in (('varcorr', J_varcorr), ('J_lap', J_lap)):
                EV, ES, pwV, pwS = expect_sites(p, V, outs, ARMS['POLICY-REPLAY']['piV'], Jh, k=1)
                kd = kind_of(nonzeroS(ES), pwS)
                check(f'X2 {cell}/{qk} {nm}: one fresh copy gives a CANCELLING zero at the S-site', not nonzeroS(ES) and kd == 'CANCELLING', f'E[dS]={fmt(ES)} kind={kd}')
                out['checks'].setdefault('X2', {})[f'{cell}/{qk}/{nm}'] = {'ES': [str(x) for x in ES], 'kind': kd}
            outs1 = outs
            rowsum_ok = True
            for r, w in outs1:
                JL = J_lap(p, r, [r])
                for i in range(n):
                    if sum(JL[i], Q(0)) != 0:
                        rowsum_ok = False
            check(f'X2 {cell}/{qk} J_lap has EXACT zero row sums in every outcome', rowsum_ok)
    out['failures'] = FAIL
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=1, sort_keys=True)
        print(f'\nwrote {args.json}')
    print(f"\n{('ALL X-CHECKS RESOLVED' if not FAIL else 'FAILURES: ' + ', '.join(FAIL))}")
    return 1 if FAIL else 0
if __name__ == '__main__':
    sys.exit(main())
