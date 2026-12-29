#!/usr/bin/env python3
'Exact attention-row enumeration for Appendix A. POLICY-ROLE = U/R, POLICY-REPLAY = R/R, POLICY-IDEAL = U/U, POLICY-REFRESH = N/N, POLICY-SWAP = R/U.'

import argparse
import itertools
import json
import sys
from fractions import Fraction as Q
FAIL = []
RESULTS = {}

def check(name, ok, detail=''):
    print(f"{('PASS' if ok else 'FAIL')} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)
    return ok

def vadd(u, v):
    return [a + b for a, b in zip(u, v)]

def vsub(u, v):
    return [a - b for a, b in zip(u, v)]

def vscale(c, u):
    return [c * a for a in u]

def dot(u, v):
    return sum((a * b for a, b in zip(u, v)), Q(0))

def matvec(M, v):
    return [dot(row, v) for row in M]

def gram(V):
    return [[dot(a, b) for b in V] for a in V]

def jac(x):
    n = len(x)
    return [[(x[i] if i == j else Q(0)) - x[i] * x[j] for j in range(n)] for i in range(n)]

def two_copy_operator(a, b):
    n = len(a)
    half = Q(1, 2)
    return [[(half * (a[i] + b[i]) if i == j else Q(0)) - half * (a[i] * b[j] + b[i] * a[j]) for j in range(n)] for i in range(n)]
CELLS = {'A': {'p': [Q(2, 5), Q(1, 4), Q(1, 5), Q(3, 20)], 'V': [[Q(1), Q(0), Q(2)], [Q(0), Q(1), Q(-1)], [Q(2), Q(-1), Q(1)], [Q(3), Q(1), Q(0)]], 'delta': Q(1, 8)}, 'B': {'p': [Q(1, 2), Q(3, 10), Q(1, 5)], 'V': [[Q(1), Q(1)], [Q(2), Q(-1)], [Q(0), Q(3)]], 'delta': Q(1, 6)}}
EPS_SYM = Q(1, 8)

def outcomes(kind, p, delta):
    n = len(p)
    if kind == 'EXACT':
        return [([Q(0)] * n, Q(1))]
    if kind == 'SYM':
        per = [[(EPS_SYM, Q(1, 2)), (-EPS_SYM, Q(1, 2))] for _ in range(n)]
    elif kind == 'SR':
        per = []
        for pj in p:
            t = pj / delta
            f = Q(int(t.numerator // t.denominator))
            u = t - f
            up, down = (delta * (f + 1) - pj, delta * f - pj)
            per.append([(up, u), (down, Q(1) - u)])
    else:
        raise ValueError(kind)
    out = []
    for combo in itertools.product(*per):
        w = Q(1)
        for _, wj in combo:
            w *= wj
        if w != 0:
            out.append(([rj for rj, _ in combo], w))
    return out

def moments(outs, n):
    m1 = [Q(0)] * n
    m2 = [[Q(0)] * n for _ in range(n)]
    m3 = [Q(0)] * n
    for r, w in outs:
        for i in range(n):
            m1[i] += w * r[i]
            m3[i] += w * r[i] ** 3
            for j in range(n):
                m2[i][j] += w * r[i] * r[j]
    return (m1, m2, m3)

def _pq(p, r):
    return vadd(p, r)
ARMS = {'POLICY-REPLAY': dict(k=0, piV=lambda p, r, e: _pq(p, r), Jh=lambda p, r, e: jac(_pq(p, r))), 'POLICY-REFRESH': dict(k=1, piV=lambda p, r, e: _pq(p, e[0]), Jh=lambda p, r, e: jac(_pq(p, e[0]))), 'POLICY-IDEAL': dict(k=0, piV=lambda p, r, e: list(p), Jh=lambda p, r, e: jac(p)), 'POLICY-ROLE': dict(k=0, piV=lambda p, r, e: _pq(p, r), Jh=lambda p, r, e: jac(p)), 'POLICY-SWAP': dict(k=0, piV=lambda p, r, e: list(p), Jh=lambda p, r, e: jac(_pq(p, r))), 'POLICY-2COPY': dict(k=2, piV=lambda p, r, e: _pq(p, r), Jh=lambda p, r, e: two_copy_operator(_pq(p, e[0]), _pq(p, e[1]))), 'CAL-1COPY': dict(k=1, piV=lambda p, r, e: _pq(p, r), Jh=lambda p, r, e: jac(_pq(p, e[0]))), 'CAL-REUSE': dict(k=1, piV=lambda p, r, e: _pq(p, r), Jh=lambda p, r, e: two_copy_operator(_pq(p, r), _pq(p, e[0])))}

def run_arm(arm, p, V, outs, mutation=None):
    n, d = (len(p), len(V[0]))
    spec = ARMS[arm]
    piV, Jh, k = (spec['piV'], spec['Jh'], spec['k'])
    if mutation == 'M1' and arm == 'POLICY-ROLE':
        piV = lambda p_, r_, e_: list(p_)
    if mutation == 'M2' and arm == 'POLICY-ROLE':
        Jh = lambda p_, r_, e_: jac(_pq(p_, r_))
    if mutation == 'M5' and arm == 'POLICY-2COPY':
        Jh = lambda p_, r_, e_: two_copy_operator(_pq(p_, e_[0]), _pq(p_, e_[0]))
    if mutation == 'M6' and arm == 'POLICY-REFRESH':
        piV = lambda p_, r_, e_: _pq(p_, r_)
        Jh = lambda p_, r_, e_: jac(_pq(p_, r_))
    EV = [[Q(0)] * d for _ in range(n)]
    ES = [Q(0)] * n
    ptwiseV = ptwiseS = False
    Jref = jac(p)
    for r, w in outs:
        pq = _pq(p, r)
        h = [sum((pq[j] * V[j][c] for j in range(n)), Q(0)) for c in range(d)]
        dp = [dot(V[j], h) for j in range(n)]
        vref = pq if mutation != 'M4' else list(p)
        for extras in itertools.product(outs, repeat=k) if k else [()]:
            we = w
            elist = []
            for eo, ew in extras:
                we *= ew
                elist.append(eo)
            pv = piV(p, r, elist)
            JH = Jh(p, r, elist)
            for j in range(n):
                c = pv[j] - vref[j]
                if c:
                    for cc in range(d):
                        if c * h[cc]:
                            ptwiseV = True
                        EV[j][cc] += we * c * h[cc]
            dS = matvec([[JH[i][j] - Jref[i][j] for j in range(n)] for i in range(n)], dp)
            for i in range(n):
                if dS[i]:
                    ptwiseS = True
                ES[i] += we * dS[i]
    return (EV, ES, ptwiseV, ptwiseS)

def kind_of(E_nonzero, pointwise_nonzero):
    if E_nonzero:
        return 'DEFECT'
    return 'CANCELLING' if pointwise_nonzero else 'ANALYTIC'

def closed_forms(p, V, G, g, sigma2, mu3):
    n, d = (len(p), len(V[0]))
    T = sum((g[k] * sigma2[k] for k in range(n)), Q(0))
    Gp = matvec(G, p)
    DsGp = [sigma2[i] * Gp[i] for i in range(n)]
    gs = [g[i] * sigma2[i] for i in range(n)]
    gm = [g[i] * mu3[i] for i in range(n)]
    S_replay = [gs[i] - T * p[i] - 2 * DsGp[i] - gm[i] for i in range(n)]
    S_refresh = [-DsGp[i] for i in range(n)]
    V_refresh = [[-sigma2[j] * V[j][c] for c in range(d)] for j in range(n)]
    S_reuse = [Q(1, 2) * (gs[i] - T * p[i] - DsGp[i]) for i in range(n)]
    zeroV = [[Q(0)] * d for _ in range(n)]
    zeroS = [Q(0)] * n
    return dict(S_replay=S_replay, S_refresh=S_refresh, V_refresh=V_refresh, S_reuse=S_reuse, zeroV=zeroV, zeroS=zeroS, gm=gm, T=T, Gp=Gp)

def eqV(A, B):
    return all((A[j][c] == B[j][c] for j in range(len(A)) for c in range(len(A[0]))))

def eqS(a, b):
    return all((x == y for x, y in zip(a, b)))

def nonzeroV(A):
    return any((x != 0 for row in A for x in row))

def nonzeroS(a):
    return any((x != 0 for x in a))

def fmt(v):
    return '[' + ', '.join((str(x) for x in v)) + ']'

def run_cell(cell, kind, verbose=True):
    fx = CELLS[cell]
    p, V, delta = (fx['p'], fx['V'], fx['delta'])
    n = len(p)
    outs = outcomes(kind, p, delta)
    G, g = (gram(V), [dot(v, v) for v in V])
    m1, m2, m3 = moments(outs, n)
    cf = closed_forms(p, V, G, g, [m2[i][i] for i in range(n)], m3)
    w_tot = sum((w for _, w in outs), Q(0))
    check(f'{cell}/{kind} Z0 weights sum to 1', w_tot == 1, f'sum={w_tot}')
    check(f'{cell}/{kind} Z1 store is unbiased (E[r]=0)', all((x == 0 for x in m1)), fmt(m1))
    check(f'{cell}/{kind} Z2 residual uncorrelated across j', all((m2[i][j] == 0 for i in range(n) for j in range(n) if i != j)))
    res, cls = ({}, {})
    for arm in ARMS:
        EV, ES, pv, ps = run_arm(arm, p, V, outs)
        res[arm] = (EV, ES)
        cls[arm] = {'V': kind_of(nonzeroV(EV), pv), 'S': kind_of(nonzeroS(ES), ps)}
        if verbose:
            print(f"  {cell}/{kind} {arm:15s} V:{cls[arm]['V']:10s} S:{cls[arm]['S']:10s} E[dS]={fmt(ES)}")
    return dict(cell=cell, kind=kind, p=p, V=V, G=G, g=g, sigma2=[m2[i][i] for i in range(n)], mu3=m3, cf=cf, res=res, cls=cls, n=n, d=len(V[0]), outs=outs)

def statements(ctx):
    cell, kind, cf, res = (ctx['cell'], ctx['kind'], ctx['cf'], ctx['res'])
    tag = f'{cell}/{kind}'
    verdict = {}
    EV, ES = res['POLICY-REPLAY']
    verdict['D1'] = check(f'{tag} D1 REPLAY: V exactly 0, S = (i) != 0', not nonzeroV(EV) and eqS(ES, cf['S_replay']) and nonzeroS(ES), f'S={fmt(ES)}')
    EV, ES = res['POLICY-REFRESH']
    verdict['D2'] = check(f'{tag} D2 REFRESH: both sites = (ii) and both NONZERO', eqV(EV, cf['V_refresh']) and eqS(ES, cf['S_refresh']) and nonzeroV(EV) and nonzeroS(ES))
    EV, ES = res['POLICY-IDEAL']
    verdict['D3'] = check(f'{tag} D3 IDEAL: V = -sigma2_j V_j != 0, S exactly 0', eqV(EV, cf['V_refresh']) and nonzeroV(EV) and (not nonzeroS(ES)))
    EV, ES = res['POLICY-ROLE']
    verdict['D4'] = check(f'{tag} D4 ROLE-AWARE: both sites exactly 0', not nonzeroV(EV) and (not nonzeroS(ES)))
    EV, ES = res['POLICY-SWAP']
    verdict['D5'] = check(f'{tag} D5 SWAP: V = (ii) != 0 and S = (i) != 0', eqV(EV, cf['V_refresh']) and eqS(ES, cf['S_replay']) and nonzeroV(EV) and nonzeroS(ES))
    EV, ES = res['POLICY-2COPY']
    verdict['D6'] = check(f'{tag} D6 2COPY: both sites exactly 0', not nonzeroV(EV) and (not nonzeroS(ES)))
    EV, ES = res['CAL-1COPY']
    verdict['D7'] = check(f'{tag} D7 CAL-1COPY: S = -D_sigma G p != 0 (one fresh copy is NOT enough)', eqS(ES, cf['S_refresh']) and nonzeroS(ES))
    EV, ES = res['CAL-REUSE']
    verdict['D8'] = check(f"{tag} D8 CAL-REUSE: S = (viii) != 0 (D6's zero is not tautological)", eqS(ES, cf['S_reuse']) and nonzeroS(ES))
    EVr, ESr = res['POLICY-REPLAY']
    EVf, ESf = res['POLICY-REFRESH']
    naive_holds = not nonzeroV(EVf) and (not nonzeroS(ESf))
    verdict['D10'] = check(f'{tag} D10 DESIGNED MISS refuted: refresh-everywhere does NOT remove the defect', not naive_holds and (not nonzeroV(EVr)) and nonzeroS(ESf) and nonzeroV(EVf), 'V went 0 -> nonzero, S stayed nonzero')
    return verdict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json')
    args = ap.parse_args()
    out = {'cells': {}}
    ctxs = {}
    for cell in ('A', 'B'):
        for kind in ('SR', 'SYM'):
            print(f'\n=== cell {cell}, quantiser {kind} ===')
            ctx = run_cell(cell, kind)
            ctxs[cell, kind] = ctx
            v = statements(ctx)
            out['cells'][f'{cell}/{kind}'] = {'sigma2': [str(x) for x in ctx['sigma2']], 'mu3': [str(x) for x in ctx['mu3']], 'g': [str(x) for x in ctx['g']], 'T': str(ctx['cf']['T']), 'S_replay': [str(x) for x in ctx['cf']['S_replay']], 'S_refresh': [str(x) for x in ctx['cf']['S_refresh']], 'S_reuse': [str(x) for x in ctx['cf']['S_reuse']], 'g_mu3': [str(x) for x in ctx['cf']['gm']], 'measured': {a: {'EV': [[str(x) for x in row] for row in ctx['res'][a][0]], 'ES': [str(x) for x in ctx['res'][a][1]]} for a in ARMS}, 'statements': v, 'zero_kind': ctx['cls'], 'n_outcomes': len(ctx['outs'])}
    print('\n=== D9 zero-noise control (r == 0) ===')
    ok9 = True
    for cell in ('A', 'B'):
        fx = CELLS[cell]
        outs = outcomes('EXACT', fx['p'], fx['delta'])
        for arm in ARMS:
            EV, ES, _pv, _ps = run_arm(arm, fx['p'], fx['V'], outs)
            if nonzeroV(EV) or nonzeroS(ES):
                ok9 = False
                print(f'  nonzero in {cell}/{arm}')
    out['D9'] = check('D9 zero-noise control: every arm exactly 0 at both sites', ok9)
    print('\n=== D11 third-moment term ===')
    gmA_sr = ctxs['A', 'SR']['cf']['gm']
    gmA_sym = ctxs['A', 'SYM']['cf']['gm']
    gmB_sr = ctxs['B', 'SR']['cf']['gm']
    mixed = any((x > 0 for x in gmA_sr)) and any((x < 0 for x in gmA_sr))
    out['D11'] = check('D11 g*mu3 is 0 under SYM, nonzero with MIXED SIGNS under SR', all((x == 0 for x in gmA_sym)) and nonzeroS(gmA_sr) and mixed and nonzeroS(gmB_sr), f'A/SR g*mu3={fmt(gmA_sr)}')
    print('\n=== mutation suite ===')
    mut = {}
    for cell in ('A', 'B'):
        fx = CELLS[cell]
        p, V = (fx['p'], fx['V'])
        for kind in ('SR', 'SYM'):
            outs = outcomes(kind, p, fx['delta'])
            cf = ctxs[cell, kind]['cf']
            tag = f'{cell}/{kind}'
            EV, ES, _pv, _ps = run_arm('POLICY-ROLE', p, V, outs, mutation='M1')
            mut[f'{tag}/M1'] = check(f'{tag} M1 flips D4 (role-aware with p at the V-site)', nonzeroV(EV) and eqV(EV, cf['V_refresh']))
            EV, ES, _pv, _ps = run_arm('POLICY-ROLE', p, V, outs, mutation='M2')
            mut[f'{tag}/M2'] = check(f'{tag} M2 flips D4 (role-aware with J(p_q) at the S-site)', nonzeroS(ES) and eqS(ES, cf['S_replay']))
            EV, ES, _pv, _ps = run_arm('POLICY-REPLAY', p, V, outs)
            m3_pred = [cf['S_replay'][i] + cf['gm'][i] for i in range(len(p))]
            flips = not eqS(ES, m3_pred)
            mut[f'{tag}/M3'] = check(f'{tag} M3 dropping g*mu3 from (i) must MISS under SR and HOLD under SYM', flips if kind == 'SR' else not flips)
            EV, ES, _pv, _ps = run_arm('POLICY-REPLAY', p, V, outs, mutation='M4')
            mut[f'{tag}/M4'] = check(f"{tag} M4 flips D1's V-site zero (reference operand p instead of p_q)", nonzeroV(EV))
            EV, ES, _pv, _ps = run_arm('POLICY-2COPY', p, V, outs, mutation='M5')
            mut[f'{tag}/M5'] = check(f'{tag} M5 flips D6 (the same copy twice is CAL-1COPY)', nonzeroS(ES) and eqS(ES, cf['S_refresh']))
            EV, ES, _pv, _ps = run_arm('POLICY-REFRESH', p, V, outs, mutation='M6')
            mut[f'{tag}/M6'] = check(f'{tag} M6 flips D2 (refresh drawn from the consumed stream)', not nonzeroV(EV) and eqS(ES, cf['S_replay']))
    out['mutations'] = mut
    rep = {}
    for (cell, kind), ctx in ctxs.items():
        a = sum((abs(x) for x in ctx['cf']['S_replay']))
        b = sum((abs(x) for x in ctx['cf']['S_refresh']))
        rep[f'{cell}/{kind}'] = {'L1_S_replay': str(a), 'L1_S_refresh': str(b), 'ratio_refresh_over_replay': float(b / a) if a else None}
    out['reported'] = rep
    print('\n=== reported (no verdict) ===')
    for k, v in rep.items():
        print(f"  {k} L1(S refresh)/L1(S replay) = {v['ratio_refresh_over_replay']}")
    out['failures'] = FAIL
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=1, sort_keys=True)
        print(f'\nwrote {args.json}')
    print(f"\n{('ALL RESOLVED AS FROZEN' if not FAIL else 'FAILURES: ' + ', '.join(FAIL))}")
    return 1 if FAIL else 0
if __name__ == '__main__':
    sys.exit(main())
