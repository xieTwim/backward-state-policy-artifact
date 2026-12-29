#!/usr/bin/env python3
"""Exact first derivatives of the enumerated attention update (Appendix A).
Fractions and dual numbers compute both blocks of d(beta), where beta = m_R/R - m_U/R.
"""
import argparse
import itertools
import json
from fractions import Fraction as Q
NC = False

FIX = {'A': ([Q(2, 5), Q(1, 4), Q(1, 5), Q(3, 20)], [[Q(1), Q(0), Q(2)], [Q(0), Q(1), Q(-1)], [Q(2), Q(-1), Q(1)], [Q(3), Q(1), Q(0)]]), 'B': ([Q(1, 2), Q(3, 10), Q(1, 5)], [[Q(1), Q(1)], [Q(2), Q(-1)], [Q(0), Q(3)]]), 'NULL': ([Q(1, 2), Q(1, 2)], [[Q(1)], [Q(-1)]])}
EPS = Q(1, 8)
LAWS = ('SYM_INDEP', 'SYM_DEP')

class Dual:
    """a + b*e with e^2 = 0 over Fraction: an exact first derivative of any polynomial expression."""
    __slots__ = ('a', 'b')

    def __init__(self, a, b=Q(0)):
        self.a, self.b = (a, b)

    @staticmethod
    def lift(x):
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(s, o):
        o = Dual.lift(o)
        return Dual(s.a + o.a, s.b + o.b)
    __radd__ = __add__

    def __sub__(s, o):
        o = Dual.lift(o)
        return Dual(s.a - o.a, s.b - o.b)

    def __rsub__(s, o):
        return Dual.lift(o) - s

    def __neg__(s):
        return Dual(-s.a, -s.b)

    def __mul__(s, o):
        o = Dual.lift(o)
        return Dual(s.a * o.a, s.a * o.b + s.b * o.a)
    __rmul__ = __mul__

def val(x):
    return x.a if isinstance(x, Dual) else x

def der(x):
    return x.b if isinstance(x, Dual) else Q(0)

def law(name, pj, grid=None):
    if name == 'SYM_INDEP':
        return [(EPS, Q(1, 2)), (-EPS, Q(1, 2))]
    if name == 'SYM_DEP':
        return [(pj * Q(1, 4), Q(1, 2)), (-(pj * Q(1, 4)), Q(1, 2))]
    D, k = grid
    f = pj * (1 / D) - k
    return [(D * (1 - f), f), (-(D * f), 1 - f)]

def outcomes(name, p, grids):
    per = [law(name, p[j], grids[j]) for j in range(len(p))]
    out = []
    for combo in itertools.product(*per):
        w = Q(1)
        for _, wj in combo:
            w = w * wj
        out.append(([rj for rj, _ in combo], w))
    return out

def jacm(x):
    n = len(x)
    return [[(x[i] if i == j else Q(0)) - x[i] * x[j] for j in range(n)] for i in range(n)]

def fields(name, p, V, grids, policy):
    """Exact mean field (E[dS] (n), E[dV] (n x d)) of `policy` and F_eps = E[1/2 |V^T q|^2]."""
    n, d = (len(p), len(V[0]))
    ES = [Q(0)] * n
    EV = [[Q(0)] * d for _ in range(n)]
    F = Q(0)
    Jp = jacm(p)
    for r, w in outcomes(name, p, grids):
        q = [p[j] + r[j] for j in range(n)]
        h = [sum((q[j] * V[j][c] for j in range(n)), Q(0)) for c in range(d)]
        dp = [sum((V[j][c] * h[c] for c in range(d)), Q(0)) for j in range(n)]
        use_q = policy == 'REPLAY' and (not NC)
        Jop = jacm(q) if use_q else Jp
        for i in range(n):
            ES[i] = ES[i] + w * sum((Jop[i][k] * dp[k] for k in range(n)), Q(0))
        for j in range(n):
            for c in range(d):
                EV[j][c] = EV[j][c] + w * q[j] * h[c]
        F = F + w * Q(1, 2) * sum((hc * hc for hc in h), Q(0))
    return (ES, EV, F)

def derivs(name, p0, V0, grids, policy):
    """Every first derivative of the enumerated field at (p0, V0): d/dV_jc by seeding V_jc; d/ds_k by seeding
    p with the simplex-tangent direction dp/ds_k = J(p0)[:, k] (the law follows p through the seed)."""
    n, d = (len(p0), len(V0[0]))
    Jp0 = jacm(p0)
    base = fields(name, p0, V0, grids, policy)
    dV, ds = ({}, {})
    for j in range(n):
        for c in range(d):
            V = [[Dual(V0[a][b], Q(1) if (a, b) == (j, c) else Q(0)) for b in range(d)] for a in range(n)]
            ES, EV, F = fields(name, p0, V, grids, policy)
            dV[j, c] = ([der(x) for x in ES], [[der(x) for x in row] for row in EV], der(F))
    for k in range(n):
        p = [Dual(p0[m], Jp0[m][k]) for m in range(n)]
        ES, EV, F = fields(name, p, V0, grids, policy)
        ds[k] = ([der(x) for x in ES], [[der(x) for x in row] for row in EV], der(F))
    return (base, dV, ds)

def sigma2_prime(name, p0, grids):
    """d sigma^2_j / d p_j, exact, from the law itself."""
    out = []
    for j in range(len(p0)):
        s2 = Q(0)
        for r, w in law(name, Dual(p0[j], Q(1)), grids[j]):
            s2 = s2 + w * r * r
        out.append(der(s2))
    return out

def maxabs(vals):
    return max((abs(v) for v in vals), default=Q(0))

def one_form(name, fx, grids=None):
    """Everything about beta = m_REPLAY - m_ROLE at one (law, fixture)."""
    p0, V0 = FIX[fx]
    n, d = (len(p0), len(V0[0]))
    grids = grids or [None] * n
    (ESr, EVr, _), dVr, dsr = derivs(name, p0, V0, grids, 'REPLAY')
    (ESo, EVo, Fo), dVo, dso = derivs(name, p0, V0, grids, 'ROLE')
    idx = [(j, c) for j in range(n) for c in range(d)]
    betaV_zero = EVr == EVo and all((dVr[t][1] == dVo[t][1] for t in idx)) and all((dsr[k][1] == dso[k][1] for k in range(n)))
    b = [ESr[i] - ESo[i] for i in range(n)]
    mixed = {(i, j, c): dVr[j, c][0][i] - dVo[j, c][0][i] for i in range(n) for j, c in idx}
    ss = {(i, k): dsr[k][0][i] - dso[k][0][i] - (dsr[i][0][k] - dso[i][0][k]) for i in range(n) for k in range(n)}
    curl = {pol: {(i, j, c): dV_[j, c][0][i] - ds_[i][1][j][c] for i in range(n) for j, c in idx} for pol, dV_, ds_ in (('REPLAY', dVr, dsr), ('ROLE', dVo, dso))}
    s2p = sigma2_prime(name, p0, grids)
    J0 = jacm(p0)
    g = [sum((V0[j][c] * V0[j][c] for c in range(d)), Q(0)) for j in range(n)]
    c_s = [Q(1, 2) * sum((J0[i][j] * s2p[j] * g[j] for j in range(n)), Q(0)) for i in range(n)]
    gradF_s = [dso[k][2] for k in range(n)]
    gradF_V = [[dVo[j, c][2] for c in range(d)] for j in range(n)]
    corr_ok = all((ESo[i] + c_s[i] == gradF_s[i] for i in range(n))) and EVo == gradF_V
    law_term = {(i, j, c): -J0[i][j] * s2p[j] * V0[j][c] for i in range(n) for j, c in idx}
    return {'betaV_zero': betaV_zero, 'b': b, 'mixed': mixed, 'ss': ss, 'curl': curl, 's2p': s2p, 'c_s': c_s, 'corr_ok': corr_ok, 'role_curl_is_law_term': curl['ROLE'] == law_term, 'mixed_is_curl_diff': all((curl['REPLAY'][t] - curl['ROLE'][t] == mixed[t] for t in mixed)), 'mx_mixed': maxabs(mixed.values()), 'mx_ss': maxabs(ss.values()), 'mx_role_curl': maxabs(curl['ROLE'].values())}

def summarize(r):
    return {"max_abs_mixed": str(r["mx_mixed"]), "max_abs_scores": str(r["mx_ss"]),
            "max_abs_reference_curl": str(r["mx_role_curl"]),
            "max_abs_replay_curl": str(maxabs(r["curl"]["REPLAY"].values()))}

def main():
    global NC
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--negative-control", action="store_true",
                    help="Replace R/R's J(q) by J(p); the nonzero-defect checks must fail.")
    args = ap.parse_args()
    NC = args.negative_control
    cells = {}
    for name in LAWS:
        for fx in FIX:
            r = one_form(name, fx)
            assert r["betaV_zero"] and r["corr_ok"]
            assert r["role_curl_is_law_term"] and r["mixed_is_curl_diff"]
            if name == "SYM_INDEP":
                assert all(x == 0 for x in r["s2p"]) and r["mx_role_curl"] == 0
            else:
                assert any(x != 0 for x in r["s2p"]) and r["mx_role_curl"] != 0
            if fx in ("A", "B"):
                assert r["mx_mixed"] != 0 and r["mx_ss"] != 0
            else:
                assert r["mx_mixed"] == 0 and r["mx_ss"] == 0
            cells[f"{name}/{fx}"] = summarize(r)
    grids = [(Q(2, 5), (Q(1, 2) / Q(2, 5)).__floor__())] * 2
    cells["GRID/NULL"] = summarize(one_form("GRID", "NULL", grids))
    text = json.dumps({"cells": cells}, indent=2)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)

if __name__ == "__main__":
    main()
