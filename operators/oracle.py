#!/usr/bin/env python3
'Seven exact small-domain operator checks (Appendix D). Every expectation enumerates its finite domain with rational arithmetic.'

import itertools
import sys
from fractions import Fraction as Q

FAIL = []

def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)

def dot(u, v):
    return sum((a * b for a, b in zip(u, v)), Q(0))

def floor_q(v):
    return Q(int(v) if v == int(v) else (int(v) if v >= 0 else int(v) - 1))

def sr_draws(vals):

    per = []
    for v in vals:
        lo = floor_q(v)
        per.append([(lo, Q(1))] if v == lo else [(lo, lo + 1 - v), (lo + 1, v - lo)])
    out = []
    for combo in itertools.product(*per):
        p = Q(1)
        for _, w in combo:
            p *= w
        out.append((tuple(c for c, _ in combo), p))
    return out

def sr_draws_shared(vals):

    fr = sorted({v - floor_q(v) for v in vals} | {Q(0), Q(1)})
    out = []
    for a, b in zip(fr, fr[1:]):
        if b == a:
            continue
        u = (a + b) / 2
        out.append((tuple(floor_q(v) + (1 if u < v - floor_q(v) else 0) for v in vals), b - a))
    return out

P_ROW = (Q(1, 2), Q(1, 2))
V_ROWS = ((Q(0), Q(1)), (Q(1), Q(2)))
O_STAR = tuple(sum(P_ROW[i] * V_ROWS[i][j] for i in range(len(P_ROW))) for j in range(len(V_ROWS[0])))
assert O_STAR == (Q(1, 2), Q(3, 2)), O_STAR
assert len({v - Q(v.numerator // v.denominator) for v in O_STAR}) == 1, "the fixture needs equal fractional parts"

def centering(o_bar, h):

    return dot(o_bar, h)

def h_of(o):

    d = o[0] - o[1]
    return (d, -d)

shared = sr_draws_shared(O_STAR)
indep = sr_draws(O_STAR)
r_sh = [(tuple(a - b for a, b in zip(o, O_STAR)), o, p) for o, p in shared]
r_in = [(tuple(a - b for a, b in zip(o, O_STAR)), o, p) for o, p in indep]
H_ANN = h_of(shared[0][0])
sh_h_const = all(h_of(o) == H_ANN for o, _ in shared)
sh_nonzero = all(any(c != 0 for c in e) for e, _, _ in r_sh)
sh_annih = all(dot(e, h_of(o)) == 0 for e, o, _ in r_sh)
sh_D_equal = all(centering(o, h_of(o)) == centering(O_STAR, h_of(o)) for o, _ in shared)
in_annih = all(dot(e, h_of(o)) == 0 for e, o, _ in r_in)
in_broken = sum(p for e, o, p in r_in if dot(e, h_of(o)) != 0)

check("O1 ATTN-ANNIHILATE  a nonzero residual annihilated EXACTLY -- but only under the SHARED draw the example "
      "specifies; element-wise SR breaks it on 1/4 of the mass",
      sum(p for _, p in shared) == 1 and len(shared) == 2 and sh_h_const and sh_nonzero and sh_annih and sh_D_equal
      and not in_annih and in_broken == Q(1, 4),
      f"(shared: {len(shared)} realizations, residuals {[tuple(map(str, e)) for e, _, _ in r_sh]}, h constant "
      f"{sh_h_const} = {tuple(map(str, H_ANN))}, e.h all zero {sh_annih}, D identical {sh_D_equal}; INDEPENDENT "
      f"per-coordinate SR with h taken AT the consumed output: {len(indep)} realizations, e.h all zero {in_annih}, "
      f"non-annihilated mass {in_broken})")

def K_centering(o_bar, h):

    return centering(o_bar, h)

pairs = [(o, o, p) for o, p in indep]

EB = sum(p * K_centering(o, h) for o, h, p in pairs)
EB_ind = sum(p1 * p2 * K_centering(o1, h2) for o1, _, p1 in pairs for _, h2, p2 in pairs)
C_F = EB - EB_ind
D_star_mean = sum(p * centering(O_STAR, h) for _, h, p in pairs)
M_F = EB_ind - D_star_mean
total = EB - D_star_mean

T_cross = Q(0)
for oi, hi, pi in pairs:
    for oj, hj, pj in pairs:
        T_cross += pi * pj * Q(1, 2) * (K_centering(oi, hi) + K_centering(oj, hj)
                                        - K_centering(oi, hj) - K_centering(oj, hi))

check("O2 ATTN-COUPLE  the crossed statistic recovers the coupling term exactly -- and the PREDICTED values hold: "
      "the mean reconstruction M_F is exactly 0 for an unbiased store, so the whole discrepancy is coupling.  What "
      "this establishes is an exact contrast identity plus a nonzero example; it does NOT validate the kernel",
      C_F != 0 and T_cross == C_F and M_F + C_F == total
      and EB == Q(3) and D_star_mean == Q(5, 2) and C_F == Q(1, 2) and M_F == Q(0),
      f"(C_F {C_F}; crossed {T_cross}; M_F {M_F}; total {total}; E[D] {EB}; E[D*] {D_star_mean})")

EPS, QV, XIN = Q(1, 4), Q(7, 3), Q(1)
DS_DU = Q(1)
DU_DX = QV
o3 = [(QV * XIN + EPS * u, Q(1, 2)) for u in (-1, 1)]
g_star = sum(p * (S * DS_DU * DU_DX) for S, p in o3)

g_actual = sum(p * (S * DS_DU * (S / XIN)) for S, p in o3)
o3_gap = g_actual - g_star

o3_ind = sum(p1 * p2 * (S1 * DS_DU * ((QV * XIN + EPS * u2) / XIN))
             for S1, p1 in o3 for u2, p2 in ((-1, Q(1, 2)), (1, Q(1, 2))))
assert o3_gap != 0, "the fixture must have eps > 0 or it asserts nothing"
check("O3 STORE-REUSE  reconstructing the multiplier from the SAVED store biases the pullback by exactly eps^2, "
      "while an independent redraw of the same law is exact.  The reference is now multiplied out from the declared "
      "forward, not quoted; 'restored RNG' and 'no directed path' are the construction this MODELS -- neither is "
      "executed here, and the supported statement is the moment identity",
      o3_gap == EPS * EPS and o3_ind == g_star and o3_gap != 0,
      f"(E[g]-E[g*] = {o3_gap} = eps^2 = {EPS * EPS}; independent redraw gap {o3_ind - g_star})")

W, X = Q(5, 2), Q(3)
RVALS = ((Q(-1, 2), Q(1, 2)), (Q(1, 2), Q(1, 2)))
var_r = sum(p * r * r for r, p in RVALS) - (sum(p * r for r, p in RVALS)) ** 2

SUBSTITUTED = tuple((W + r2, p2) for r2, p2 in RVALS)
CONSUMED = tuple((W + r, p) for r, p in RVALS)
same_law = sorted(SUBSTITUTED) == sorted(CONSUMED)
o4_Eeh = Q(0)
for w_con, p1 in CONSUMED:
    h = w_con * X
    for w_sub, p2 in SUBSTITUTED:
        o4_Eeh += p1 * p2 * (w_sub - w_con) * h
check("O4 LINEAR-REFRESH  refreshing a realized operand injects exactly -Var(r) x, though its node is not upstream "
      "of h -- and the substituted operand is asserted to have the CONSUMED operand's law, so the mean identity "
      "cannot be met by a differently-scaled redraw",
      o4_Eeh == -var_r * X and var_r == Q(1, 4) and same_law,
      f"(E[e h] = {o4_Eeh}; -Var(r) x = {-var_r * X}; substituted law "
      f"{[(str(v), str(p)) for v, p in SUBSTITUTED]} == consumed law {same_law})")

PV = (Q(1, 4), Q(3, 4))
EV = [((Q(-1, 4), Q(1, 4)), Q(1, 2)), ((Q(1, 4), Q(-1, 4)), Q(1, 2))]

def outer(u, v):
    return [[u[i] * v[j] for j in range(len(v))] for i in range(len(u))]

def Jmat(s):
    return [[(s[i] if i == j else Q(0)) - s[i] * s[j] for j in range(2)] for i in range(2)]

EJ = [[Q(0)] * 2 for _ in range(2)]
SIG = [[Q(0)] * 2 for _ in range(2)]
for e, p in EV:
    S = tuple(PV[i] + e[i] for i in range(2))
    Je, oe = Jmat(S), outer(e, e)
    for i in range(2):
        for j in range(2):
            EJ[i][j] += p * Je[i][j]
            SIG[i][j] += p * oe[i][j]
Jp = Jmat(PV)
o5_mean_error = all(EJ[i][j] == Jp[i][j] - SIG[i][j] for i in range(2) for j in range(2))
o5_biased = any(EJ[i][j] != Jp[i][j] for i in range(2) for j in range(2))
EJhat = [[Q(0)] * 2 for _ in range(2)]
for ea, pa in EV:
    for eb, pb in EV:
        a = tuple(PV[i] + ea[i] for i in range(2))
        b = tuple(PV[i] + eb[i] for i in range(2))
        ab, ba = outer(a, b), outer(b, a)
        for i in range(2):
            for j in range(2):
                EJhat[i][j] += pa * pb * (((a[i] + b[i]) / 2 if i == j else Q(0)) - (ab[i][j] + ba[i][j]) / 2)
o5_twocopy = all(EJhat[i][j] == Jp[i][j] for i in range(2) for j in range(2))
check("O5 SOFTMAX-OPERATOR  one independent copy leaves E[J(S)] = J(p) - Sigma_e; two independent copies are unbiased "
      "IN OPERATOR EXPECTATION.  This check has no cotangent, so it establishes nothing about independence from "
      "downstream consumption -- O5b is that statement, and it goes the other way",
      o5_mean_error and o5_biased and o5_twocopy,
      f"(E[J(S)] = J(p) - Sigma_e {o5_mean_error}; still biased {o5_biased}; two-copy unbiased {o5_twocopy})")

o5b = [Q(0), Q(0)]
o5b_ref = [Q(0), Q(0)]
for ea, pa in EV:
    for eb, pb in EV:
        a = tuple(PV[i] + ea[i] for i in range(2))
        b = tuple(PV[i] + eb[i] for i in range(2))
        ab, ba = outer(a, b), outer(b, a)
        h5 = tuple(a[i] - PV[i] for i in range(2))
        for i in range(2):
            o5b[i] += pa * pb * sum((((a[i] + b[i]) / 2 if i == j else Q(0))
                                     - (ab[i][j] + ba[i][j]) / 2) * h5[j] for j in range(2))
            o5b_ref[i] += pa * pb * sum(Jp[i][j] * h5[j] for j in range(2))
check("O5b INDEPENDENT COPIES ARE NOT ENOUGH: give the two-copy operator a cotangent that ONE of the copies "
      "determines (h = a - p) and it is biased, while the reference J(p) applied to the same h has mean zero.  "
      "Unbiasedness of each part does not compose -- the predicate has to be JOINT",
      tuple(o5b) == (Q(1, 32), Q(-1, 32)) and tuple(o5b_ref) == (Q(0), Q(0)),
      f"(E[J_hat h] = {tuple(map(str, o5b))}; E[J(p) h] = {tuple(map(str, o5b_ref))})")

PV3 = (Q(1, 6), Q(1, 3), Q(1, 2))
EV3 = [((Q(-1, 3), Q(1, 6), Q(1, 6)), Q(1, 4)), ((Q(1, 6), Q(-1, 3), Q(1, 6)), Q(1, 4)),
       ((Q(1, 6), Q(1, 6), Q(-1, 3)), Q(1, 4)), ((Q(0), Q(0), Q(0)), Q(1, 4))]
assert all(sum(p * e[i] for e, p in EV3) == 0 for i in range(3)), "the 3-d fixture's errors must be centered"
EJ3 = [[Q(0)] * 3 for _ in range(3)]
for ea, pa in EV3:
    for eb, pb in EV3:
        a = tuple(PV3[i] + ea[i] for i in range(3))
        b = tuple(PV3[i] + eb[i] for i in range(3))
        for i in range(3):
            for j in range(3):
                EJ3[i][j] += pa * pb * (((a[i] + b[i]) / 2 if i == j else Q(0))
                                        - (a[i] * b[j] + b[i] * a[j]) / 2)
Jp3 = [[(PV3[i] if i == j else Q(0)) - PV3[i] * PV3[j] for j in range(3)] for i in range(3)]
check("O5c AND THE TWO-COPY IDENTITY IS GENERAL, not a fixture artifact: a 3-dimensional, coordinate-correlated, "
      "4-atom error law reproduces E[J_hat] = J(p) exactly -- as the algebra E[a b^T] = p p^T requires for any "
      "independent centered copies",
      all(EJ3[i][j] == Jp3[i][j] for i in range(3) for j in range(3)),
      "(3-d, 4-atom correlated law; exact)")

def marginal(a, b, p):
    return a * (1 - p) + b * p

a_from_p0 = Q(0)
b_from_p1 = Q(1)
proof_ok = marginal(a_from_p0, b_from_p1, Q(0)) == Q(0) and marginal(a_from_p0, b_from_p1, Q(1)) == Q(1)

p1, p2 = Q(1, 3), Q(2, 3)
det = (1 - p1) * p2 - (1 - p2) * p1
a_sol = ((p1 * p2) - (p2 * p1)) / det
b_sol = ((1 - p1) * p2 - (1 - p2) * p1) / det

PGRID = [Q(k, 12) for k in range(13)]
survivors = [(a, b) for a in PGRID for b in PGRID if all(marginal(a, b, p) == p for p in PGRID)]
a_w, b_w = Q(1, 12), Q(11, 12)
witness = [p for p in PGRID if marginal(a_w, b_w, p) != p]
check("O6 NO-FREE-REFRESH  the only marginal-preserving refresh of a single saved bit is the identity (PROVED by two "
      "evaluations; the grid is a sanity check, not the proof)",
      proof_ok and (a_sol, b_sol) == (Q(0), Q(1)) and det != 0
      and survivors == [(Q(0), Q(1))] and len(witness) > 0,
      f"(p=0 => a=0 and p=1 => b=1: {proof_ok}; the 2x2 system at p in (1/3, 2/3) solves to "
      f"(a, b) = ({a_sol}, {b_sol}); grid sanity: survivors {[(str(a), str(b)) for a, b in survivors]}, "
      f"(1/12, 11/12) fails at {len(witness)} of {len(PGRID)} p)")

P7 = (Q(1, 6), Q(1, 3), Q(1, 2))
V7 = (Q(17, 5), Q(-2, 7), Q(37, 35))
H7 = Q(1)
R7 = tuple(v * H7 for v in V7)
Y7 = sum(P7[i] * V7[i] for i in range(3))
D7 = Y7 * H7
GSTAR = tuple(P7[i] * (R7[i] - D7) for i in range(3))
assert GSTAR == (Q(2, 5), Q(-3, 7), Q(1, 35)), GSTAR
assert sum(GSTAR) == 0 and sum(P7) == 1 and Y7 != 0 and D7 != 0
PVEC = P7
o7 = []
for delta in (Q(0), Q(3, 8), Q(-11, 13), Q(101, 3)):
    g_act = tuple(GSTAR[i] - PVEC[i] * delta for i in range(3))
    s = sum(g_act)
    repaired = tuple(g_act[i] - PVEC[i] * s for i in range(3))
    o7.append(repaired == GSTAR)

o7_neg = []
for tvec in ((Q(1), Q(-1), Q(0)), (Q(0), Q(2), Q(-2)), (Q(1), Q(1), Q(-1))):
    g_act = tuple(GSTAR[i] + tvec[i] for i in range(3))
    s = sum(g_act)
    repaired = tuple(g_act[i] - PVEC[i] * s for i in range(3))
    o7_neg.append(repaired != GSTAR)
check("O7 RP-EXACT  (I - p 1^T) recovers the reference score gradient exactly, for every defect size -- and LEAVES "
      "a transverse error in place, so the check is not passed by a constant function.  Both the reference and the "
      "rank-one-along-p defect form are derived from a declared row, not transcribed (Appendix D)",
      all(o7) and len(o7) == 4 and all(o7_neg) and len(o7_neg) == 3,
      f"({sum(o7)} of {len(o7)} defect sizes exact; {sum(o7_neg)} of {len(o7_neg)} transverse errors correctly NOT "
      f"repaired; g* derived from p = {tuple(map(str, P7))}, y = {Y7}, D* = {D7})")

print(f"ORACLE {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failed: {FAIL})", flush=True)
sys.exit(1 if FAIL else 0)
