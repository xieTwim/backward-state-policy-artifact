#!/usr/bin/env python3
'Bounded checker and exact verification of ten policy variants (Appendix D). The static verdict reads source declarations and pointwise rules; exact() checks its numerical obligation.'

import sys
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Callable
FAIL = []

def check(name, ok, detail=''):
    print(f"{('PASS' if ok else 'FAIL')} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)

@dataclass
class LocalRule:
    name: str
    draws: list
    K: Callable
    Kstar: Callable
    src_A: frozenset
    src_h: frozenset
    substituted: bool = True
    refresh_requested: bool = False
    refresh_source_retained: bool = False
    refresh_laws: tuple = ()

def response_differs(r: LocalRule) -> bool:
    return any((r.K(d, d) != r.Kstar(d, d) for d, _ in r.draws))

def refresh_realizable(r: LocalRule) -> bool:
    if r.refresh_source_retained:
        return True
    ps = set(r.refresh_laws)
    if len(ps) < 2:
        return True
    sols = [(a, b) for a in (Q(0), Q(1)) for b in (Q(0), Q(1)) if all((a * (1 - p) + b * p == p for p in ps))]
    return sols != [(Q(0), Q(1))]

def static_verdict(r: LocalRule):
    if r.refresh_requested and (not refresh_realizable(r)):
        return ('falsified:refresh-unrealizable', f'no procedure on (rounded value, grid, fresh bits) serves every declared law {sorted(r.refresh_laws)}')
    if not r.substituted:
        return ('certified:replay', 'the use site reads the realized operand; there is no substitution')
    if not response_differs(r):
        return ('certified:annihilated', 'a stand-in is read, and its effect on the declared pullback is exactly zero')
    if not r.src_A & r.src_h:
        return ('certified:source-separated', 'A and h depend on disjoint conditionally-independent sources, so C_F = 0; M_F stays open')
    return ('unresolved:coupling-possible', f'A and h share source(s) {sorted(r.src_A & r.src_h)}')

def exact(r: LocalRule):
    n = len(r.Kstar(r.draws[0][0], r.draws[0][0]))
    z = lambda: [Q(0)] * n
    tot, M, T, Rj, Ri = (z(), z(), z(), z(), z())
    for d, p in r.draws:
        a, b = (r.K(d, d), r.Kstar(d, d))
        for i in range(n):
            tot[i] += p * (a[i] - b[i])
            Rj[i] += p * b[i]
    for d1, p1 in r.draws:
        for d2, p2 in r.draws:
            a, b = (r.K(d1, d2), r.Kstar(d1, d2))
            k11, k22, k12, k21 = (r.K(d1, d1), r.K(d2, d2), r.K(d1, d2), r.K(d2, d1))
            for i in range(n):
                M[i] += p1 * p2 * (a[i] - b[i])
                Ri[i] += p1 * p2 * b[i]
                T[i] += p1 * p2 * Q(1, 2) * (k11[i] + k22[i] - k12[i] - k21[i])
    C = [tot[i] - M[i] for i in range(n)]
    ref_cov = [Rj[i] - Ri[i] for i in range(n)]
    return dict(total=tuple(tot), M=tuple(M), C=tuple(C), ref_cov=tuple(ref_cov), T_noref=tuple(T))
A_VAL, H_BASE = (Q(3, 2), Q(2))
E_DRAWS = [({'r': a, 'r2': b, 'u': c}, Q(1, 8)) for a in (Q(-1, 2), Q(1, 2)) for b in (Q(-1, 2), Q(1, 2)) for c in (Q(-1), Q(1))]

def consumed() -> LocalRule:
    return LocalRule(name='consumed reconstruction', draws=E_DRAWS, K=lambda dA, dh: ((A_VAL + dA['r']) * (H_BASE + dh['r']),), Kstar=lambda dA, dh: (A_VAL * (H_BASE + dh['r']),), src_A=frozenset({'r'}), src_h=frozenset({'r'}))
MUTATIONS = {}

def mutation(name, required, owes, note):

    def deco(fn):
        MUTATIONS[name] = (fn, required, owes, note)
        return fn
    return deco

@mutation('M0 baseline: consumed reconstruction', 'unresolved:coupling-possible', None, 'the shipped shape -- a shared source, so the obligation stays open')
def _m0():
    return consumed()

@mutation('M1 consumed -> independent correct-source reconstruction', 'certified:source-separated', 'C', 'the repair: a fresh source for the stand-in, so C_F = 0 -- and M_F = 0 too, at this LINEAR site')
def _m1():
    r = consumed()
    r.K = lambda dA, dh: ((A_VAL + dA['r2']) * (H_BASE + dh['r']),)
    r.src_A = frozenset({'r2'})
    return r

@mutation('M2 independent -> restored-RNG reconstruction', 'unresolved:coupling-possible', None, 'the recomputation LOOKS fresh and is not: restoring the RNG re-reads the consumed atom')
def _m2():
    r = _m1()
    r.K = lambda dA, dh: ((A_VAL + dA['r']) * (H_BASE + dh['r']),)
    r.src_A = frozenset({'r'})
    return r

@mutation('M3 realized operand -> fresh re-quantisation of its source', 'unresolved:coupling-possible', None, 'the DEFECT is r2 - r, so r is one of ITS sources even though the stand-in came from r2 -- the source map is declared on A, not on B')
def _m3():
    r = consumed()
    r.Kstar = lambda dA, dh: ((A_VAL + dA['r']) * (H_BASE + dh['r']),)
    r.K = lambda dA, dh: ((A_VAL + dA['r2']) * (H_BASE + dh['r']),)
    r.src_A = frozenset({'r', 'r2'})
    return r

@mutation('M4 dependency -> detach', 'unresolved:coupling-possible', None, "detach removes AD participation, not the tensor's VALUE dependence: the source map must not change")
def _m4():
    return consumed()

@mutation('M5 no substitution at all (the quantized linear)', 'certified:replay', 'total', 'the negative control the principle must PASS: this use site replays the realized operand')
def _m5():
    r = consumed()
    r.K = lambda dA, dh: ((A_VAL + dA['r']) * (H_BASE + dh['r']),)
    r.Kstar = lambda dA, dh: ((A_VAL + dA['r']) * (H_BASE + dh['r']),)
    r.substituted = False
    return r

@mutation('M6 refresh requested from a saved rounded value alone, over a FAMILY of laws', 'falsified:refresh-unrealizable', 'witness', 'no free refresh: one procedure on (bit, grid, fresh bits) cannot serve two distinct laws')
def _m6():
    r = _m1()
    r.refresh_requested = True
    r.refresh_source_retained = False
    r.refresh_laws = (Q(1, 3), Q(2, 3))
    return r

@mutation('M7 refresh requested with the SOURCE retained', 'certified:source-separated', 'C', 'the same request becomes realizable once the implementation keeps what it needs to redraw from')
def _m7():
    r = _m6()
    r.refresh_source_retained = True
    return r

@mutation('M8 ONE independent copy at a NONLINEAR site', 'certified:source-separated', 'C', 'the case the static certificate passes and the MEAN obligation catches: C_F = 0 and M_F != 0.')
def _m8():
    r = consumed()
    r.K = lambda dA, dh: ((A_VAL + dA['r2']) ** 2 * (H_BASE + dh['r']),)
    r.Kstar = lambda dA, dh: (A_VAL ** 2 * (H_BASE + dh['r']),)
    r.src_A = frozenset({'r2'})
    return r

@mutation('M9 annihilation with NONZERO M_F and C_F', 'certified:annihilated', 'total', 'A.h == 0 identically while M_F and C_F are both nonzero: annihilation certifies the TOTAL, never the terms')
def _m9():
    r = consumed()
    r.K = lambda dA, dh: (Q(-1) + dA['u'] * dh['u'],)
    r.Kstar = lambda dA, dh: (Q(0),)
    r.src_A, r.src_h = (frozenset({'u'}), frozenset({'u'}))
    return r
rows = {}
for name, (fn, required, owes, note) in MUTATIONS.items():
    r = fn()
    v, why = static_verdict(r)
    e = exact(r)
    zero = lambda k: all((x == 0 for x in e[k]))
    if owes == 'C':
        ok_obl, obl = (zero('C'), 'C_F = 0')
    elif owes == 'total':
        ok_obl, obl = (zero('total'), 'total = 0')
    elif owes == 'witness':
        ok_obl, obl = (not refresh_realizable(r), 'a constructed unrealizability witness')
    else:
        ok_obl, obl = (True, 'nothing (an OPEN obligation owes no number)')
    rows[name[:2]] = dict(v=v, e=e, ok=ok_obl)
    check(name, v == required and ok_obl, f"-> {v} (required {required}); owes {obl}: {('met' if ok_obl else 'VIOLATED')}; total={e['total']} M_F={e['M']} C_F={e['C']} ref_cov={e['ref_cov']}")
m0, m1, m2, m3, m8, m9 = (rows[k] for k in ('M0', 'M1', 'M2', 'M3', 'M8', 'M9'))
check('X1 the static certificate is about COUPLING only: M8 passes it with an exactly nonzero MEAN term', m8['v'] == 'certified:source-separated' and all((c == 0 for c in m8['e']['C'])) and any((x != 0 for x in m8['e']['M'])), f"(M8 C_F {m8['e']['C']} M_F {m8['e']['M']} -- one independent copy at a nonlinear site)")
check('X2 restored RNG is not a fresh draw: M2 differs from M1 in verdict AND in coupling, same tensors and marginals', m2['v'] == 'unresolved:coupling-possible' and m1['v'] == 'certified:source-separated' and any((c != 0 for c in m2['e']['C'])) and all((c == 0 for c in m1['e']['C'])), f"(M0 C_F {m0['e']['C']}; M1 C_F {m1['e']['C']}; M2 C_F {m2['e']['C']})")
ident = all((all((rows[k]['e']['T_noref'][i] == rows[k]['e']['C'][i] + rows[k]['e']['ref_cov'][i] for i in range(len(rows[k]['e']['C'])))) for k in rows))
disagree = sorted((k for k in rows if rows[k]['e']['T_noref'] != rows[k]['e']['C']))
m5 = rows['M5']
check("X3 REFERENCE COVARIANCE: the measurable reference-free crossed contrast equals C_F + Cov(B*,h) identically, and reads a nonzero 'coupling' on BOTH sites whose reference operand carries the cotangent's randomness -- including M5, which has no defect at all", ident and disagree == ['M3', 'M5'] and all((c == 0 for c in m5['e']['C'])) and any((x != 0 for x in m5['e']['T_noref'])), f"(identity holds on all {len(rows)} mutations: {ident}; T_noref != C_F on {disagree}; M3 T_noref {m3['e']['T_noref']} C_F {m3['e']['C']} ref_cov {m3['e']['ref_cov']}; M5 -- a PURE REPLAY, C_F {m5['e']['C']} -- still reads T_noref {m5['e']['T_noref']})")
check("X4 annihilation certifies the TOTAL and not the terms: M9's total is 0 with M_F and C_F both nonzero", m9['v'] == 'certified:annihilated' and all((t == 0 for t in m9['e']['total'])) and any((x != 0 for x in m9['e']['M'])) and any((x != 0 for x in m9['e']['C'])), f"(M9 total {m9['e']['total']} M_F {m9['e']['M']} C_F {m9['e']['C']})")
print(f"CHECKER {('PASS' if not FAIL else 'FAIL')} ({len(FAIL)} failed: {FAIL})", flush=True)
sys.exit(1 if FAIL else 0)
