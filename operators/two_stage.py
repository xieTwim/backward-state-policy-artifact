#!/usr/bin/env python3
'Exact two-stage composition example from Appendix D.'

from fractions import Fraction as Q

def check(name, cond):
    assert cond, name
    print('PASS', name)
P6 = (Q(1, 2), Q(1, 2))
V6 = (Q(0), Q(1, 4))
H6 = Q(1)
JMAT6 = [[(P6[i] if i == j else Q(0)) - P6[i] * P6[j] for j in range(2)] for i in range(2)]
GSTAR6 = tuple((sum((JMAT6[i][j] * V6[j] * H6 for j in range(2))) for i in range(2)))
BITS = ((Q(0), Q(1, 2)), (Q(1), Q(1, 2)))

def candidate(b, c):
    v_t = (Q(0), b / 2)
    m = [[Q(1), Q(-1)], [Q(-1), Q(1)]]
    j_t = [[c / 2 * m[i][j] for j in range(2)] for i in range(2)]
    x = tuple((v_t[j] * H6 for j in range(2)))
    return (x, tuple((sum((j_t[i][j] * x[j] for j in range(2))) for i in range(2))), j_t)
mean_V = tuple((sum((p * candidate(b, Q(0))[0][j] for b, p in BITS)) for j in range(2)))
mean_J = [[sum((p * candidate(Q(0), c)[2][i][j] for c, p in BITS)) for j in range(2)] for i in range(2)]
g_indep = tuple((sum((pb * pc * candidate(b, c)[1][i] for b, pb in BITS for c, pc in BITS)) for i in range(2)))
g_shared = tuple((sum((pb * candidate(b, b)[1][i] for b, pb in BITS)) for i in range(2)))
rowsum_ok = all((sum(candidate(b, b)[1]) == 0 for b, _ in BITS))
cond_bad = []
for b, _ in BITS:
    x, out, _ = candidate(b, b)
    required = tuple((sum((JMAT6[i][j] * x[j] for j in range(2))) for i in range(2)))
    cond_bad.append(out != required if b != 0 else out == required)
check('separate draws reproduce the reference; a shared draw doubles it', tuple(mean_V) == tuple((v * H6 for v in V6)) and mean_J == JMAT6 and (g_indep == GSTAR6) and (g_shared == tuple((2 * g for g in GSTAR6))) and (GSTAR6 == (Q(-1, 16), Q(1, 16))))
check('row sums alone do not detect the shared-draw error', rowsum_ok and g_shared != GSTAR6)
check('conditioning on the received input detects it', all(cond_bad))
print('reference:', GSTAR6, 'independent:', g_indep, 'shared:', g_shared)
