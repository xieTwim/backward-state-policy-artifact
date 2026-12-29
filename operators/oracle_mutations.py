"""Mutation checks for oracle.py. Nine edits must be detected; one mean-preserving edit must be accepted by the mean identity check."""
import os
import tempfile
from pathlib import Path
import subprocess
import sys
SRC = Path(__file__).with_name('oracle.py')
src = open(SRC).read()
MUT = {'o7_constant_repair': ('repaired = tuple(g_act[i] - PVEC[i] * s for i in range(3))', 'repaired = GSTAR', 'CAUGHT', 2, "the 'repair' returns the reference unconditionally; the transverse arm must reject it"), 'o7_repair_sign': ('repaired = tuple(g_act[i] - PVEC[i] * s for i in range(3))', 'repaired = tuple(g_act[i] + PVEC[i] * s for i in range(3))', 'CAUGHT', 2, "R_p's sign flipped"), 'o7_wrong_centering': ('D7 = Y7 * H7', 'D7 = Y7 * H7 + Q(1)', 'CAUGHT', 1, 'the reference centering scalar is wrong, so 1^T g* != 0 -- caught by the zero-sum THEOREM, not by a transcribed constant'), 'o7_double_row': ('V7 = (Q(17, 5), Q(-2, 7), Q(37, 35))', 'V7 = (Q(34, 5), Q(-4, 7), Q(74, 35))', 'CAUGHT', 1, 'doubling a valid row preserves the projector identity; the fixed-fixture assertion rejects it'), 'o2_double_kernel': ('    return centering(o_bar, h)', '    return 2 * centering(o_bar, h)', 'CAUGHT', 1, 'the kernel returns twice the centering scalar; M_F moves off 0, which the repair now asserts'), 'o2_zero_reference': ('D_star_mean = sum(p * centering(O_STAR, h) for _, h, p in pairs)', 'D_star_mean = sum(p * centering((Q(0), Q(0)), h) for _, h, p in pairs)', 'CAUGHT', 1, "O2's reference vector zeroed; the repair asserts E[D*] = 5/2, which this moves"), 'o3_eps_zero': ('EPS, QV, XIN = Q(1, 4), Q(7, 3), Q(1)', 'EPS, QV, XIN = Q(0), Q(7, 3), Q(1)', 'CAUGHT', 1, "the fixture's noise removed; the repair asserts the gap is nonzero"), 'o4_half_refresh': ('SUBSTITUTED = tuple((W + r2, p2) for r2, p2 in RVALS)', 'SUBSTITUTED = tuple((W + r2 / 2, p2) for r2, p2 in RVALS)', 'CAUGHT', 1, "the substituted operand's variance is 1/16 not 1/4; the repair asserts its LAW equals the consumed one"), 'o5_reuse_copy': ('        b = tuple(PV[i] + eb[i] for i in range(2))\n        ab, ba = outer(a, b), outer(b, a)', '        b = a\n        ab, ba = outer(a, b), outer(b, a)', 'CAUGHT', 1, 'the two-copy operator given one copy twice; O5 already caught this and it stays a guard'), 'o5_diag_from_p': ('    return [[(s[i] if i == j else Q(0)) - s[i] * s[j] for j in range(2)] for i in range(2)]', '    return [[(PV[i] if i == j else Q(0)) - s[i] * s[j] for j in range(2)] for i in range(2)]', 'PASSES', 0, "every sampled operator changes, the expectation does not; O5's text now says it checks a mean identity, not that the implementation computes J(S).  Catching it needs a per-realisation assertion, which is a different check, not a stronger version of this one")}
_tmp = tempfile.TemporaryDirectory()
rows, bad = ([], 0)
for name, (old, new, expect, min_hits, why) in MUT.items():
    hits = src.count(old)
    if hits < min_hits:
        print(f'MALFORMED {name}: pattern occurs {hits} times, expected at least {min_hits}')
        bad += 1
        continue
    path = str(Path(_tmp.name) / f'{name}.py')
    open(path, 'w').write(src.replace(old, new))
    r = subprocess.run([sys.executable, "-I", "-B", "-S", path], capture_output=True, text=True)
    caught = r.returncode != 0
    ok = caught == (expect == 'CAUGHT')
    rows.append((name, expect, 'caught' if caught else 'passed', ok, hits, why))
    if not ok:
        bad += 1
width = max((len(n) for n in MUT))
for name, expect, got, ok, hits, why in rows:
    print(f"{('OK  ' if ok else 'FAIL')} {name:<{width}}  declared {expect:<6} observed {got:<6} ({hits} site{('s' if hits > 1 else '')})  -- {why}", flush=True)
n_caught = sum((1 for _, e, _, _, _, _ in rows if e == 'CAUGHT'))
n_passes = sum((1 for _, e, _, _, _, _ in rows if e == 'PASSES'))
print(f'\n{len(rows)} mutations: {n_caught} must be caught, {n_passes} declared uncaught and disclosed.')
if bad:
    print(f'FAILED {bad}')
    sys.exit(1)
print('every mutation landed where this file declared it would')
