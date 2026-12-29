#!/usr/bin/env python3
'Direct Transformer Engine FP8 attention backward experiment (Appendix D). --selftest runs on CPU; --read requires the GPU/software configuration described in README.md.'

import argparse
import json
import os
import sys
from fractions import Fraction
S_LEN, H, HKV, HD = (4096, 8, 4, 128)
ROW, HEAD, COORD = (63, 0, 0)
IDX = (0, ROW, HEAD, COORD)
C_SCALE = 0.125
C_FR = Fraction(1, 8)
V_LO, V_HI = (Fraction(1), Fraction(3, 2))
S_MID = (V_LO + V_HI) / 2
A_HALF = Fraction(1, 4)
A_SQ = A_HALF * A_HALF
EPS = A_SQ / 10
P_ROW = Fraction(1, 64)
SIGNS = (+1, -1)
CONTEXTS = ('value', 'fixed')

def oracle():
    cells = {}
    for ctx in CONTEXTS:
        for sg in SIGNS:
            for tu in SIGNS:
                F = S_MID + sg * A_HALF
                B = S_MID + tu * A_HALF
                h = F - S_MID if ctx == 'value' else A_HALF
                cells[ctx, sg, tu] = {'F': F, 'B': B, 'h': h, 'dD': (F - B) * h, 'dQ_F': C_FR * h * (S_MID - F), 'dQ_B': C_FR * h * (S_MID - B)}
    means = {ctx: sum((v['dD'] for k, v in cells.items() if k[0] == ctx)) / 4 for ctx in CONTEXTS}
    return (cells, means)

def key(ctx, sg, tu):
    return f"{ctx}{('+' if sg > 0 else '-')}{('+' if tu > 0 else '-')}"

def extract_T(outs, idx=IDX, c=C_SCALE, sign=-1.0):
    T, absq = ({}, {})
    for k_, arm in outs.items():
        f, b = (float(arm['F']['dq'][idx]), float(arm['B']['dq'][idx]))
        T[k_] = sign * (f - b) / c
        absq[k_] = {'dQ_F': f, 'dQ_B': b}
    return (T, absq)

def read_rule(gates, T):
    cells, means = oracle()
    if not all(gates.values()):
        return {'verdict': 'NO ADMISSIBLE READING', 'failed_gates': sorted((k for k, v in gates.items() if not v))}
    dev, bad = ({}, [])
    for (ctx, sg, tu), c in cells.items():
        k_ = key(ctx, sg, tu)
        d = abs(T[k_] - float(c['dD']))
        dev[k_] = d
        if not d <= float(EPS):
            bad.append(k_)
    obs_means = {ctx: sum((T[key(ctx, sg, tu)] for sg in SIGNS for tu in SIGNS)) / 4 for ctx in CONTEXTS}
    return {'verdict': 'VALIDATED' if not bad else 'FAILED', 'failed_cells': bad, 'max_abs_dev': max(dev.values()), 'abs_dev': dev, 'observed_means': obs_means, 'predicted_means': {k: float(v) for k, v in means.items()}, 'eps': float(EPS)}

def _emulated_outs(consistent_D=False, shape=(1, 70, 2, 4)):
    import torch
    cells, _ = oracle()
    vs = [V_LO if j % 2 == 0 else V_HI for j in range(64)]
    outs = {}
    for (ctx, sg, tu), c in cells.items():
        arm = {}
        for name, X in (('F', c['F']), ('B', c['B'])):
            h = c['h']
            D = h * sum((P_ROW * v for v in vs)) if consistent_D else h * X
            dq_active = C_FR * sum((P_ROW * (h * v - D) for v in vs))
            t = torch.zeros(shape, dtype=torch.float64)
            t[IDX] = float(dq_active)
            t[0, ROW - 1, HEAD, COORD] = 0.37 * (1 if name == 'F' else -1)
            t[0, ROW, HEAD + 1, COORD] = -0.41 * (1 if name == 'F' else 2)
            t[0, ROW, HEAD, COORD + 1] = 0.53 * (1 if name == 'B' else 3)
            arm[name] = {'dq': t}
        outs[key(ctx, sg, tu)] = arm
    return outs

def selftest():
    import torch
    out = {'checks': []}

    def chk(name, ok, **kw):
        out['checks'].append({'name': name, 'ok': bool(ok), **kw})
    cells, means = oracle()
    chk('oracle_means', means == {'value': A_SQ, 'fixed': Fraction(0)}, means={k: str(v) for k, v in means.items()})
    chk('oracle_table', [str(cells[c, s, t]['dD']) for c in CONTEXTS for s in SIGNS for t in SIGNS] == ['0', '1/8', '1/8', '0', '0', '1/8', '-1/8', '0'])
    chk('dQ_model_consistent', all((cells[k]['dQ_F'] - cells[k]['dQ_B'] == -C_FR * cells[k]['dD'] for k in cells)))
    e4, e5 = (torch.float8_e4m3fn, torch.float8_e5m2)
    min_normal = {e4: 2.0 ** (-6), e5: 2.0 ** (-14)}

    def exact_normal(x, dt):
        x = float(x)
        return float(torch.tensor([x], dtype=torch.float32).to(dt).float()[0]) == x and (x == 0 or abs(x) >= min_normal[dt])
    h_vals = sorted({c['h'] for c in cells.values()})
    dP = sorted({h * v for h in h_vals for v in (V_LO, V_HI)})
    Dv = sorted({c['h'] * X for c in cells.values() for X in (c['F'], c['B'])})
    dS = sorted({P_ROW * c['h'] * (v - X) for c in cells.values() for v in (V_LO, V_HI) for X in (c['F'], c['B'])})
    cdS = sorted({C_FR * x for x in dS})
    dQ = sorted({x for c in cells.values() for x in (c['dQ_F'], c['dQ_B'])})
    dV = sorted({P_ROW * h for h in h_vals})
    dK = sorted({C_FR * x * Fraction(1, 2) for x in dS})
    e4_set = [V_LO, V_HI, S_MID, Fraction(1, 2), Fraction(1), P_ROW] + dP + Dv
    e5_set = h_vals + dP + Dv + dS + cdS + dQ + dV + dK + [P_ROW]
    bad4 = [str(x) for x in e4_set if not exact_normal(x, e4)]
    bad5 = [str(x) for x in e5_set if not exact_normal(x, e5)]
    chk('e4m3_exact_normal', not bad4, bad=bad4)
    chk('e5m2_exact_normal', not bad5, bad=bad5, dS=[str(x) for x in dS], dQ=[str(x) for x in dQ], dK=[str(x) for x in dK])
    base = torch.zeros(1, 70, 2, 4, dtype=torch.uint8)

    def set_elem(raw, idx, value, dt):
        nb = raw.clone()
        nb[idx] = torch.tensor([float(value)], dtype=torch.float32).to(dt).view(torch.uint8)[0]
        return nb
    dec = set_elem(base, IDX, V_HI, e4).view(e4).float()
    chk('byte_roundtrip_e4m3', float(dec[IDX]) == 1.5 and int((dec != 0).sum()) == 1)
    dec5 = set_elem(base, IDX, -A_HALF, e5).view(e5).float()
    chk('byte_roundtrip_e5m2', float(dec5[IDX]) == -0.25 and int((dec5 != 0).sum()) == 1)
    good_outs = _emulated_outs(False)
    T_good, _ = extract_T(good_outs)
    good = read_rule({'G': True}, T_good)
    chk('extractor_on_emulated_kernel', good['verdict'] == 'VALIDATED' and good['max_abs_dev'] == 0.0, verdict=good['verdict'])
    faults = {'sign': dict(sign=+1.0), 'no_scale': dict(c=1.0), 'row': dict(idx=(0, ROW - 1, HEAD, COORD)), 'head': dict(idx=(0, ROW, HEAD + 1, COORD)), 'coord': dict(idx=(0, ROW, HEAD, COORD + 1))}
    caught = {f: read_rule({'G': True}, extract_T(good_outs, **kw)[0])['verdict'] == 'FAILED' for f, kw in faults.items()}
    chk('extractor_faults_caught', all(caught.values()), caught=caught)
    bad = read_rule({'G': True}, extract_T(_emulated_outs(True))[0])
    chk('reading_on_consistent_D_mutant', bad['verdict'] == 'FAILED' and set(bad['failed_cells']) == {'value+-', 'value-+', 'fixed+-', 'fixed-+'}, verdict=bad['verdict'], failed=bad['failed_cells'])
    chk('reading_on_gate_failure', read_rule({'G-BYTES': False}, T_good)['verdict'] == 'NO ADMISSIBLE READING')
    out['ok'] = all((c['ok'] for c in out['checks']))
    return out

def _gpu_setup():
    os.environ.setdefault('NVTE_FP8_DPA_BWD', '1')
    import inspect
    import torch
    import transformer_engine
    import transformer_engine.pytorch as te
    import transformer_engine.common.recipe as R
    import transformer_engine.pytorch.attention.dot_product_attention.backends as B_
    from transformer_engine.pytorch.cpp_extensions.fused_attn import FusedAttnBackend
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
    import transformer_engine_torch as tex
    dev = torch.device('cuda', 0)
    env = {'torch': torch.__version__, 'te': transformer_engine.__version__, 'cuda_cap': list(torch.cuda.get_device_capability(dev)), 'gpu': torch.cuda.get_device_name(dev), 'cudnn': torch.backends.cudnn.version(), 'NVTE_FP8_DPA_BWD': os.environ.get('NVTE_FP8_DPA_BWD')}
    orig = B_.fused_attn_bwd
    sig = inspect.signature(orig)
    cap = {}

    def wrapper(*args, **kwargs):
        b = sig.bind(*args, **kwargs)
        b.apply_defaults()
        first = 'a' not in cap
        if first:
            cap['a'] = dict(b.arguments)
        ret = orig(*args, **kwargs)
        if first:
            cap['ret'] = ret
        return ret
    B_.fused_attn_bwd = wrapper
    q = torch.zeros(1, S_LEN, H, HD, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(1, S_LEN, HKV, HD, dtype=torch.bfloat16, device=dev)
    v = torch.zeros(1, S_LEN, HKV, HD, dtype=torch.bfloat16, device=dev)
    q[..., 1] = 0.5
    k[..., 0] = 1.0
    v[0, 0::2, :, 0] = float(V_LO)
    v[0, 1::2, :, 0] = float(V_HI)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    dpa = te.DotProductAttention(num_attention_heads=H, kv_channels=HD, num_gqa_groups=HKV, attention_dropout=0.0, qkv_format='bshd', attn_mask_type='causal', softmax_scale=C_SCALE)
    rec = R.DelayedScaling(fp8_format=R.Format.HYBRID, margin=0, amax_history_len=1024, amax_compute_algo='max', fp8_dpa=True, fp8_mha=False)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        with te.fp8_autocast(enabled=True, fp8_recipe=rec):
            y = dpa(q, k, v)
    g = torch.zeros_like(y)
    g.view(1, S_LEN, H, HD)[IDX] = float(A_HALF)
    y.backward(g)
    torch.cuda.synchronize()
    B_.fused_attn_bwd = orig
    return dict(torch=torch, tex=tex, Float8Tensor=Float8Tensor, Float8TensorStorage=Float8TensorStorage, FusedAttnBackend=FusedAttnBackend, orig=orig, cap=cap, env=env, dev=dev)

def _raw(t):
    import torch
    if getattr(t, '_data', None) is not None:
        return t._data
    return t.contiguous().view(torch.int16) if t.element_size() == 2 else t.contiguous().view(torch.int32)

def _deq(t):
    import torch
    return t.dequantize(dtype=torch.float32) if hasattr(t, 'dequantize') else t.float()

def _gates_captured(S):
    tex, F8S, FAB = (S['tex'], S['Float8TensorStorage'], S['FusedAttnBackend'])
    env, cap = (S['env'], S['cap'])
    g = {'G-ENV': env['torch'].startswith('2.13.') and env['te'].startswith('2.13.') and (env['cuda_cap'] == [9, 0])}
    a = cap.get('a')
    if a is None:
        g['G-BACKEND'] = False
        g['G-SCALE'] = False
        return (g, {'captured': False})
    info = {'captured': True, 'backend': int(a['fused_attention_backend']), 'fp8_backend': int(FAB['FP8']), 'aux_len': len(a['aux_ctx_tensors']), 'qkv_layout': a['qkv_layout'], 'attn_mask_type': a['attn_mask_type'], 'attn_scale': a['attn_scale'], 'deterministic': a['deterministic']}
    f8 = {n: a[n] for n in ('q', 'k', 'v', 'o', 'd_o')}
    info['types'] = {n: type(t).__name__ for n, t in f8.items()}
    info['shapes'] = {n: list(t._data.shape) if getattr(t, '_data', None) is not None else None for n, t in f8.items()}
    info['fp8_dtypes'] = {n: str(getattr(t, '_fp8_dtype', None)) for n, t in f8.items()}
    info['scale_inv'] = {n: float(t._scale_inv.reshape(-1)[0]) if hasattr(t, '_scale_inv') else None for n, t in f8.items()}
    ok_types = all((isinstance(t, F8S) for t in f8.values()))
    ok_dt = ok_types and all((f8[n]._fp8_dtype == tex.DType.kFloat8E4M3 for n in ('q', 'k', 'v', 'o'))) and (f8['d_o']._fp8_dtype == tex.DType.kFloat8E5M2)
    g['G-BACKEND'] = info['backend'] == info['fp8_backend'] and info['aux_len'] == 3 and ok_types and ok_dt
    g['G-SCALE'] = ok_types and all((v_ == 1.0 for v_ in info['scale_inv'].values())) and all((float(a[n].scale.reshape(-1)[0]) == 1.0 for n in ('s_quantizer', 'dp_quantizer', 'dqkv_quantizer')))
    return (g, info)

def _fresh_quantizers(S):
    torch, a = (S['torch'], S['cap']['a'])
    qs = {}
    for n in ('s_quantizer', 'dp_quantizer', 'dqkv_quantizer'):
        q_ = a[n].copy()
        q_.scale = torch.ones_like(a[n].scale)
        q_.amax = torch.zeros_like(a[n].amax)
        qs[n] = q_
    return qs

def _call(S, o, d_o):
    a2 = dict(S['cap']['a'])
    a2['o'], a2['d_o'] = (o, d_o)
    a2.update(_fresh_quantizers(S))
    dq, dk, dv, *_ = S['orig'](**a2)
    S['torch'].cuda.synchronize()
    return {'dq': _deq(dq), 'dk': _deq(dk), 'dv': _deq(dv), 'raw': tuple((_raw(x).clone() for x in (dq, dk, dv)))}

def _mk(S, src, raw):
    if isinstance(src, S['Float8Tensor']):
        t = S['Float8Tensor'].make_like(src, data=raw)
    else:
        t = S['Float8TensorStorage'](data=raw, fp8_scale_inv=src._scale_inv, fp8_dtype=src._fp8_dtype, data_transpose=None, quantizer=src._quantizer)
    if hasattr(t, '_transpose'):
        t._transpose = None
        if hasattr(t, '_transpose_invalid'):
            t._transpose_invalid = True
    return t

def _bytes_equal(r1, r2):
    import torch
    return all((bool(torch.equal(x, y)) for x, y in zip(r1, r2)))

def _capture_report(S):
    torch, a, ret = (S['torch'], S['cap']['a'], S['cap'].get('ret'))
    if ret is None:
        return {'captured_outputs': False}
    dq, dk, dv = (_deq(x) for x in ret[:3])
    o_act = float(a['o']._data.view(torch.float8_e4m3fn)[IDX].float()) * float(a['o']._scale_inv.reshape(-1)[0])
    col = dv[0, :, HEAD // (H // HKV), COORD]
    return {'captured_outputs': True, 'o_active': o_act, 'dQ_active': float(dq[IDX]), 'dV_col_rows_le_63_unique': sorted({float(x) for x in col[:ROW + 1].tolist()}), 'dV_col_rows_gt_63_maxabs': float(col[ROW + 1:].abs().max()), 'model_dV': float(P_ROW * A_HALF)}

def plumbing():
    S = _gpu_setup()
    g, info = _gates_captured(S)
    res = {'mode': 'plumbing', 'env': S['env'], 'captured': info, 'gates': g}
    if g.get('G-BACKEND') and g.get('G-SCALE'):
        a = S['cap']['a']
        o_same = _mk(S, a['o'], a['o']._data.clone())
        do_same = _mk(S, a['d_o'], a['d_o']._data.clone())
        r1 = _call(S, o_same, do_same)
        r2 = _call(S, o_same, do_same)
        res['gates']['G-REPEAT(pass-through, bytes)'] = _bytes_equal(r1['raw'], r2['raw'])
        res['out_shapes'] = [list(r1[n].shape) for n in ('dq', 'dk', 'dv')]
        res['out_raw_dtypes'] = [str(x.dtype) for x in r1['raw']]
        res['out_finite'] = [bool(S['torch'].isfinite(r1[n]).all()) for n in ('dq', 'dk', 'dv')]
    return res

def read():
    S = _gpu_setup()
    torch = S['torch']
    g, info = _gates_captured(S)
    res = {'mode': 'read', 'env': S['env'], 'captured': info}
    gates = dict(g)
    if not (g.get('G-BACKEND') and g.get('G-SCALE')):
        res['gates'] = gates
        res['reading'] = read_rule(gates, {})
        return res
    a = S['cap']['a']
    e4, e5 = (torch.float8_e4m3fn, torch.float8_e5m2)
    o_raw0 = a['o']._data
    cells, _ = oracle()
    outs, bytes_ok, repeat_ok, local_ok, uniform_ok = ({}, True, True, True, True)
    for (ctx, sg, tu), c in cells.items():
        k_ = key(ctx, sg, tu)
        dor = torch.zeros_like(a['d_o']._data)
        dor[IDX] = torch.tensor([float(c['h'])], dtype=torch.float32, device=dor.device).to(e5).view(torch.uint8)[0]
        d_o = _mk(S, a['d_o'], dor)
        arm = {}
        for name, X in (('F', c['F']), ('B', c['B'])):
            orr = o_raw0.clone()
            orr[IDX] = torch.tensor([float(X)], dtype=torch.float32, device=orr.device).to(e4).view(torch.uint8)[0]
            o = _mk(S, a['o'], orr)
            od = o._data.view(e4).float() * float(o._scale_inv.reshape(-1)[0])
            dd = d_o._data.view(e5).float() * float(d_o._scale_inv.reshape(-1)[0])
            mask = torch.ones_like(o._data, dtype=torch.bool)
            mask[IDX] = False
            bytes_ok &= float(od[IDX]) == float(X) and float(dd[IDX]) == float(c['h']) and (int((dd != 0).sum()) == 1) and bool(torch.equal(o._data[mask], o_raw0[mask]))
            r1 = _call(S, o, d_o)
            r2 = _call(S, o, d_o)
            repeat_ok &= _bytes_equal(r1['raw'], r2['raw'])
            col = r1['dv'][0, :, HEAD // (H // HKV), COORD]
            uniform_ok &= bool((col[:ROW + 1] == float(P_ROW * c['h'])).all()) and bool((col[ROW + 1:] == 0).all())
            arm[name] = r1
        local_ok &= bool(torch.equal(arm['F']['raw'][2], arm['B']['raw'][2]))
        outs[k_] = arm
    gates.update({'G-BYTES': bytes_ok, 'G-UNIFORM': uniform_ok, 'G-LOCAL': local_ok, 'G-REPEAT': repeat_ok})
    res['gates'] = gates
    res['capture_call'] = _capture_report(S)
    if not all(gates.values()):
        res['reading'] = read_rule(gates, {})
        return res
    T, absq = extract_T(outs)
    for (ctx, sg, tu), c in cells.items():
        k_ = key(ctx, sg, tu)
        absq[k_].update({'model_F': float(c['dQ_F']), 'model_B': float(c['dQ_B'])})
    res['T'] = T
    res['reported'] = {'abs_dQ': absq, 'dK_maxabs_contrast': {k_: float((outs[k_]['F']['dk'] - outs[k_]['B']['dk']).abs().max()) for k_ in outs}}
    res['reading'] = read_rule(gates, T)
    return res

def main():
    ap = argparse.ArgumentParser()
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument('--selftest', action='store_true')
    m.add_argument('--plumbing', action='store_true')
    m.add_argument('--read', action='store_true')
    ap.add_argument('--out')
    args = ap.parse_args()
    res = selftest() if args.selftest else plumbing() if args.plumbing else read()
    txt = json.dumps(res, indent=1, default=str)
    print(txt)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(txt + '\n')
    if args.selftest and (not res['ok']):
        sys.exit(1)
if __name__ == '__main__':
    main()
