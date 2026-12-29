#!/usr/bin/env python3
"""Recompute the supplied result tables with Python's standard library."""
import argparse
import csv
import json
import math
import statistics
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Recomputed value differs from the supplied result: {a} vs {b}")


def require(condition, label):
    if not condition:
        raise ValueError(f"Unexpected {label}")


def compute_summary():
    data = read('compute_summary.json')
    groups = data['run_groups']
    require(groups == [
        dict(gpus_per_run=8, runs=123, gpu_hours=6899.54),
        dict(gpus_per_run=4, runs=10, gpu_hours=178.50),
    ], 'training groups')
    require(sum(g['runs'] for g in groups) == data['number_of_runs'] == 133, 'training run count')
    parents = data['parent_prefixes']
    require(data['additional_parent_prefixes'] == 3 and parents == dict(
        model='1.5B', first_step=0, last_step=2999, gpus_per_prefix=8, gpu_hours=168.22
    ), 'parent prefixes')
    hours = sum(Decimal(str(g['gpu_hours'])) for g in [*groups, parents])
    require(hours == Decimal(str(data['total_gpu_hours'])) == Decimal('7246.26')
            and round(hours) == data['display_gpu_hours'] == 7246, 'GPU-hour total')
    schedule = data['390M_20k_schedule']
    require(schedule == dict(runs=25, median=85, min=66, max=178), '390M schedule')
    return dict(number_of_runs=sum(g['runs'] for g in groups), run_groups=groups,
                additional_parent_prefixes=data['additional_parent_prefixes'], parent_prefixes=parents,
                total_gpu_hours=float(hours), display_gpu_hours=round(hours),
                **{'390M_20k_schedule': schedule})


def store_intervals():
    with (HERE / 'store_endpoints.csv').open(encoding='utf-8', newline='') as stream:
        data = list(csv.DictReader(stream))
    require(len(data) == len({(r['bits'], r['policy'], r['seed'], r['store_at_evaluation'])
                              for r in data}) == 52, 'store endpoints')
    expected = read('store_intervals.json')
    out = []
    for model in expected['analyses']:
        bits, mode = model['bits'], model['store_at_evaluation']
        values = {(r['policy'], int(r['seed'])): float(r['validation_loss']) for r in data
                  if int(r['bits']) == bits and r['store_at_evaluation'] == mode}
        policies = model['policies_in_model']
        seeds = [0, 1]
        a, s = len(policies), len(seeds)
        grand = statistics.mean(values[p, seed] for p in policies for seed in seeds)
        arm_means = {p: statistics.mean(values[p, seed] for seed in seeds) for p in policies}
        seed_means = {seed: statistics.mean(values[p, seed] for p in policies) for seed in seeds}
        residuals = [values[p, seed] - arm_means[p] - seed_means[seed] + grand
                     for p in policies for seed in seeds]
        df = (a - 1) * (s - 1)
        sd = math.sqrt(sum(x*x for x in residuals) / df)
        require(df == model['pooled_df'] and model['paired_df'] == 1, 'degrees of freedom')
        close(sd, model['residual_sd'])
        pooled_se = sd * math.sqrt(2 / s)
        for c in model['contrasts']:
            p, q = c['policy_a'], c['policy_b']
            differences = [values[p, seed] - values[q, seed] for seed in seeds]
            mean = statistics.mean(differences)
            half_width = model['pooled_t975'] * pooled_se
            paired_se = abs(differences[0] - differences[1]) / 2
            paired_half_width = model['paired_t975'] * paired_se
            interval = [mean-half_width, mean+half_width]
            paired = [mean-paired_half_width, mean+paired_half_width]
            close(mean, c['mean_difference'])
            for seed in seeds:
                close(differences[seed], c['per_seed'][f's{seed}'])
            close(paired_se, c['paired_standard_error'])
            require(len(c['pooled_ci95']) == len(c['paired_ci95']) == 2, 'interval length')
            for x, y in zip(interval, c['pooled_ci95']): close(x, y)
            for x, y in zip(paired, c['paired_ci95']): close(x, y)
            margin = expected['equivalence_margin_nats']
            equivalent = interval[0] > -margin and interval[1] < margin
            different = interval[0] > 0 or interval[1] < 0
            verdict = ('RESOLVED-BUT-EQUIVALENT' if different else 'EQUIVALENT') if equivalent else ('DIFFERENT' if different else 'INCONCLUSIVE')
            if verdict != c['pooled_verdict']:
                raise ValueError(f'Contrast verdict differs: {p} minus {q}: {verdict}')
            out.append({'bits': bits, 'store_at_evaluation': mode, 'policy_a': p, 'policy_b': q,
                        'seed0_difference': differences[0], 'seed1_difference': differences[1],
                        'mean_difference': mean, 'pooled_df': df,
                        'pooled_lower95': interval[0], 'pooled_upper95': interval[1],
                        'pooled_verdict': verdict, 'paired_df': 1,
                        'paired_lower95': paired[0], 'paired_upper95': paired[1]})
    return out


def attention_tables():
    out = []
    for group in read('attention_runs.json')['groups']:
        for row in group['runs']:
            reference, = [r for r in group['runs'] if r['outcome'] == 'reference'
                          and r.get('seed', 0) == row.get('seed', 0)]
            training_gap = float(Decimal(str(row['late_training_loss']))-Decimal(str(reference['late_training_loss'])))
            validation_gap = float(Decimal(str(row['validation_loss']))-Decimal(str(reference['validation_loss'])))
            close(training_gap, row.get('training_gap', 0.))
            close(validation_gap, row.get('validation_gap', 0.))
            out.append({'comparison': group['name'], 'policy': row['policy'], 'seed': row.get('seed', 0),
                        'rounding_seed': row.get('rounding_seed', ''), 'outcome': row['outcome'],
                        'last_step': row['last_step'], 'late_training_loss': row.get('late_training_loss'),
                        'validation_loss': row.get('validation_loss'), 'late_max_logit': row.get('late_max_logit'),
                        'training_gap': training_gap, 'validation_gap': validation_gap,
                        'failure_onset': row.get('failure_onset', ''),
                        'first_logit_1e3': row.get('first_logit_1e3', '')})
    return out


def attention_costs():
    data = read('attention_costs.json')
    out = []
    paths = data['training_paths']['paths']
    base = statistics.median(r['median_step_ms'] for r in paths[0]['runs'])
    for path in paths:
        step = statistics.median(r['median_step_ms'] for r in path['runs'])
        peak = max(r['peak_gib'] for r in path['runs'])
        close(step, path['reported_step_ms'])
        close(round(step / base, 2), path['reported_relative'])
        close(peak, path['reported_peak_gib'])
        out.append({'measurement': 'Table 3', 'path': path['path'], 'step_ms': step, 'relative_step': round(step / base, 2),
                    'peak_gib': peak, 'runs': len(path['runs'])})
    keep = data['keep_bf16_copy']
    increase = round(keep['with_copy']['peak_gib'] - keep['without_copy']['peak_gib'], 1)
    close(increase, keep['reported_peak_increase_gib'])
    out.append({'measurement': 'keep a BF16 copy of every attention output', 'path': 'with minus without',
                'step_ms': keep['with_copy']['step_ms'] - keep['without_copy']['step_ms'],
                'relative_step': round(keep['with_copy']['step_ms'] / keep['without_copy']['step_ms'], 3),
                'peak_gib': increase, 'runs': 1})
    d = data['d_from_probabilities']
    extra = 100 * (d['d_from_probabilities_ms'] / d['d_from_saved_output_ms'] - 1)
    close(round(extra), d['reported_extra_percent'])
    out.append({'measurement': 'D from probabilities in one backward call', 'path': 'extra percent over D from the saved output',
                'step_ms': d['d_from_probabilities_ms'] - d['d_from_saved_output_ms'], 'relative_step': round(1 + extra / 100, 3),
                'peak_gib': '', 'runs': 1})
    return out


def te_gradient_probe():
    data = read('te_gradient_probe.json')
    out = []

    def summary(values):
        n = len(values)
        mean = sum(values) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
        return {'positive': sum(1 for v in values if v > 0), 'n': n, 't': mean / (sd / math.sqrt(n)) if sd > 0 else float('nan')}

    for state, entry in data['states'].items():
        counts = {'reuse_larger_in_all_windows': 0, 'reuse_beyond_three_se': 0,
                  'independent_beyond_three_se': 0,
                  'nearest_response_beyond_three_se': 0, 'nearest_without_dependence_beyond_three_se': 0}
        require(set(entry['layers']) == {str(i) for i in range(16)}, 'TE layers')
        for layer, q in entry['layers'].items():
            require(len(q) == 4 and all(len(v) == 8 for v in q.values()), 'TE windows')
            s = {k: summary(v) for k, v in q.items()}
            counts['reuse_larger_in_all_windows'] += s['reuse_minus_independent']['positive'] == s['reuse_minus_independent']['n']
            counts['reuse_beyond_three_se'] += s['reuse_minus_independent']['t'] > 3
            counts['independent_beyond_three_se'] += abs(s['independent']['t']) > 3
            counts['nearest_response_beyond_three_se'] += s['nearest_response']['t'] > 3
            counts['nearest_without_dependence_beyond_three_se'] += abs(s['nearest_without_dependence']['t']) > 3
        for key, value in counts.items():
            close(value, data['reported_counts'][state][key])
        out.append({'state': state, 'layers': len(entry['layers']), **counts})
    return out


def jackknife_contrast(states, terms, t975):
    point = sum(weight * states[key]['energy'] for key, weight in terms)
    n = len(states[terms[0][0]]['energy_leave_one_block_out'])
    leave_out = [sum(weight * states[key]['energy_leave_one_block_out'][i] for key, weight in terms)
                 for i in range(n)]
    centre = statistics.mean(leave_out)
    se = math.sqrt((n-1)/n * sum((x-centre)**2 for x in leave_out))
    return {'mean': point, 'standard_error': se, 'lower95': point-t975*se, 'upper95': point+t975*se}


def continuation():
    d = read('continuation_states.json')
    all_states = {(x['seed'], x['step'], x['policy']): x for x in d['states']}
    out, gains, projections = [], [], []
    for seed in [0, 1]:
        states = {policy: x for (s, step, policy), x in all_states.items() if s == seed and step == 6749}
        for name, terms in [
            ('U/R minus unconsumed control', [('U/R', 1), ('store not consumed', -1)]),
            ('U/R minus half unconsumed control', [('U/R', 1), ('store not consumed', -.5)]),
            ('U/U minus unconsumed control', [('U/U', 1), ('store not consumed', -1)]),
            ('U/U minus half unconsumed control', [('U/U', 1), ('store not consumed', -.5)]),
            ('U/U minus U/R', [('U/U', 1), ('U/R', -1)])]:
            out.append({'seed': seed, 'step': 6749, 'contrast': name,
                        **jackknife_contrast(states, terms, d['configuration']['paired_t975'])})
        baseline = all_states[seed, 5999, 'BF16 start']['gain_rms']
        for step in [6249, 6499, 6749]:
            reuse = all_states[seed, step, 'R/R']['gain_rms']
            reference = all_states[seed, step, 'U/R']['gain_rms']
            gains.append({'seed': seed, 'step': step,
                          'mean_log_RR_over_UR': statistics.mean(math.log(a/b) for a, b in zip(reuse, reference)),
                          'layers_RR_below_UR': sum(a < b for a, b in zip(reuse, reference)),
                          'layers_RR_below_start': sum(a < b for a, b in zip(reuse, baseline)),
                          'mean_RR_gain_rms': statistics.mean(reuse), 'mean_UR_gain_rms': statistics.mean(reference)})
    for x in d['states']:
        require(len(x['gain_rms']) == 16 and len(x['energy_leave_one_block_out']) == 8,
                'continuation layers or blocks')
        score = x['weight_projection']
        close(score['mean'] / score['se'], score['t'])
        projections.append({'seed': x['seed'], 'step': x['step'], 'policy': x['policy'],
                            'energy': x['energy'], 'projection_mean': score['mean'],
                            'projection_standard_error': score['se'], 'projection_t': score['t']})
    return out, gains, projections


def normalization():
    d = read('normalization_probe.json')
    out = {}
    for condition in d['results']:
        rows = condition['rows']
        require([r['window'] for r in rows] == list(range(32)), 'normalization windows')
        for r in rows:
            tau = r['tau_w']
            sign = 'positive' if r['T_sym'] > tau else 'negative' if r['T_sym'] < -tau else 'unresolved'
            require(sign == r['resolved'], 'normalization sign')
        control = [r['T_ind'] for r in rows]
        se = statistics.stdev(control) / math.sqrt(len(control))
        mean = statistics.mean(control)
        out[condition['format']] = {
            'median_paired_statistic': statistics.median(r['T_sym'] for r in rows),
            'mean_independent_control': mean,
            'independent_control_z': abs(mean)/se if se else 0.,
            'mean_windowwise_rounding_rms': statistics.mean(r['rms_e'] for r in rows),
            'positive_windows_above_tolerance': sum(r['resolved'] == 'positive' for r in rows),
            'total_windows': len(rows)}
    bf, fp = out['BF16 stochastic'], out['E4M3 stochastic']
    measured = fp['median_paired_statistic'] / bf['median_paired_statistic']
    predicted = (fp['mean_windowwise_rounding_rms'] / bf['mean_windowwise_rounding_rms'])**2
    out['format_comparison'] = {'measured_ratio': measured, 'predicted_squared_rms_ratio': predicted,
                                'ratio_of_measured_to_predicted': measured / predicted}
    return out


def weight_use():
    out = []
    for x in read('weight_use_probe.json')['models']:
        threshold = max(x['unconsumed_store_control_R'])
        count = sum(r > threshold for r in x['original_weight_error_R'])
        close(threshold, x['threshold_largest_unconsumed_control_R'])
        if count != x['layers_above_threshold']:
            raise ValueError('Weight-use layer count differs')
        out.append({'model_seed': x['model_seed'], 'layers_above_unconsumed_control_max': count,
                    'original_error_R_min': min(x['original_weight_error_R']),
                    'unconsumed_control_R_max': threshold, 'fresh_control_R_max': max(x['fresh_copy_control_R'])})
    return out


def calibration():
    data = read('attention_calibration.json')
    distances = data['emulator']['per_layer_relative_distance']
    extrema = {'dq_min_pct': 100*min(r['dQ'] for r in distances),
               'dq_max_pct': 100*max(r['dQ'] for r in distances),
               'dk_min_pct': 100*min(r['dK'] for r in distances),
               'dk_max_pct': 100*max(r['dK'] for r in distances)}
    for key, value in extrema.items(): close(value, data['emulator']['both'][key])
    require(len(distances) == 32, 'emulator distances')
    for step in (999, 1999):
        rows = [r for r in distances if r['checkpoint_step'] == step]
        require(sorted(r['layer'] for r in rows) == list(range(16)), 'calibration layers')
        for field in ('dQ', 'dK'):
            for fn in (min, max):
                key = f'{field.lower()}_{fn.__name__}_pct'
                close(100 * fn(r[field] for r in rows), data['emulator'][f'ckpt{step}'][key])
    emulated = data['emulated_backward_copy_error']
    close(emulated['rms_i8'] / emulated['rms_o8'], emulated['rms_ratio'])
    image = data['image']
    shifts = {}
    for metric, gap in [('validation_loss', 'validation_gap'), ('late_training_loss', 'training_gap')]:
        shift = float(Decimal(str(image['cu129_bf16_seed0_'+metric])) - Decimal(str(image['earlier_bf16_seed0_'+metric])))
        close(shift, image['shift_'+metric])
        worst = image['backward_replacement_seed2_'+gap] + abs(shift)
        close(worst, image['worst_'+gap])
        shifts[metric] = {'software_shift': shift, 'worst_seed2_gap_after_shift': worst}
    copies = {}
    for mode, x in data['TE_wrapper_copy_error'].items():
        ratio = x['root_mean_square_error_replacement'] / x['root_mean_square_error_original']
        close(ratio, x['rms_ratio'])
        copies[mode] = {'rms_ratio': ratio, 'correlation': x['correlation']}
    return {'emulator_percent_distance_range': extrema, 'software_control': shifts, 'wrapper_copy_error': copies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    compute = compute_summary()
    contrasts, gains, projections = continuation()
    tables = {'store_contrasts.csv': store_intervals(), 'attention_tables.csv': attention_tables(),
              'continuation_contrasts.csv': contrasts, 'continuation_gain_drift.csv': gains,
              'continuation_projections.csv': projections, 'weight_use_summary.csv': weight_use(),
              'attention_costs.csv': attention_costs(), 'te_gradient_probe_counts.csv': te_gradient_probe()}
    for name, rows in tables.items():
        with (args.output_dir/name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output_dir/'normalization_summary.json').write_text(json.dumps(normalization(), indent=2) + '\n')
    (args.output_dir/'attention_calibration_summary.json').write_text(json.dumps(calibration(), indent=2) + '\n')
    (args.output_dir/'compute_summary.json').write_text(json.dumps(compute, indent=2) + '\n')
    print(f"Verified {compute['number_of_runs']} runs plus {compute['additional_parent_prefixes']} "
          f"parent prefixes, {compute['total_gpu_hours']:,.2f} GPU-hours.")
    print('Recomputed all store intervals, attention loss gaps, continuation contrasts, gain drift, normalization summaries, '
          'weight-use counts, attention costs and the in-kernel probe counts.')


if __name__ == '__main__':
    main()
