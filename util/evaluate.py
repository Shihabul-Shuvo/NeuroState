import os

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import expit, logsumexp, softmax

from .utils import log, save_json, load_json, read_jsonl, stack
from .hypotheses import HYPS, nuisance_set
from .rule import VARIANTS, robust_rule, posterior, variant, forecasters, log_score
from .metrics import attribution, risk_coverage, coverage_error
from .bootstrap import participant_means, participant_bootstrap, holm
from .engine import EVIDENCE, units, load_set, load_model
from .injections import INJECTIONS, TARGET
from .simulate import stationary


FORECASTERS = ('C0', 'C1n', 'C1', 'C2', 'C3')
INTERVALS = ('C1n', 'C1', 'C2', 'C3')
COVERAGE_GRID = np.linspace(0.05, 1.0, 96)
CATEGORIES = ('unique correct', 'unique wrong', 'set covers', 'set misses', 'rejected')


def scores_of(recs, evidence=EVIDENCE):
    return {ev: stack(recs, f'S_{ev}') for ev in evidence}


def finite(recs, key):
    return np.nan_to_num(stack(recs, key), nan=-np.inf)


def calibration(ws, name):
    calib = load_json(ws.models / f'{name}_calib.json')
    calib['stack'] = {k: np.asarray(v) for k, v in calib['stack'].items()}
    return calib


def label(plaus):
    return '{' + ','.join(h for h, p in zip(HYPS, plaus) if p) + '}'


def decisions(S, slds, calib, args, pi, rho, nominal):
    thr = args.unique_threshold
    out = {'SLDS posterior': {'forced': (slds >= 0.5).astype(int), 'unique': np.maximum(slds, 1.0 - slds) >= thr}}
    logits = np.log(pi) + S[..., nominal] / args.Tc
    so = softmax(np.stack([logits[:, 0], logits[:, 1], logsumexp(logits[:, 2:], 1)], 1), 1)
    out['System/observer'] = {'forced': so.argmax(1), 'unique': so.max(1) >= thr}
    for name, post in (('Nominal BMS', posterior(S[..., [nominal]], pi, np.ones(1), args.Tc)), ('Integrated BMS', posterior(S, pi, rho, args.Tc))):
        out[name] = {'forced': post.argmax(1), 'unique': post.max(1) >= thr, 'conf': post.max(1), 'top': post.max(1)}
    rule = robust_rule(S, pi, calib['mu']['full'], calib['sd']['full'], args, rho=rho)
    out['NeuroState'] = {'forced': rule['forced'], 'unique': rule['unique'], 'conf': rule['margin'], 'top': rule['top']}
    return out, rule


def verdicts(rule, y):
    n = len(y)
    covers = rule['plaus'][np.arange(n), y]
    size = rule['plaus'].sum(1)
    cats = np.select([rule['rejected'], (size == 1) & covers, size == 1, covers], ['rejected', 'unique correct', 'unique wrong', 'set covers'],
                     'set misses')
    return {HYPS[c]: {k: float(np.mean(cats[y == c] == k)) for k in CATEGORIES} for c in range(len(HYPS))}, covers


def sweep(args, ws, calib, pi, eta, rho, nominal):
    recs = read_jsonl(ws.scores / 'sim_sweep.jsonl')
    _, meta = load_set(ws, 'sim_sweep')
    meta = meta.iloc[[r['i'] for r in recs]].reset_index(drop=True)
    W, rule = forecasters({'full': stack(recs, 'S_full')}, calib, args, pi, eta, rho, nominal, calib['stack']['bold'])
    F, Fk = finite(recs, 'F_bold'), finite(recs, 'Fk_bold')
    ls = {name: log_score(W[name], F) for name in ('C1', 'C2')}
    ls['C3'] = log_score(W['C3'], F, Fk, rule['rejected'], rho)
    rows = []
    for delta in sorted(meta['delta'].unique()):
        sel = (meta['delta'] == delta).to_numpy()
        stronger = max(('C1', 'C2'), key=lambda name: ls[name][sel].mean())
        diff = participant_means(ls['C3'][sel] - ls[stronger][sel], meta['sub'][sel])
        rows.append({'delta': float(delta), 'stronger': stronger, **participant_bootstrap(diff.to_numpy(), args.n_boot, args.seed, args.ci),
                     **{f'logscore_{name}': float(v[sel].mean()) for name, v in ls.items()}})
    base = next((r for r in rows if r['delta'] == 0.0), None)
    return rows, {'m0': args.m0, 'cost_at_zero': None if base is None else -base['point'],
                  'noninferior': None if base is None else bool(base['lo'] > -args.m0)}


def identifiability(args, ws, calib, pi, rho):
    path = ws.scores / 'sim_identifiability.jsonl'
    if not path.exists():
        return None
    recs = read_jsonl(path)
    _, meta = load_set(ws, 'sim_identifiability')
    meta = meta.iloc[[r['i'] for r in recs]].reset_index(drop=True)
    weights = hermegauss(args.gh_nodes)[1]
    true = logsumexp(np.log(weights / weights.sum()) + stack(recs, 'S_true'), -1)
    meta['estar'] = expit(-np.abs(true[:, 1] - true[:, 2]))
    meta['unresolved'] = ~robust_rule(stack(recs, 'S_full'), pi, calib['mu']['full'], calib['sd']['full'], args, rho=rho)['unique']
    grid = meta.groupby(['snr', 'latency_sd'])[['estar', 'unresolved']].mean()
    snr, sd = sorted(meta['snr'].unique()), sorted(meta['latency_sd'].unique())
    pick = lambda key: [[float(grid.loc[(a, b), key]) for b in sd] for a in snr]
    return {'snr': snr, 'latency_sd': sd, 'estar': pick('estar'), 'unresolved': pick('unresolved'), 'draws': int(len(meta) / (len(snr) * len(sd)))}


def evaluate_sim(args, ws):
    eta, rho, nominal = nuisance_set(args)
    pi = np.asarray(args.prior)
    calib = calibration(ws, 'sim')
    recs = read_jsonl(ws.scores / 'sim_test.jsonl')
    _, meta = load_set(ws, 'sim_test')
    meta = meta.iloc[[r['i'] for r in recs]].reset_index(drop=True)
    y = meta['cls'].to_numpy()
    near = stack(recs, 'estar') >= args.near_threshold
    scores = scores_of(recs)
    out, rule = decisions(scores['full'], stack(recs, 'slds'), calib, args, pi, rho, nominal)
    table = {name: attribution(y, near, d['forced'], d['unique'], args, d.get('conf'), d.get('top')) for name, d in out.items()}
    curves = {name: risk_coverage(out[name]['conf'], out[name]['forced'] == y, COVERAGE_GRID) for name in ('Nominal BMS', 'Integrated BMS', 'NeuroState')}
    bars, covers = verdicts(rule, y)
    kept = ~rule['rejected']
    text = {'n_events': int(len(y)), 'n_near': int(near.sum()), 'unique_other': 100.0 * float(rule['unique'][~near].mean()),
            'cover_near': 100.0 * float(covers[near & kept].mean()), 'cover_other': 100.0 * float(covers[~near & kept].mean()),
            'rejected': 100.0 * float(rule['rejected'].mean())}
    ablation = {}
    for name, kw in VARIANTS:
        r = variant(scores, calib, args, pi, eta, rho, nominal, **kw)[0]
        ablation[name] = attribution(y, near, r['forced'], r['unique'], args, r['margin'], r['top'])
    rows, noninf = sweep(args, ws, calib, pi, eta, rho, nominal)
    log(f'evaluate: {len(y)} simulated test events, {near.sum()} near-equivalent')
    return {'table': table, 'risk_coverage': {'coverage': COVERAGE_GRID, 'operating_point': args.coverage, **curves}, 'verdicts': bars, 'text': text,
            'ablation': ablation, 'sweep': rows, 'noninferiority': noninf, 'identifiability': identifiability(args, ws, calib, pi, rho)}


def operating_point(model):
    A, Q = model.A.numpy(), np.exp(model.log_q.numpy())
    W = model.W_e.numpy()
    sig = np.diag(W @ stationary(A, Q) @ W.T)
    lat = (model.hrf_pop[0] + model.hrf_sub[:, 0]).numpy()
    return float(10.0 * np.log10(np.median(sig / np.exp(2.0 * model.log_se.numpy())))), float(lat.std())


def unit_events(args, ws, unit, pi, eta, rho, nominal):
    calib = calibration(ws, unit['name'])
    recs = read_jsonl(ws.scores / f'{unit["name"]}_test.jsonl')
    scores = scores_of(recs)
    frame = pd.DataFrame({'unit': unit['name'], 'sub': [r['sub'] for r in recs], 'i': [r['i'] for r in recs]})
    for mod in ('bold', 'eeg'):
        W, rule = forecasters(scores, calib, args, pi, eta, rho, nominal, calib['stack'][mod])
        F, Fk, n = finite(recs, f'F_{mod}'), finite(recs, f'Fk_{mod}'), stack(recs, f'n_{mod}')
        for name in FORECASTERS:
            frame[f'{mod}_{name}'] = -(log_score(W[name], F, Fk, rule['rejected'], rho) if name == 'C3' else log_score(W[name], F)) / n
        if mod == 'bold':
            frame['bold_C3_alt'] = np.where(rule['rejected'], frame['bold_C1'], frame['bold_C3'])
            frame['branch'] = np.select([rule['rejected'], rule['unique']], ['rejected', 'unique'], 'unresolved')
            frame['verdict'] = [label(p) for p in rule['plaus']]
            for name, kw in VARIANTS:
                r, Wv, rf = variant(scores, calib, args, pi, eta, rho, nominal, **kw)
                frame[f'variant_{name}'] = -log_score(Wv, F, Fk, r['rejected'], rf) / n
    pits = {name: np.concatenate([np.ravel(r[f'pit_{name}']) for r in recs]) for name in INTERVALS}
    return frame, pits, recs


def injection_shares(args, ws, unit, pi, rho):
    calib = calibration(ws, unit['name'])
    recs = read_jsonl(ws.scores / f'{unit["name"]}_injection.jsonl')
    S = stack(recs, 'S_full')
    rule = robust_rule(S, pi, calib['mu']['full'], calib['sd']['full'], args, rho=rho)
    return pd.DataFrame({'kind': [r['kind'] for r in recs], 'SLDS': stack(recs, 'slds') >= 0.5,
                         'Int. BMS': posterior(S, pi, rho, args.Tc).argmax(1) == 1, 'NeuroState': rule['unique'] & rule['plaus'][:, 1],
                         **{f'share_{h}': rule['unique'] & rule['plaus'][:, h] for h in range(len(HYPS))}})


def contrast(frame, a, b, args, scale=1e3):
    values = participant_means(scale * (frame[a] - frame[b]), frame['sub'])
    return {**participant_bootstrap(values.to_numpy(), args.n_boot, args.seed, args.ci), 'improved': int((values < 0).sum()),
            'participants': list(values.index), 'values': values.to_numpy()}


def example_event(frame, recs, args):
    sel = frame.assign(gain=frame['bold_C2'] - frame['bold_C3'])
    pool = sel[sel['verdict'] == '{HN,HD}']
    row = (pool if len(pool) else sel[sel['branch'] == 'unresolved'] if (sel['branch'] == 'unresolved').any() else sel).sort_values('gain').iloc[-1]
    rec = next(r for r in recs if r['i'] == row['i'])
    keys = ('parcel', 'trace_t', 'trace_y', 'plaus', 'w_rule', 'band_C2', 'band_C3')
    return {'unit': row['unit'], 'sub': row['sub'], 't0': rec['t0'], 'verdict': row['verdict'], 'gain': float(row['gain']),
            'split': [args.history, args.history + args.attribution], **{k: rec[k] for k in keys}}


def evaluate_real(args, ws):
    eta, rho, nominal = nuisance_set(args)
    pi = np.asarray(args.prior)
    frames, pits, injections, points, example = [], {name: [] for name in INTERVALS}, [], [], None
    for unit in units(args, ws):
        frame, p, recs = unit_events(args, ws, unit, pi, eta, rho, nominal)
        frames.append(frame)
        for name in INTERVALS:
            pits[name].append(p[name])
        injections.append(injection_shares(args, ws, unit, pi, rho))
        points.append(operating_point(load_model(ws, unit)[0]))
        if example is None:
            example = example_event(frame, recs, args)
    frame, inj = pd.concat(frames, ignore_index=True), pd.concat(injections, ignore_index=True)
    ladder = {}
    for name in FORECASTERS:
        ladder[name] = {'bold': float(participant_means(frame[f'bold_{name}'], frame['sub']).mean()),
                        'eeg': float(participant_means(frame[f'eeg_{name}'], frame['sub']).mean()),
                        'delta': None if name == 'C2' else contrast(frame, f'bold_{name}', 'bold_C2', args)}
    primary = {'C3 vs C1': contrast(frame, 'bold_C3', 'bold_C1', args), 'C3 vs C2': ladder['C3']['delta']}
    for (key, s), p in zip(primary.items(), holm([s['p'] for s in primary.values()])):
        s['p_holm'] = float(p)
    branches = {b: {'share': 100.0 * float(np.mean(frame['branch'] == b)),
                    'delta': contrast(frame[frame['branch'] == b], 'bold_C3', 'bold_C2', args)['point'] if (frame['branch'] == b).any() else None}
                for b in ('unique', 'unresolved', 'rejected')}
    unique = frame.loc[frame['branch'] == 'unique', 'verdict'].value_counts()
    unresolved = frame.loc[frame['branch'] == 'unresolved', 'verdict'].value_counts()
    rise = lambda kind, col: 100.0 * float(inj.loc[inj['kind'] == kind, col].mean() - inj.loc[inj['kind'] == 'none', col].mean())
    injection = {kind: {**{m: rise(kind, m) for m in ('SLDS', 'Int. BMS', 'NeuroState')},
                        'class': HYPS[TARGET[kind]], 'share': 100.0 * float(inj.loc[inj['kind'] == kind, f'share_{TARGET[kind]}'].mean())}
                 for kind in INJECTIONS if kind in TARGET}
    injection['latent_switch'] = {m: 100.0 * float(inj.loc[inj['kind'] == 'latent_switch', m].mean()) for m in ('SLDS', 'Int. BMS', 'NeuroState')}
    snr, sd = np.array(points).T
    results = {
        'events': int(len(frame)), 'events_per_seed': float(len(frame) / args.seeds), 'participants': int(frame['sub'].nunique()),
        'ladder': ladder, 'primary': primary, 'per_participant': ladder['C3']['delta'],
        'coverage': {'levels': args.coverage_levels, **{name: coverage_error(np.concatenate(pits[name]), args.coverage_levels) for name in INTERVALS}},
        'branches': branches, 'rejected_as_C1': contrast(frame, 'bold_C3_alt', 'bold_C2', args)['point'],
        'unique_verdicts': unique.to_dict(), 'unresolved_sets': unresolved.to_dict(),
        'ablation': {name: contrast(frame, f'variant_{name}', 'bold_C2', args) for name, _ in VARIANTS},
        'injections': injection, 'example': example,
        'operating_range': {'snr': [float(snr.min()), float(snr.max())], 'latency_sd': [float(sd.min()), float(sd.max())]},
    }
    if os.path.exists(ws.data / 'preprocess_summary.json'):
        results['preprocess'] = load_json(ws.data / 'preprocess_summary.json')
    if args.offline_results:
        offline = load_json(args.offline_results)['real']
        results['offline'] = {'delta': offline['ladder']['C3']['delta'], 'nll_shift': offline['ladder']['C3']['bold'] - ladder['C3']['bold']}
    log(f'evaluate: {len(frame)} held-out events from {frame["sub"].nunique()} participants')
    return results


def flatten(node, prefix=()):
    if isinstance(node, dict):
        return [row for k, v in node.items() for row in flatten(v, prefix + (str(k),))]
    if isinstance(node, (int, float, np.integer, np.floating, bool)) and not isinstance(node, np.ndarray):
        return [{'key': '/'.join(prefix), 'value': float(node)}]
    return []


def stage_evaluate(args, ws):
    results = {args.experiment: evaluate_sim(args, ws) if args.experiment == 'sim' else evaluate_real(args, ws)}
    save_json(results, ws.metrics / 'results.json')
    pd.DataFrame(flatten(load_json(ws.metrics / 'results.json'))).to_csv(ws.metrics / 'summary.csv', index=False)
    log(f'evaluate: results written to {ws.metrics}')
