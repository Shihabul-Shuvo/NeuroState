import numpy as np
import pandas as pd
import torch
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm
from tqdm import tqdm

from models import NeuroState, gpb1
from .utils import log, set_seed, ensure_dir, save_json, load_json, append_jsonl, read_jsonl, stack
from .hypotheses import nuisance_set, score_event, near_equivalence, to_grid, tensors, initial
from .rule import forecasters, stacking
from . import simulate as sim
from . import datasets
from .injections import INJECTIONS, inject


EVIDENCE = ('full', 'eeg', 'bold')


class Workspace:
    def __init__(self, root):
        self.root = ensure_dir(root)
        for name in ('data', 'models', 'scores', 'metrics', 'report'):
            setattr(self, name, ensure_dir(self.root / name))


def save_set(ws, name, arrays, meta):
    np.savez_compressed(ws.data / f'{name}.npz', **arrays)
    meta.to_csv(ws.data / f'{name}.csv', index=False)


def load_set(ws, name):
    with np.load(ws.data / f'{name}.npz') as f:
        arrays = {k: f[k] for k in f.files}
    return arrays, pd.read_csv(ws.data / f'{name}.csv')


def concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def item(arrays, i):
    win = {k: v[i] for k, v in arrays.items()}
    ok = np.isfinite(win['tb'])
    return {**win, 'tb': win['tb'][ok], 'y_b': win['y_b'][ok], 'q_b': win['q_b'][ok]}


def project(y, xf):
    return y if xf is None else (y - xf['mean']) @ xf['comps'].T


def window(run, start, T, xf=None):
    sel = (run['tb'] >= start) & (run['tb'] < start + T)
    return {'u': run['u'][start:start + T], 'y_e': project(run['y_e'][start:start + T], xf), 'q_e': run['q_e'][start:start + T],
            'tb': run['tb'][sel] - start, 'y_b': run['y_b'][sel], 'q_b': run['q_b'][sel]}


def stage_simulate(args, ws):
    if (ws.data / 'sim_identifiability.npz').exists() and not args.overwrite:
        log('simulate: data present')
        return
    rng = np.random.default_rng(args.seed)
    frame, amp = sim.participants(args, rng)
    true, sig_e = sim.true_model(args, frame, amp, rng)
    torch.save(true, ws.data / 'true_model.pt')
    frame.to_csv(ws.data / 'participants.csv', index=False)
    np.savez(ws.data / 'participants.npz', amp=amp, sig_e=sig_e)
    save_set(ws, 'sim_train', *sim.training_runs(true, frame, amp, args, rng))
    save_set(ws, 'sim_validation', *sim.event_set(true, frame, amp, 'validation', args.sim_val_events, 0.0, args, rng))
    save_set(ws, 'sim_test', *sim.event_set(true, frame, amp, 'test', args.sim_test_events, args.sim_test_delta, args, rng))
    parts = [sim.event_set(true, frame, amp, 'test', args.sim_sweep_events, d, args, rng) for d in args.sim_deltas]
    save_set(ws, 'sim_sweep', concat([a for a, _ in parts]), pd.concat([m for _, m in parts], ignore_index=True))
    parts = []
    for snr in args.id_eeg_snr:
        cell = sim.with_eeg_snr(true, sig_e, snr)
        for sd in args.id_latency_sd:
            a, m = sim.event_set(cell, frame, amp, 'test', args.id_draws, 0.0, args, rng, classes=(1, 2), grid=True, latency_sd=sd)
            parts.append((a, m.assign(snr=snr, latency_sd=sd)))
    save_set(ws, 'sim_identifiability', concat([a for a, _ in parts]), pd.concat([m for _, m in parts], ignore_index=True))
    log(f'simulate: {len(frame)} participants, sets written to {ws.data}')


def stage_preprocess(args, ws):
    datasets.preprocess(args, ws)


def units(args, ws):
    if args.experiment == 'sim':
        return [{'name': 'sim', 'seed': args.seed}]
    subs = sorted(datasets.included_runs(ws)['sub'].unique())
    size = len(subs) // args.folds
    groups = [subs[g * size:(g + 1) * size] for g in range(args.folds)]
    return [{'name': f'fold{f}_seed{s}', 'seed': args.seed + s, 'test': groups[f], 'validation': groups[(f + 1) % args.folds],
             'train': [x for g in range(args.folds) if g not in (f, (f + 1) % args.folds) for x in groups[g]]}
            for f in range(args.folds) for s in range(args.seeds)]


def run_list(args, ws, unit, split):
    if args.experiment == 'sim':
        arrays, meta = load_set(ws, 'sim_train')
        return [item(arrays, i) for i in range(len(meta))], list(meta['sub'])
    runs = datasets.included_runs(ws)
    runs = runs[runs['sub'].isin(unit[split])]
    return [datasets.load_run(p) for p in runs['path']], list(runs['sub']), list(runs['run'])


def feature_transform(args, runs):
    if args.experiment == 'sim':
        return None
    y = np.concatenate([r['y_e'] for r in runs])
    mean = y.mean(0)
    return {'mean': mean, 'comps': np.linalg.svd(y - mean, full_matrices=False)[2][:args.eeg_components]}


def build_model(args, runs, subs, xf):
    raw = np.concatenate([r['y_e'] for r in runs])
    C = np.eye(raw.shape[1]) if xf is None else xf['comps']
    masks = sim.eeg_masks() if xf is None else datasets.eeg_masks()
    eeg_blocks = np.stack([C @ np.diag(raw.var(0) * mk) @ C.T for mk in masks])
    yb = np.concatenate([r['y_b'] - r['y_b'].mean(0) for r in runs])
    d = args.sim_latent_dim if args.experiment == 'sim' else args.latent_dim
    return NeuroState(C.shape[0], yb.shape[1], runs[0]['u'].shape[1], runs[0]['q_e'].shape[1], runs[0]['q_b'].shape[1], d, args.regimes,
                      args.lags, sorted(set(subs)), eeg_blocks, yb.var(0)[None], args.anomaly_scale)


def chunks(args, runs, subs, model, xf):
    T = args.chunk_len
    grids, idx = [], []
    for run, sub in zip(runs, subs):
        for start in np.floor(run['tb'][::max(1, int(T / 2 / np.median(np.diff(run['tb']))))]).astype(int):
            if start + T <= len(run['u']):
                grids.append(to_grid(window(run, start, T, xf), T))
                idx.append(model.index([sub])[0])
    keep = [i for i, g in enumerate(grids) if (g['has_b'] == grids[0]['has_b']).all()]
    data = {k: torch.as_tensor(np.stack([grids[i][k] for i in keep]), dtype=torch.float64) for k in ('u', 'y_e', 'q_e', 'y_b', 'q_b', 'frac')}
    data.update(has_e=grids[0]['has_e'], has_b=grids[0]['has_b'], sub=torch.as_tensor(np.array(idx)[keep]))
    return data


def load_model(ws, unit):
    obj = torch.load(ws.models / f'{unit["name"]}.pt', weights_only=False)
    return obj['model'], obj['xf']


def stage_fit(args, ws):
    for unit in units(args, ws):
        path = ws.models / f'{unit["name"]}.pt'
        if path.exists() and not args.overwrite:
            log(f'fit: {unit["name"]} present')
            continue
        set_seed(unit['seed'])
        runs, subs = run_list(args, ws, unit, 'train')[:2]
        xf = feature_transform(args, runs)
        model = build_model(args, runs, subs, xf)
        data = chunks(args, runs, subs, model, xf)
        log(f'fit: {unit["name"]} on {len(data["sub"])} chunks of {args.chunk_len} s from {len(set(subs))} participants')
        model.fit(data, args, log, unit['seed'])
        torch.save({'model': model, 'xf': xf}, path)


def score_items(path, items, fn, desc):
    done = {r['i'] for r in read_jsonl(path)}
    for i, win, info in tqdm(items, desc=desc):
        if i not in done:
            append_jsonl({'i': i, **info, **fn(win, info)}, path)
    return sorted(read_jsonl(path), key=lambda r: r['i'])


def sim_items(arrays, meta):
    return ((i, item(arrays, i), {}) for i in range(len(meta)))


def switch_series(args, model, xf, run):
    T = len(run['u'])
    grid = to_grid(window(run, 0, T, xf), T)
    K = model.A.shape[0]
    with torch.no_grad():
        _, _, sw = gpb1(model.export(), tensors(grid, 0, T, 1), model.plan([-1], torch.zeros(1, T, dtype=torch.long)),
                        *initial(model, 1), torch.full((1, K), 1.0 / K, dtype=torch.float64))
    return sw[0].numpy()


def crossings(args, sw, thr):
    t = np.flatnonzero((sw[1:] >= thr) & (sw[:-1] < thr)) + 2
    return t[(t >= args.history) & (t + args.attribution + args.horizon <= len(sw))]


def detector_threshold(args, series):
    hours = sum(len(s) for s in series) / 3600.0
    grid = np.quantile(np.concatenate(series), np.linspace(0.5, 0.9999, 400))
    rates = np.array([sum(len(crossings(args, s, thr)) for s in series) / hours for thr in grid])
    return float(grid[np.argmin(np.abs(rates - args.detector_rate))])


def proposals(args, ws, unit, split, model, xf, thr):
    runs, subs, names = run_list(args, ws, unit, split)
    i = 0
    for run, sub, name in zip(runs, subs, names):
        for t0 in crossings(args, switch_series(args, model, xf, run), thr):
            yield i, window(run, int(t0) - args.history, args.history + args.attribution + args.horizon, xf), {'sub': sub, 'run': name, 't0': int(t0)}
            i += 1


def stage_calibrate(args, ws):
    eta, rho, nominal = nuisance_set(args)
    modalities = ('bold',) if args.experiment == 'sim' else ('bold', 'eeg')
    for unit in units(args, ws):
        out = ws.models / f'{unit["name"]}_calib.json'
        if out.exists() and not args.overwrite:
            log(f'calibrate: {unit["name"]} present')
            continue
        model, xf = load_model(ws, unit)
        calib = {}
        if args.experiment == 'sim':
            items = sim_items(*load_set(ws, 'sim_validation'))
        else:
            runs = run_list(args, ws, unit, 'validation')[0]
            calib['threshold'] = detector_threshold(args, [switch_series(args, model, xf, r) for r in runs])
            items = proposals(args, ws, unit, 'validation', model, xf, calib['threshold'])
        recs = score_items(ws.scores / f'{unit["name"]}_validation.jsonl', items,
                           lambda win, info: score_event(model, win, args, eta, rho, EVIDENCE, modalities), f'validation {unit["name"]}')
        nominal_scores = {ev: stack(recs, f'S_{ev}')[:, 0, nominal] for ev in EVIDENCE}
        calib.update(mu={ev: float(v.mean()) for ev, v in nominal_scores.items()}, sd={ev: float(v.std()) for ev, v in nominal_scores.items()},
                     stack={mod: stacking(stack(recs, f'F_{mod}'), rho) for mod in modalities}, n_events=len(recs))
        save_json(calib, out)
        log(f'calibrate: {unit["name"]} from {len(recs)} validation events')


def mixture_quantile(w, mu, sd, q):
    lo, hi = (mu - 8.0 * sd).min(0), (mu + 8.0 * sd).max(0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = (w[:, None] * norm.cdf((mid - mu) / sd)).sum(0) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def predictive_summary(rec, marg, win, calib, args, eta, rho, nominal):
    scores = {ev: np.asarray(rec[f'S_{ev}'])[None] for ev in EVIDENCE}
    W, rule = forecasters(scores, calib, args, np.asarray(args.prior), eta, rho, nominal, calib['stack']['bold'])
    parcel = int(np.argmax(win['y_b'].var(0)))
    out = {'parcel': parcel, 'trace_t': win['tb'], 'trace_y': win['y_b'][:, parcel], 'plaus': rule['plaus'][0], 'w_rule': rule['w'][0]}
    for name in ('C1n', 'C1', 'C2', 'C3'):
        reject = name == 'C3' and bool(rule['rejected'][0])
        wc = (rho[marg['eta']] * (marg['h'] == 0) if reject else W[name][0, marg['h'], marg['eta']]) * np.exp(marg['logw'])
        wc = wc / wc.sum()
        sd = np.sqrt(marg['var'] * (args.kappa if reject else 1.0))
        out[f'pit_{name}'] = (wc[:, None, None] * norm.cdf((marg['y'] - marg['mean']) / sd)).sum(0)
        if name in ('C2', 'C3'):
            mu, s = marg['mean'][:, :, parcel], sd[:, :, parcel]
            out[f'band_{name}'] = np.stack([(wc[:, None] * mu).sum(0), mixture_quantile(wc, mu, s, 0.05), mixture_quantile(wc, mu, s, 0.95)])
    return out


def stage_score(args, ws):
    eta, rho, nominal = nuisance_set(args)
    for unit in units(args, ws):
        model, xf = load_model(ws, unit)
        name = unit['name']
        if args.experiment == 'sim':
            true = torch.load(ws.data / 'true_model.pt', weights_only=False)
            arrays, meta = load_set(ws, 'sim_test')

            def test_fn(win, info):
                row = meta.iloc[info['i']]
                rec = score_event(model, win, args, eta, rho, EVIDENCE)
                growth = np.sqrt(1.0 + sim.NOISE_GROWTH * row['delta'])
                g = torch.Generator().manual_seed(args.seed * 100003 + int(info['i']))
                e, rival = near_equivalence(true, win, args, true.index([row['sub']])[0], [[0.0, row['noise_e'] * growth, row['noise_b'] * growth]],
                                            int(arrays['regime'][info['i'], args.history - 1]), int(row['cls']), args.estar_draws, g)
                return {**rec, 'estar': e, 'rival': rival}

            score_items(ws.scores / f'{name}_test.jsonl', ((i, item(arrays, i), {'i': i}) for i in range(len(meta))), test_fn, 'test')
            arrays, meta = load_set(ws, 'sim_sweep')
            score_items(ws.scores / f'{name}_sweep.jsonl', sim_items(arrays, meta),
                        lambda win, info: score_event(model, win, args, eta, rho, ('full',), ('bold',)), 'sweep')
            continue
        calib = load_json(ws.models / f'{name}_calib.json')
        calib['stack'] = {k: np.asarray(v) for k, v in calib['stack'].items()}

        def test_fn(win, info):
            rec = score_event(model, win, args, eta, rho, EVIDENCE, ('bold', 'eeg'), marginals=True)
            marg = rec.pop('marg')
            return {**rec, **predictive_summary(rec, marg, win, calib, args, eta, rho, nominal)}

        score_items(ws.scores / f'{name}_test.jsonl', proposals(args, ws, unit, 'test', model, xf, calib['threshold']), test_fn, f'test {name}')
        runs, subs, names = run_list(args, ws, unit, 'test')
        rng = np.random.default_rng(unit['seed'])
        T = args.history + args.attribution + args.horizon

        def injection_items():
            i = 0
            for run, sub, rname in zip(runs, subs, names):
                starts = rng.choice(np.arange(0, len(run['u']) - T, T), min(args.injections_per_run, (len(run['u']) - T) // T), replace=False)
                for start in starts:
                    t0 = int(start) + args.history
                    for kind in ('none',) + INJECTIONS:
                        modified = run if kind == 'none' else inject(run, kind, t0, model, xf, args, rng)
                        yield i, window(modified, int(start), T, xf), {'sub': sub, 'run': rname, 't0': t0, 'kind': kind}
                        i += 1

        score_items(ws.scores / f'{name}_injection.jsonl', injection_items(),
                    lambda win, info: score_event(model, win, args, eta, rho, ('full',)), f'injection {name}')


def stage_identifiability(args, ws):
    eta, rho, _ = nuisance_set(args)
    model, _ = load_model(ws, units(args, ws)[0])
    true = torch.load(ws.data / 'true_model.pt', weights_only=False)
    sig_e = np.load(ws.data / 'participants.npz')['sig_e']
    arrays, meta = load_set(ws, 'sim_identifiability')
    nodes, weights = hermegauss(args.gh_nodes)
    cells = {}

    def fn(win, info):
        row = meta.iloc[info['i']]
        cell = cells.setdefault(row['snr'], sim.with_eeg_snr(true, sig_e, row['snr']))
        gh = np.stack([row['latency_sd'] * nodes, np.ones_like(nodes), np.ones_like(nodes)], 1)
        return {'S_true': score_event(cell, win, args, gh, weights / weights.sum())['S_full'],
                'S_full': score_event(model, win, args, eta, rho)['S_full']}

    score_items(ws.scores / 'sim_identifiability.jsonl', ((i, item(arrays, i), {'i': i}) for i in range(len(meta))), fn, 'identifiability')
