import itertools

import numpy as np
import torch
from scipy.special import logsumexp

from models import kalman, gpb1, loglik, sample_window


HYPS = ('H0', 'HN', 'HD', 'HA', 'HM')
MODES = {'full': (True, True), 'eeg': (True, False), 'bold': (False, True)}
DEDUP = {'full': ('regime', 'lat', 'disp', 'anom_e', 'anom_b', 'se', 'sb'), 'eeg': ('regime', 'anom_e', 'se'),
         'bold': ('regime', 'lat', 'disp', 'anom_b', 'sb')}
TIMED = ('regime', 'lat', 'disp', 'anom_e', 'anom_b')


def nuisance_set(args):
    eta = np.array(list(itertools.product(args.nuisance_latency, args.nuisance_eeg_scale, args.nuisance_bold_scale)), dtype=float)
    nominal = int(np.flatnonzero((eta == [0.0, 1.0, 1.0]).all(1))[0])
    return eta, np.full(len(eta), 1.0 / len(eta)), nominal


def local_configs(args, K, c_star, n_eb, n_bb):
    mid = lambda grid: grid[len(grid) // 2]
    sw = [('sw', o, k) for o in args.switch_offsets for k in range(K) if k != c_star]
    hd = [('hd', a, b) for a in args.hrf_latency_dev for b in args.hrf_dispersion_dev if (a, b) != (0.0, 1.0)]
    an = ([('ae', o, b) for o in args.eeg_anomaly_onsets for b in range(n_eb)]
          + [('ab', o, b) for o in args.bold_anomaly_onsets for b in range(n_bb)])
    sw_c = [c for c in sw if c[1] == mid(args.switch_offsets)]
    hd_c = [c for c in hd if c[2] == 1.0 and abs(c[1]) == max(abs(v) for v in args.hrf_latency_dev)]
    an_c = [c for c in an if c[1] == mid(args.eeg_anomaly_onsets if c[0] == 'ae' else args.bold_anomaly_onsets)]
    mixed = [pair for x, y in ((sw_c, hd_c), (sw_c, an_c), (hd_c, an_c)) for pair in itertools.product(x, y)]
    return [(0, ())] + [(1, (c,)) for c in sw] + [(2, (c,)) for c in hd] + [(3, (c,)) for c in an] + [(4, pair) for pair in mixed]


def change_plan(model, configs, eta, args, c_star, T, vol_steps, idx=-1):
    n = len(configs)
    regime = np.full((n, T), c_star)
    dlat, dlog = np.zeros((n, T)), np.zeros((n, T))
    anom_e, anom_b = np.full((n, T), -1), np.full((n, T), -1)
    ramp = np.clip(np.arange(T) / args.hrf_ramp, 0.0, 1.0)
    for i, (_, changes) in enumerate(configs):
        for kind, a, b in changes:
            if kind == 'sw':
                regime[i, a:] = b
            elif kind == 'hd':
                dlat[i] += a * ramp
                dlog[i] += np.log(b) * ramp
            elif kind == 'ae':
                anom_e[i, a:a + args.eeg_anomaly_len] = b
            else:
                anom_b[i, vol_steps[a:a + args.bold_anomaly_vols]] = b
    m = len(eta)
    rep = lambda x: torch.as_tensor(np.repeat(x, m, 0))
    plan = model.plan(np.full(n * m, idx), rep(regime), np.tile(eta, (n, 1)))
    plan.update(lat=plan['lat'] + rep(dlat), disp=plan['disp'] * torch.exp(rep(dlog)), anom_e=rep(anom_e).long(), anom_b=rep(anom_b).long())
    return plan


def to_grid(win, T):
    tb = np.asarray(win['tb'], dtype=float)
    ok = np.isfinite(tb) & (tb >= 0) & (tb < T)
    k = np.floor(tb[ok]).astype(int)
    grid = {'u': win['u'][:T], 'y_e': win['y_e'][:T], 'q_e': win['q_e'][:T], 'has_e': np.ones(T, bool), 'has_b': np.zeros(T, bool)}
    grid['y_b'], grid['q_b'], grid['frac'] = np.zeros((T, win['y_b'].shape[1])), np.zeros((T, win['q_b'].shape[1])), np.zeros(T)
    grid['y_b'][k], grid['q_b'][k], grid['frac'][k], grid['has_b'][k] = win['y_b'][ok], win['q_b'][ok], tb[ok] - k, True
    return grid


def tensors(grid, a, b, B, dtype=torch.float64, **override):
    seg = {}
    for key in ('u', 'y_e', 'q_e', 'y_b', 'q_b', 'frac'):
        x = override.get(key, torch.as_tensor(grid[key][a:b], dtype=dtype))
        seg[key] = x.to(dtype) if x.dim() == grid[key][a:b].ndim + 1 else x.to(dtype).expand(B, *x.shape)
    seg['has_e'], seg['has_b'] = grid['has_e'][a:b], grid['has_b'][a:b]
    return seg


def take(plan, rows, a=None, b=None, dtype=torch.float64):
    rows = torch.as_tensor(rows)
    out = {k: (v[rows, a:b] if k in TIMED else v[rows]) for k, v in plan.items()}
    return {k: v.to(dtype) if v.is_floating_point() else v for k, v in out.items()}


def initial(model, B, dtype=torch.float64):
    D = model.state_dim
    return torch.zeros(B, D, dtype=dtype), torch.eye(D, dtype=dtype).repeat(B, 1, 1)


def filtered(p, seg, plan, m, P, mode, batch, keep_state=True, start=0, src=None):
    n, dtype = plan['regime'].shape[0], p.A.dtype
    src = torch.arange(n) if src is None else torch.as_tensor(src)
    keys = np.concatenate([src.numpy()[:, None]] + [plan[k].reshape(n, -1).numpy() for k in DEDUP[mode]], 1)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    mf = torch.empty(len(first), m.shape[1], dtype=dtype) if keep_state else None
    Pf = torch.empty(len(first), *P.shape[1:], dtype=dtype) if keep_state else None
    out = []
    for i in range(0, len(first), batch):
        rows = first[i:i + batch]
        sub = {k: (v[rows] if torch.is_tensor(v) else v) for k, v in seg.items()}
        stats, mb, Pb, _ = kalman(p, sub, take(plan, rows, dtype=dtype), m[src[rows]].to(dtype), P[src[rows]].to(dtype), *MODES[mode], start=start)
        out.append(stats)
        if keep_state:
            mf[i:i + len(rows)], Pf[i:i + len(rows)] = mb, Pb
    inv = torch.as_tensor(inv.reshape(-1))
    return torch.cat(out)[inv], mf, Pf, inv


def per_hypothesis(logp, hyp):
    return np.stack([logsumexp(logp[hyp == h], 0) for h in range(len(HYPS))])


def score_event(model, win, args, eta, rho, evidence=('full',), forecast=(), marginals=False, idx=-1, dtype=torch.float32):
    T0, TA, TV = args.history, args.attribution, args.horizon
    T = T0 + TA + TV
    grid = to_grid(win, T)
    p64, plow = model.export(torch.float64), model.export(dtype)
    K, m = model.A.shape[0], len(eta)
    with torch.no_grad():
        hp = model.plan([idx], torch.zeros(1, T0 + TA, dtype=torch.long))
        probs, _, _ = gpb1(p64, tensors(grid, 0, T0 + TA, 1), hp, *initial(model, 1), torch.full((1, K), 1.0 / K, dtype=torch.float64))
        c_hat = probs[0, :T0].argmax(1)
        c_star = int(c_hat[-1])
        out = {'c_star': c_star, 'slds': float(1.0 - probs[0, T0 + TA - 1, c_star])}
        configs = local_configs(args, K, c_star, len(model.eeg_blocks), len(model.bold_blocks))
        hyp = np.array([c[0] for c in configs])
        log_prior = -np.log(np.bincount(hyp, minlength=len(HYPS)))[hyp][:, None]
        plan = change_plan(model, configs, eta, args, c_star, TA + TV, np.flatnonzero(grid['has_b'][T0:T0 + TA]), idx)
        hist = model.plan(np.full(m, idx), c_hat[None].repeat(m, 1), eta)
        rows = np.tile(np.arange(m), len(configs))
        for mode in evidence:
            _, mH, PH, iH = filtered(p64, tensors(grid, 0, T0, m), hist, *initial(model, m), mode, args.batch)
            keep = mode == 'full' and bool(forecast or marginals)
            stats, mA, PA, iA = filtered(plow, tensors(grid, T0, T0 + TA, len(rows), dtype), take(plan, np.arange(len(rows)), 0, TA),
                                         mH, PH, mode, args.batch, keep, T0, iH[rows])
            logp = loglik(stats).double().numpy().reshape(len(configs), m) + log_prior
            out[f'S_{mode}'] = per_hypothesis(logp, hyp)
            if keep:
                post, final = logp - out['S_full'][hyp], (mA, PA, iA)
        if forecast or marginals:
            sel = np.flatnonzero((post > np.log(args.prune)).reshape(-1))
            ci, ei = sel // m, sel % m
            w = post.reshape(-1)[sel]
            w = w - np.array([logsumexp(w[(hyp[ci] == hyp[c]) & (ei == e)]) for c, e in zip(ci, ei)])
            vplan = take(plan, torch.as_tensor(sel), TA, TA + TV, dtype)
            vseg = tensors(grid, T0 + TA, T, len(sel), dtype)
            state = final[2][sel]
            for mode in forecast:
                stats = kalman(plow, vseg, vplan, final[0][state], final[1][state], *MODES[mode], start=T0 + TA)[0].double()
                for key, kap in (('F', 1.0), ('Fk', args.kappa)):
                    lp = w + loglik(stats, kap).numpy()
                    out[f'{key}_{mode}'] = np.array([[logsumexp(lp[(hyp[ci] == h) & (ei == e)]) for e in range(m)] for h in range(len(HYPS))])
                out[f'n_{mode}'] = float(stats[0, 0])
            if marginals:
                marg = kalman(plow, vseg, vplan, final[0][state], final[1][state], closed=False, start=T0 + TA)[3]
                vol = np.flatnonzero(grid['has_b'][T0 + TA:T])
                out['marg'] = {'h': hyp[ci], 'eta': ei, 'logw': w, 'mean': torch.stack([a for a, _ in marg], 1).double().numpy(),
                               'var': torch.stack([b for _, b in marg], 1).double().numpy(), 'y': grid['y_b'][T0 + TA:T][vol]}
    return out


def near_equivalence(true, win, args, idx, eta, c_star, cls, draws, generator):
    T0, TA = args.history, args.attribution
    grid = to_grid(win, T0 + TA)
    p = true.export(torch.float64)
    K = true.A.shape[0]
    with torch.no_grad():
        hist = true.plan([idx], torch.full((1, T0), c_star), eta)
        _, mH, PH, _ = kalman(p, tensors(grid, 0, T0, 1), hist, *initial(true, 1))
        configs = local_configs(args, K, c_star, len(true.eeg_blocks), len(true.bold_blocks))
        hyp = np.array([c[0] for c in configs])
        plan = change_plan(true, configs, eta, args, c_star, TA, np.flatnonzero(grid['has_b'][T0:]), idx)
        pick = torch.as_tensor(np.flatnonzero(hyp == cls)[torch.randint(int((hyp == cls).sum()), (draws,), generator=generator).numpy()])
        seg = tensors(grid, T0, T0 + TA, draws)
        y_e, y_b = sample_window(p, seg, take(plan, pick), mH.expand(draws, -1), PH.expand(draws, -1, -1), generator, T0)
        n = len(configs)
        allseg = tensors(grid, T0, T0 + TA, draws * n, torch.float32, y_e=y_e.repeat_interleave(n, 0), y_b=y_b.repeat_interleave(n, 0))
        rows = torch.as_tensor(np.tile(np.arange(n), draws))
        stats = kalman(true.export(torch.float32), allseg, take(plan, rows, dtype=torch.float32), mH.float().repeat(draws * n, 1),
                       PH.float().repeat(draws * n, 1, 1), start=T0)[0]
        logp = loglik(stats).double().numpy().reshape(draws, n) - np.log(np.bincount(hyp, minlength=len(HYPS)))[hyp]
    s = np.stack([logsumexp(logp[:, hyp == h], 1) for h in range(len(HYPS))], 1)
    e = 0.5 * np.minimum(1.0, np.exp(s - s[:, [cls]])).mean(0)
    e[cls] = -np.inf
    return float(e.max()), int(e.argmax())
