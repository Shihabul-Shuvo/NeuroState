import copy
import json
import math

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve_discrete_lyapunov

from models import NeuroState, hrf


GROUPS, BANDS, EEG_BLOCKS = 6, 4, 3
BURN = 40
MEAN_SHIFTS = (0.0, 0.6, 1.2)
STAY = 0.995
TASK_DRIVE = 1.0
SWITCH_RANGE = 6
HRF_DEV = (0.75, 2.0)
DISP_DEV = 0.25
EEG_ARTIFACT = (2, 5)
BOLD_ARTIFACT_VOLS = (1, 3)
ARTIFACT_AMP = (1.5, 4.0)
CLOCK_OFFSET = 1.0
NOISE_GROWTH = 0.6
BACKGROUND_RATE = (1.0 / 60.0, 0.5 / 60.0)
BALLOON = dict(kappa=0.65, gamma=0.41, tau=0.98, alpha=0.32, rho=0.34, v0=0.02)
BALLOON_INPUT = 0.3
BALLOON_DT = 0.1


def eeg_masks():
    masks = np.zeros((EEG_BLOCKS, GROUPS * BANDS))
    per = GROUPS * BANDS // EEG_BLOCKS
    for b in range(EEG_BLOCKS):
        masks[b, b * per:(b + 1) * per] = 1.0
    return masks


def participants(args, rng):
    n = 3 * args.sim_participants_per_split
    frame = pd.DataFrame({
        'sub': [f'sim-{i:03d}' for i in range(n)],
        'split': np.repeat(['train', 'validation', 'test'], args.sim_participants_per_split),
        'lat': rng.normal(0.0, args.sim_latency_sd, n), 'logdisp': rng.normal(0.0, 0.1, n),
        'noise_e': np.exp(rng.normal(0.0, 0.1, n)), 'noise_b': np.exp(rng.normal(0.0, 0.1, n)),
    })
    return frame, rng.normal(0.0, 0.1, (n, args.sim_parcels))


def stationary(A, Q):
    return np.mean([solve_discrete_lyapunov(A[k], np.diag(Q[k])) for k in range(len(A))], 0)


def true_model(args, frame, amp, rng):
    d, K, n_e, n_b = args.sim_latent_dim, args.regimes, GROUPS * BANDS, args.sim_parcels
    A = np.stack([0.8 * np.eye(d) + 0.15 * np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(K)])
    Q = np.full((K, d), 0.1)
    sigma = stationary(A, Q)
    B = np.zeros((K, d, 2))
    for k in range(K):
        v = rng.normal(size=d)
        B[k, :, 0] = (np.eye(d) - A[k]) @ (MEAN_SHIFTS[k] * math.sqrt(np.trace(sigma) / d) * v / np.linalg.norm(v))
        B[k, :, 1] = 0.05 * rng.normal(size=d)
    W_e, W_b = rng.normal(size=(n_e, d)) / math.sqrt(d), rng.normal(size=(n_b, d)) / math.sqrt(d)
    sig_e = np.diag(W_e @ sigma @ W_e.T)
    z = np.zeros((4000, d))
    for t in range(1, len(z)):
        z[t] = A[0] @ z[t - 1] + math.sqrt(0.1) * rng.normal(size=d)
    h = hrf(torch.arange(args.lags + 1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)).numpy()
    x = z @ W_b.T
    sig_b = np.stack([np.convolve(x[:, p], h)[args.lags:len(z)] for p in range(n_b)], 1).var(0)
    var_e, var_b = sig_e * 10 ** (-args.sim_eeg_snr / 10.0), sig_b * 10 ** (-args.sim_bold_snr / 10.0)
    trans = np.log(np.full((K, K), (1.0 - STAY) / (K - 1)) + np.eye(K) * (STAY - (1.0 - STAY) / (K - 1)))
    masks = eeg_masks()
    model = NeuroState(n_e, n_b, 2, 1, 1, d, K, args.lags, frame['sub'], np.stack([np.diag((sig_e + var_e) * mk) for mk in masks]),
                       (sig_b + var_b)[None], args.anomaly_scale)
    G_e = np.zeros((n_e, 1))
    G_e[rng.choice(n_e, 3, replace=False), 0] = 0.5 * np.sqrt(var_e[:3])
    values = {'A': A, 'B': B, 'log_q': np.log(Q), 'trans': trans, 'W_e': W_e, 'log_se': 0.5 * np.log(var_e),
              'alpha_e': [math.log(math.e - 1.0)], 'G_e': G_e, 'W_b': W_b, 'log_sb': 0.5 * np.log(var_b),
              'alpha_b': [math.log(math.e - 1.0)], 'D_b': 0.3 * np.sqrt(var_b)[:, None] * rng.normal(size=(n_b, 1)),
              'hrf_sub': frame[['lat', 'logdisp']].to_numpy(), 'log_amp': amp}
    with torch.no_grad():
        model.trans_u[K - 1, 1] = TASK_DRIVE
        for key, value in values.items():
            getattr(model, key).copy_(torch.tensor(np.array(value), dtype=torch.float64))
    model.requires_grad_(False)
    return model, sig_e


def with_eeg_snr(true, sig_e, snr):
    cell = copy.deepcopy(true)
    cell.log_se.copy_(torch.as_tensor(0.5 * np.log(sig_e * 10 ** (-snr / 10.0))))
    return cell


def balloon_gain():
    s, f, v, q = 0.0, 1.0, 1.0, 1.0
    for _ in range(int(200 / BALLOON_DT)):
        s, f, v, q = balloon_step(s, f, v, q, 0.01, 1.0)
    return balloon_signal(v, q) / 0.01


def balloon_step(s, f, v, q, inp, scale):
    c = BALLOON
    vf = v ** (1.0 / c['alpha'])
    ds = inp - c['kappa'] * s - c['gamma'] * (f - 1.0)
    dv = (f - vf) / c['tau']
    dq = (f * (1.0 - (1.0 - c['rho']) ** (1.0 / f)) / c['rho'] - vf * q / v) / c['tau']
    h = BALLOON_DT * scale
    return s + h * ds, np.maximum(f + h * s, 0.1), np.maximum(v + h * dv, 0.1), np.maximum(q + h * dq, 0.1)


def balloon_signal(v, q):
    c = BALLOON
    return c['v0'] * (7.0 * c['rho'] * (1.0 - q) + 2.0 * (1.0 - q / v) + (2.0 * c['rho'] - 0.2) * (1.0 - v))


def balloon(x, times, lat_fn, disp_fn, gain):
    grid = np.arange(-BURN, times.max() + BALLOON_DT, BALLOON_DT)
    s, f, v, q = (np.zeros(x.shape[1]), np.ones(x.shape[1]), np.ones(x.shape[1]), np.ones(x.shape[1]))
    out = np.empty((len(grid), x.shape[1]))
    for i, t in enumerate(grid):
        j = int(np.clip(np.floor(t - lat_fn(t)) + BURN, 0, len(x) - 1))
        s, f, v, q = balloon_step(s, f, v, q, BALLOON_INPUT * x[j], 1.0 / disp_fn(t))
        out[i] = balloon_signal(v, q)
    return np.stack([np.interp(times, grid, out[:, p]) for p in range(x.shape[1])], 1) / (gain * BALLOON_INPUT)


def draw_event(cls, K, regime0, rng, args, grid=False):
    kinds = [[], ['N'], ['D'], ['A'], list(rng.choice(['N', 'D', 'A'], 2, replace=False))][cls]
    spec = {'cls': int(cls)}
    if 'N' in kinds:
        offset = rng.choice(args.switch_offsets) if grid else rng.integers(0, SWITCH_RANGE)
        spec['switch'] = [int(offset), int(rng.choice([k for k in range(K) if k != regime0]))]
    if 'D' in kinds:
        pairs = [(a, b) for a in args.hrf_latency_dev for b in args.hrf_dispersion_dev if (a, b) != (0.0, 1.0)]
        spec['hrf'] = list(pairs[rng.integers(len(pairs))]) if grid else [float(rng.choice([-1, 1]) * rng.uniform(*HRF_DEV)),
                                                                        float(np.exp(rng.uniform(-DISP_DEV, DISP_DEV)))]
    if 'A' in kinds:
        spec['artifact'] = artifact(rng, args.attribution)
    return spec


def artifact(rng, window, onset=0.0):
    if rng.random() < 0.5:
        return {'kind': 'eeg', 'onset': float(onset + rng.integers(0, window - EEG_ARTIFACT[1] + 1)), 'dur': int(rng.integers(*EEG_ARTIFACT)),
                'block': int(rng.integers(EEG_BLOCKS)), 'amp': float(rng.uniform(*ARTIFACT_AMP)), 'band': int(rng.integers(BANDS)),
                'flag': bool(rng.random() < 0.5)}
    return {'kind': 'bold', 'onset': float(onset + rng.integers(0, window - 4)), 'vols': int(rng.integers(*BOLD_ARTIFACT_VOLS)),
            'amp': float(rng.uniform(*ARTIFACT_AMP)), 'flag': bool(rng.random() < 0.5)}


def simulate(true, part, T, rng, args, delta=0.0, regime0=None, spec=None, t0=0, clock=0.0, background=False, gain=None):
    p = true.export()
    A, Bm, Q = p.A.numpy(), p.B.numpy(), p.Q.numpy()
    K, d = A.shape[0], A.shape[1]
    n_e, n_b = p.W_e.shape[0], p.W_b.shape[0]
    spec = spec or {}
    Tt = T + BURN + 2
    u = np.ones((Tt, 2))
    u[:, 1] = (np.floor((np.arange(Tt) + rng.integers(0, 120)) / 60.0) % 2 == 1)
    if regime0 is None:
        c = [int(rng.integers(K))]
        for t in range(1, Tt):
            logits = p.trans.numpy()[c[-1]] + p.trans_u.numpy() @ u[t]
            prob = np.exp(logits - logits.max())
            c.append(int(rng.choice(K, p=prob / prob.sum())))
        regime = np.array(c)
    else:
        regime = np.full(Tt, regime0)
        if 'switch' in spec:
            regime[BURN + t0 + spec['switch'][0]:] = spec['switch'][1]
    z = np.zeros((Tt, d))
    z[0] = np.linalg.solve(np.eye(d) - A[regime[0]], Bm[regime[0]] @ u[0])
    for t in range(1, Tt):
        k = regime[t - 1]
        z[t] = A[k] @ z[t - 1] + Bm[k] @ u[t] + np.sqrt(Q[k]) * rng.normal(size=d)
    growth = 1.0 + NOISE_GROWTH * delta
    artifacts = [spec['artifact']] if 'artifact' in spec else []
    if background:
        artifacts += [artifact(rng, T - 20, 0.0) for _ in range(rng.poisson(sum(BACKGROUND_RATE) * T))]
    q_e = np.abs(rng.normal(0.0, 0.3, (T, 1)))
    signal_e = z[BURN:BURN + T] @ p.W_e.numpy().T
    burst = np.zeros((T, n_e))
    width = 4.0 / (1.0 + 3.0 * delta)
    for a in [a for a in artifacts if a['kind'] == 'eeg']:
        on = int(t0 + a['onset'])
        shape = np.exp(-0.5 * ((np.arange(BANDS) - a['band']) / width) ** 2)
        burst[on:on + a['dur']] += a['amp'] * eeg_masks()[a['block']] * np.tile(shape, GROUPS) * np.sqrt(np.diag(true.eeg_blocks[a['block']].numpy()))
        if a['flag']:
            q_e[on:on + a['dur']] += rng.uniform(0.5, 1.5)
    var_e = p.var_e.numpy() * (1.0 + q_e @ p.alpha_e.numpy())[:, None] * part['noise_e'] ** 2 * growth
    y_e = signal_e + q_e @ p.G_e.numpy().T + np.sqrt(var_e) * rng.normal(size=(T, n_e)) + burst
    tb = rng.uniform(0.0, 1.0) + 2.0 * np.arange(int(np.ceil(T / 2.0)))
    tb = tb[tb < T]
    ta = tb + clock * (tb >= t0)
    ramp = lambda t: np.clip((t - t0) / args.hrf_ramp, 0.0, 1.0)
    dlat, ddisp = spec.get('hrf', [0.0, 1.0])
    lat_fn = lambda t: part['lat'] + dlat * ramp(t)
    disp_fn = lambda t: np.exp(part['logdisp'] + np.log(ddisp) * ramp(t))
    x = (z @ p.W_b.numpy().T) * np.exp(part['amp'])
    k = np.floor(ta).astype(int)
    ell = np.arange(args.lags + 1)
    h = hrf(torch.as_tensor(ell[None] + (ta - k)[:, None] - lat_fn(ta)[:, None]), torch.as_tensor(disp_fn(ta)[:, None])).numpy()
    mu = np.einsum('nl,nlp->np', h, x[(k + BURN)[:, None] - ell[None]])
    if delta > 0:
        mu = mu + delta * (balloon(x, ta, lat_fn, disp_fn, gain) - mu)
    q_b = 0.1 + np.abs(rng.normal(0.0, 0.05, (len(tb), 1)))
    spike = np.zeros((len(tb), n_b))
    for a in [a for a in artifacts if a['kind'] == 'bold']:
        first = int(np.searchsorted(tb, t0 + a['onset']))
        loading = 0.5 + 0.5 * np.abs(rng.normal(size=n_b))
        spike[first:first + a['vols']] += a['amp'] * np.sqrt(true.bold_blocks[0].numpy()) * loading
        if a['flag']:
            q_b[first:first + a['vols']] += rng.uniform(0.3, 1.0)
    var_b = p.var_b.numpy() * (1.0 + q_b @ p.alpha_b.numpy())[:, None] * part['noise_b'] ** 2 * growth
    y_b = mu + q_b @ p.D_b.numpy().T + np.sqrt(var_b) * rng.normal(size=mu.shape) + spike
    return {'u': u[BURN:BURN + T], 'y_e': y_e, 'q_e': q_e, 'tb': tb, 'y_b': y_b, 'q_b': q_b, 'regime': regime[BURN:BURN + T]}


def participant(frame, amp, i):
    row = frame.iloc[i]
    return {'sub': row['sub'], 'lat': row['lat'], 'logdisp': row['logdisp'], 'noise_e': row['noise_e'], 'noise_b': row['noise_b'], 'amp': amp[i]}


def stack_segments(segs):
    nv = max(len(s['tb']) for s in segs)
    out = {}
    for key in ('u', 'y_e', 'q_e', 'regime'):
        out[key] = np.stack([s[key] for s in segs])
    for key in ('tb', 'y_b', 'q_b'):
        arr = np.full((len(segs), nv) + segs[0][key].shape[1:], np.nan)
        for i, s in enumerate(segs):
            arr[i, :len(s[key])] = s[key]
        out[key] = arr
    return out


def training_runs(true, frame, amp, args, rng):
    segs, subs = [], []
    for i in np.flatnonzero(frame['split'] == 'train'):
        for _ in range(args.sim_runs):
            segs.append(simulate(true, participant(frame, amp, i), args.sim_run_len, rng, args, background=True))
            subs.append(frame['sub'].iloc[i])
    return stack_segments(segs), pd.DataFrame({'sub': subs})


def event_set(true, frame, amp, split, n, delta, args, rng, classes=None, grid=False, latency_sd=None):
    K = true.A.shape[0]
    T = args.history + args.attribution + args.horizon
    gain = balloon_gain()
    pool = np.flatnonzero(frame['split'] == split)
    segs, rows = [], []
    for e in range(n):
        i = int(rng.choice(pool))
        part = participant(frame, amp, i)
        if latency_sd is not None:
            part.update(lat=float(rng.normal(0.0, latency_sd)), logdisp=0.0, noise_e=1.0, noise_b=1.0, amp=np.zeros_like(amp[i]))
        cls = int(classes[e % len(classes)] if classes is not None else rng.integers(5))
        regime0 = int(rng.integers(K))
        spec = draw_event(cls, K, regime0, rng, args, grid)
        clock = float(rng.choice([-1.0, 1.0]) * CLOCK_OFFSET) if rng.random() < args.sim_clock_rate else 0.0
        segs.append(simulate(true, part, T, rng, args, delta, regime0, spec, args.history, clock, gain=gain))
        rows.append({'sub': part['sub'], 'cls': cls, 'regime0': regime0, 'delta': delta, 'clock': clock, 'lat': part['lat'],
                     'noise_e': part['noise_e'], 'noise_b': part['noise_b'], 'spec': json.dumps(spec)})
    return stack_segments(segs), pd.DataFrame(rows)
