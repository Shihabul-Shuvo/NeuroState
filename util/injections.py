import numpy as np
import torch

from models import hrf, gpb1
from .hypotheses import to_grid, tensors, initial
from .datasets import eeg_masks


INJECTIONS = ('eeg_burst', 'bold_spike', 'hrf_shift', 'clock_offset', 'latent_switch')
TARGET = {'eeg_burst': 3, 'bold_spike': 3, 'hrf_shift': 2, 'clock_offset': 2}
BURST_LEN = 3
BURST_AMP = (2.0, 4.0)
SPIKE_VOLS = 2
SPIKE_AMP = (2.0, 4.0)
SPIKE_FD = 0.5
HRF_SHIFT = (1.0, 2.0)
CLOCK_OFFSET = 1.0
MAX_ONSET = 4


def current_regime(run, t0, model, xf, args):
    from .engine import window
    start = t0 - args.history
    grid = to_grid(window(run, start, args.history, xf), args.history)
    K = model.A.shape[0]
    with torch.no_grad():
        probs = gpb1(model.export(), tensors(grid, 0, args.history, 1), model.plan([-1], torch.zeros(1, args.history, dtype=torch.long)),
                     *initial(model, 1), torch.full((1, K), 1.0 / K, dtype=torch.float64))[0]
    return int(probs[0, -1].argmax())


def latent_effect(run, onset, end, c, k, model):
    A, B = model.A.numpy(), model.B.numpy()
    d = A.shape[-1]
    u = run['u']
    old = np.linalg.solve(np.eye(d) - A[c], B[c] @ u[onset])
    new = old.copy()
    dz = np.zeros((end, d))
    for t in range(onset, end):
        old, new = A[c] @ old + B[c] @ u[t], A[k] @ new + B[k] @ u[t]
        dz[t] = new - old
    return dz


def bold_effect(run, dz, model, lags):
    lat, disp, amp, _ = (x.detach() for x in model.phi([-1]))
    tb = run['tb']
    k = np.floor(tb).astype(int)
    ok = k < len(dz)
    ell = np.arange(lags + 1)
    h = hrf(torch.as_tensor(ell[None] + (tb[ok] - k[ok])[:, None]) - lat, disp).numpy()
    idx = k[ok][:, None] - ell[None]
    pad = np.where((idx >= 0)[..., None], dz[np.clip(idx, 0, None)], 0.0)
    out = np.zeros((len(tb), model.W_b.shape[0]))
    out[ok] = np.einsum('nl,nld->nd', h, pad) @ (amp[0].numpy()[:, None] * model.W_b.numpy()).T
    return out


def inject(run, kind, t0, model, xf, args, rng):
    run = {key: value.copy() for key, value in run.items()}
    onset = t0 + int(rng.integers(0, MAX_ONSET + 1))
    if kind == 'eeg_burst':
        on = t0 + int(rng.integers(0, args.attribution - BURST_LEN + 1))
        masks = eeg_masks()
        mask = masks[rng.integers(len(masks))]
        run['y_e'][on:on + BURST_LEN] += rng.uniform(*BURST_AMP) * mask * run['y_e'][:args.history].std(0)
    elif kind == 'bold_spike':
        first = int(np.searchsorted(run['tb'], t0 + rng.integers(0, args.attribution - 2 * SPIKE_VOLS)))
        loading = 0.5 + 0.5 * np.abs(rng.normal(size=run['y_b'].shape[1]))
        run['y_b'][first:first + SPIKE_VOLS] += rng.uniform(*SPIKE_AMP) * run['y_b'][:first].std(0) * loading
        run['q_b'][first:first + SPIKE_VOLS] += SPIKE_FD
    elif kind == 'hrf_shift':
        shift = rng.uniform(*HRF_SHIFT) * np.clip((run['tb'] - onset) / args.hrf_ramp, 0.0, 1.0)
        run['y_b'] = np.stack([np.interp(run['tb'] - shift, run['tb'], run['y_b'][:, p]) for p in range(run['y_b'].shape[1])], 1)
    elif kind == 'clock_offset':
        run['tb'] = run['tb'] + rng.choice([-1.0, 1.0]) * CLOCK_OFFSET * (run['tb'] >= onset)
    else:
        c = current_regime(run, t0, model, xf, args)
        k = int(rng.choice([j for j in range(model.A.shape[0]) if j != c]))
        dz = latent_effect(run, onset, min(len(run['u']), t0 + args.attribution + args.horizon), c, k, model)
        effect_e = dz @ model.W_e.numpy().T
        run['y_e'][:len(dz)] += effect_e if xf is None else effect_e @ xf['comps']
        run['y_b'] += bold_effect(run, dz, model, args.lags)
    return run
