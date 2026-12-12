import numpy as np
from scipy.special import logsumexp, softmax


VARIANTS = (
    ('Full NeuroState', {}),
    ('Integrated weights in P', {'integrated': True}),
    ('Posterior eta weights', {'posterior_eta': True}),
    ('Nominal-setting margins', {'nominal_only': True}),
    ('No fit screen', {'screen': False}),
    ('No H0', {'drop': 0}),
    ('Fixed HRF (no HD)', {'drop': 2, 'fixed_hrf': True}),
    ('No HA', {'drop': 3}),
    ('EEG-only evidence', {'evidence': 'eeg'}),
    ('BOLD-only evidence', {'evidence': 'bold'}),
)


def masked_softmax(logits, mask):
    x = np.where(mask, logits, -np.inf)
    top = np.max(x, -1, keepdims=True)
    e = np.where(mask, np.exp(x - np.where(np.isfinite(top), top, 0.0)), 0.0)
    total = e.sum(-1, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def robust_rule(S, pi, mu, sd, args, hmask=None, emask=None, screen=True, integrated=False, rho=None):
    n, H, _ = S.shape
    hmask = np.ones(H, bool) if hmask is None else hmask
    emask = np.ones(S.shape[-1], bool) if emask is None else emask
    Se = S[..., emask]
    adm = hmask & ((((Se - mu) / sd).max(-1) >= -args.gamma) if screen else np.ones((n, H), bool))
    M = (Se[:, :, None] - Se[:, None, :]).min(-1)
    plaus = adm & ~((M > args.tau) & adm[:, :, None]).any(1)
    worst = np.log(pi) + Se.min(-1) / args.Tc
    weight = np.log(pi) + logsumexp(np.log(rho[emask] / rho[emask].sum()) + Se / args.Tc, -1) if integrated else worst
    forced = np.where(hmask, worst, -np.inf).argmax(1)
    rivals = hmask[None] & (np.arange(H)[None] != forced[:, None])
    return {'adm': adm, 'plaus': plaus, 'w': masked_softmax(weight, plaus), 'rejected': ~adm.any(1), 'unique': plaus.sum(1) == 1,
            'forced': forced, 'top': masked_softmax(worst, np.broadcast_to(hmask, (n, H))).max(1),
            'margin': np.where(rivals, M[np.arange(n), forced], np.inf).min(1)}


def posterior(S, pi, rho, Tc):
    return softmax(np.log(pi) + logsumexp(np.log(rho) + S / Tc, -1), -1)


def stacking(F, rho, iters=1000):
    lp = logsumexp(np.log(rho) + F, -1)
    w = np.full(F.shape[1], 1.0 / F.shape[1])
    with np.errstate(divide='ignore'):
        for _ in range(iters):
            w = softmax(np.log(w) + lp, 1).mean(0)
    return w


def variant(scores, calib, args, pi, eta, rho, nominal, evidence='full', integrated=False, posterior_eta=False, nominal_only=False,
            screen=True, drop=None, fixed_hrf=False):
    S = scores[evidence]
    hmask = np.ones(S.shape[1], bool)
    if drop is not None:
        hmask[drop] = False
    emask = np.arange(len(eta)) == nominal if nominal_only else (eta[:, 0] == 0.0 if fixed_hrf else np.ones(len(eta), bool))
    fmask = eta[:, 0] == 0.0 if fixed_hrf else np.ones(len(eta), bool)
    rule = robust_rule(S, pi, calib['mu'][evidence], calib['sd'][evidence], args, hmask, emask, screen, integrated, rho)
    rf = rho * fmask / (rho * fmask).sum()
    comp = softmax(np.where(fmask, np.log(rf + 1e-300) + scores['full'], -np.inf), -1) if posterior_eta else np.broadcast_to(rf, S.shape)
    return rule, rule['w'][..., None] * comp, rf


def forecasters(scores, calib, args, pi, eta, rho, nominal, stack):
    S = scores['full']
    n, H, m = S.shape
    W = {'C0': np.zeros((n, H, m)), 'C1n': np.zeros((n, H, m))}
    W['C0'][:, 0] = rho
    W['C1n'][..., nominal] = posterior(S[..., [nominal]], pi, np.ones(1), args.Tc)
    W['C1'] = softmax((np.log(pi)[:, None] + np.log(rho) + S / args.Tc).reshape(n, -1), -1).reshape(n, H, m)
    W['C2'] = np.broadcast_to(np.asarray(stack)[:, None] * rho, (n, H, m))
    rule, W['C3'], _ = variant(scores, calib, args, pi, eta, rho, nominal)
    return W, rule


def log_score(W, F, Fk=None, rejected=None, rho=None):
    with np.errstate(divide='ignore'):
        ls = logsumexp(np.log(W) + F, axis=(1, 2))
        if rejected is not None and rejected.any():
            ls[rejected] = logsumexp(np.log(rho) + Fk[rejected, 0], -1)
    return ls
