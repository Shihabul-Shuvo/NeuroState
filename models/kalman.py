import math

import torch


LOG2PI = math.log(2.0 * math.pi)
LG6, LG16 = math.lgamma(6.0), math.lgamma(16.0)


def hrf(t, disp):
    s = (t / disp).clamp(min=1e-6)
    ls = torch.log(s)
    g = torch.exp(5.0 * ls - s - LG6) - torch.exp(15.0 * ls - s - LG16) / 6.0
    return torch.where(t > 0, 1.2 * g / disp, torch.zeros_like(g))


def logdiag(L):
    return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)


def block(s, d, n):
    return slice((s % n) * d, (s % n + 1) * d)


def predict(m, P, A, c, Q, s):
    d = A.shape[-1]
    n = P.shape[-1] // d
    cur, new = block(s - 1, d, n), block(s, d, n)
    row = A @ P[:, cur]
    corner = row[:, :, cur] @ A.transpose(1, 2) + torch.diag_embed(Q)
    mn = (A @ m[:, cur, None]).squeeze(-1) + c
    if torch.is_grad_enabled():
        idx = torch.arange(new.start, new.stop)
        row = row.index_copy(2, idx, corner)
        P = P.index_copy(1, idx, row)
        return m.index_copy(1, idx, mn), P.index_copy_(2, idx, row.transpose(1, 2))
    row[:, :, new] = corner
    m[:, new] = mn
    P[:, new] = row
    P[:, :, new] = row.transpose(1, 2)
    return m, P


def compress(y, W, R):
    if R.dim() == 2:
        RiW, logdet_r = W / R[..., None], torch.log(R).sum(1)
    else:
        Lr = torch.linalg.cholesky(R)
        RiW, logdet_r = torch.cholesky_solve(W, Lr), logdiag(Lr)
    Lc = torch.linalg.cholesky(W.transpose(1, 2) @ RiW)
    yhat = torch.cholesky_solve(RiW.transpose(1, 2) @ y[..., None], Lc)
    resid = y[..., None] - W @ yhat
    rho = (resid * (resid / R[..., None] if R.dim() == 2 else torch.cholesky_solve(resid, Lr))).sum((1, 2))
    return yhat.squeeze(-1), torch.cholesky_inverse(Lc), logdet_r + logdiag(Lc), rho


def update(m, P, H, y, R):
    PH = P @ H.transpose(1, 2)
    L = torch.linalg.cholesky(H @ PH + R)
    e = y - (H @ m[..., None]).squeeze(-1)
    sol = torch.cholesky_solve(torch.cat([e[..., None], PH.transpose(1, 2)], 2), L)
    m = m + (PH @ sol[..., :1]).squeeze(-1)
    P = torch.baddbmm(P, PH, sol[..., 1:], alpha=-1.0) if torch.is_grad_enabled() else P.baddbmm_(PH, sol[..., 1:], alpha=-1.0)
    return m, P, logdiag(L), (e * sol[..., 0]).sum(1)


def eeg_terms(p, seg, plan, t):
    q = seg['q_e'][:, t]
    r = p.var_e * (1.0 + q @ p.alpha_e)[:, None] * plan['se'][:, None] ** 2
    return seg['y_e'][:, t] - q @ p.G_e.T, p.W_e.expand(len(r), -1, -1), torch.diag_embed(r) + p.gamma_e[plan['anom_e'][:, t]]


def bold_terms(p, seg, plan, t, s):
    n = len(p.ell)
    q = seg['q_b'][:, t]
    h = hrf(p.ell + seg['frac'][:, t, None] - plan['lat'][:, t, None], plan['disp'][:, t, None])[:, (s - torch.arange(n)) % n]
    H = (h[:, None, :, None] * p.eye[None, :, None, :]).reshape(len(h), p.eye.shape[0], -1)
    r = p.var_b * (1.0 + q @ p.alpha_b)[:, None] * plan['sb'][:, None] ** 2 + p.mask_b[plan['anom_b'][:, t]]
    return seg['y_b'][:, t] - plan['base'] - q @ p.D_b.T, plan['amp'][..., None] * p.W_b, r, H


def observe(p, seg, plan, t, s, m, P, eeg=True, bold=True):
    B = m.shape[0]
    d = p.eye.shape[0]
    Hs, ys, Cs, n, ld, rho = [], [], [], 0, 0.0, 0.0
    if eeg and seg['has_e'][t]:
        y, W, R = eeg_terms(p, seg, plan, t)
        yh, C, l, r = compress(y, W, R)
        Hs.append(torch.roll(p.eye_lag, (s % len(p.ell)) * d, 1).expand(B, -1, -1))
        ys, Cs, n, ld, rho = ys + [yh], Cs + [C], n + y.shape[1], ld + l, rho + r
    if bold and seg['has_b'][t]:
        y, W, R, H = bold_terms(p, seg, plan, t, s)
        yh, C, l, r = compress(y, W, R)
        Hs.append(H)
        ys, Cs, n, ld, rho = ys + [yh], Cs + [C], n + y.shape[1], ld + l, rho + r
    if not Hs:
        return m, P, m.new_zeros(B, 3)
    R = m.new_zeros(B, d * len(Cs), d * len(Cs))
    for i, C in enumerate(Cs):
        R[:, i * d:(i + 1) * d, i * d:(i + 1) * d] = C
    m, P, logdet, mahal = update(m, P, torch.cat(Hs, 1), torch.cat(ys, 1), R)
    return m, P, torch.stack([m.new_full((B,), float(n)), logdet + ld, mahal + rho], 1)


def bold_marginal(p, seg, plan, t, s, m, P):
    y, W, r, H = bold_terms(p, seg, plan, t, s)
    WH = W @ H
    var = ((WH @ P) * WH).sum(-1) + r
    return (WH @ m[..., None]).squeeze(-1) + plan['base'] + seg['q_b'][:, t] @ p.D_b.T, var


def drift(p, seg, plan, t):
    r = plan['regime'][:, t]
    return p.A[r], (p.B[r] @ seg['u'][:, t, :, None]).squeeze(-1), p.Q[r]


def kalman(p, seg, plan, m, P, eeg=True, bold=True, closed=True, start=0):
    stats, marg = m.new_zeros(m.shape[0], 3), []
    for t in range(plan['regime'].shape[1]):
        m, P = predict(m, P, *drift(p, seg, plan, t), start + t)
        if closed:
            m, P, s = observe(p, seg, plan, t, start + t, m, P, eeg, bold)
            stats = stats + s
        elif seg['has_b'][t]:
            marg.append(bold_marginal(p, seg, plan, t, start + t, m, P))
    return stats, m, P, marg


def loglik(stats, kappa=1.0):
    return -0.5 * (stats[..., 0] * (LOG2PI + math.log(kappa)) + stats[..., 1] + stats[..., 2] / kappa)


def repeat(d, K):
    return {k: (v.repeat_interleave(K, 0) if torch.is_tensor(v) else v) for k, v in d.items()}


def gpb1(p, seg, plan, m, P, w, start=0):
    B, K = w.shape
    D = m.shape[1]
    segk, plank = repeat(seg, K), repeat(plan, K)
    plank['regime'] = torch.arange(K).repeat(B)[:, None].expand(-1, plan['regime'].shape[1])
    probs, mats, switch = [], [], []
    for t in range(plan['regime'].shape[1]):
        Tm = torch.softmax(p.trans + (seg['u'][:, t] @ p.trans_u.T)[:, None, :], -1)
        mk, Pk = predict(m.repeat_interleave(K, 0), P.repeat_interleave(K, 0), *drift(p, segk, plank, t), start + t)
        mk, Pk, s = observe(p, segk, plank, t, start + t, mk, Pk)
        joint = torch.log(w)[:, :, None] + torch.log(Tm) + loglik(s).view(B, 1, K)
        post = torch.softmax(joint.flatten(1), 1).view(B, K, K)
        switch.append(1.0 - torch.diagonal(post, dim1=1, dim2=2).sum(1))
        w = post.sum(1).clamp_min(1e-12)
        w = w / w.sum(1, keepdim=True)
        mk, Pk = mk.view(B, K, D), Pk.view(B, K, D, D)
        m = (w[..., None] * mk).sum(1)
        dm = mk - m[:, None]
        P = (w[..., None, None] * (Pk + dm[..., None] * dm[..., None, :])).sum(1)
        probs.append(w)
        mats.append(Tm)
    return torch.stack(probs, 1), torch.stack(mats, 1), torch.stack(switch, 1)


def backward_sample(probs, mats, generator=None):
    B, T, K = probs.shape
    c = torch.empty(B, T, dtype=torch.long)
    c[:, -1] = torch.multinomial(probs[:, -1], 1, generator=generator).squeeze(1)
    rows = torch.arange(B)
    for t in range(T - 2, -1, -1):
        w = probs[:, t] * mats[rows, t + 1, :, c[:, t + 1]]
        c[:, t] = torch.multinomial(w / w.sum(1, keepdim=True), 1, generator=generator).squeeze(1)
    return c


def sample_window(p, seg, plan, m, P, generator=None, start=0):
    B, D = m.shape
    d = p.eye.shape[0]
    n = D // d
    L = torch.linalg.cholesky(P + 1e-6 * torch.eye(D, dtype=P.dtype))
    x = m + (L @ torch.randn(B, D, 1, generator=generator, dtype=m.dtype)).squeeze(-1)
    y_e, y_b = seg['y_e'].clone(), seg['y_b'].clone()
    for t in range(plan['regime'].shape[1]):
        s = start + t
        A, c, Q = drift(p, seg, plan, t)
        z = (A @ x[:, block(s - 1, d, n), None]).squeeze(-1) + c + Q.sqrt() * torch.randn(B, d, generator=generator, dtype=m.dtype)
        x[:, block(s, d, n)] = z
        if seg['has_e'][t]:
            y, W, R = eeg_terms(p, seg, plan, t)
            noise = (torch.linalg.cholesky(R) @ torch.randn(B, R.shape[1], 1, generator=generator, dtype=m.dtype)).squeeze(-1)
            y_e[:, t] = (W @ z[..., None]).squeeze(-1) + (seg['y_e'][:, t] - y) + noise
        if seg['has_b'][t]:
            y, W, r, H = bold_terms(p, seg, plan, t, s)
            y_b[:, t] = (W @ H @ x[..., None]).squeeze(-1) + (seg['y_b'][:, t] - y) + r.sqrt() * torch.randn(r.shape, generator=generator, dtype=m.dtype)
    return y_e, y_b
