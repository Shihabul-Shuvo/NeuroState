import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.vq import kmeans2

from .kalman import hrf, kalman, gpb1, backward_sample, loglik


CORE = ('A', 'B', 'log_q', 'W_e', 'log_se', 'W_b', 'log_sb', 'hrf_pop', 'b_pop')
STAGES = (
    CORE,
    CORE + ('trans', 'trans_u', 'hrf_sub', 'log_amp', 'b_sub'),
    CORE + ('trans', 'trans_u', 'hrf_sub', 'log_amp', 'b_sub', 'alpha_e', 'G_e', 'alpha_b', 'D_b'),
)


class NeuroState(nn.Module):
    def __init__(self, n_eeg, n_bold, n_u, n_qe, n_qb, latent_dim, regimes, lags, participants, eeg_blocks, bold_blocks,
                 anomaly_scale):
        super().__init__()
        d, K = latent_dim, regimes
        self.lags = lags
        self.anomaly_scale = anomaly_scale
        self.participants = [str(s) for s in participants]
        self.A = nn.Parameter(0.9 * torch.eye(d, dtype=torch.float64).repeat(K, 1, 1))
        self.B = nn.Parameter(torch.zeros(K, d, n_u, dtype=torch.float64))
        self.log_q = nn.Parameter(torch.full((K, d), math.log(0.1), dtype=torch.float64))
        self.trans = nn.Parameter(4.0 * torch.eye(K, dtype=torch.float64))
        self.trans_u = nn.Parameter(torch.zeros(K, n_u, dtype=torch.float64))
        self.W_e = nn.Parameter(0.1 * torch.randn(n_eeg, d, dtype=torch.float64))
        self.log_se = nn.Parameter(torch.zeros(n_eeg, dtype=torch.float64))
        self.alpha_e = nn.Parameter(torch.full((n_qe,), -8.0, dtype=torch.float64))
        self.G_e = nn.Parameter(torch.zeros(n_eeg, n_qe, dtype=torch.float64))
        self.W_b = nn.Parameter(0.1 * torch.randn(n_bold, d, dtype=torch.float64))
        self.log_sb = nn.Parameter(torch.zeros(n_bold, dtype=torch.float64))
        self.alpha_b = nn.Parameter(torch.full((n_qb,), -8.0, dtype=torch.float64))
        self.D_b = nn.Parameter(torch.zeros(n_bold, n_qb, dtype=torch.float64))
        self.hrf_pop = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.hrf_sub = nn.Parameter(torch.zeros(max(len(participants), 1), 2, dtype=torch.float64))
        self.log_amp = nn.Parameter(torch.zeros(max(len(participants), 1), n_bold, dtype=torch.float64))
        self.b_pop = nn.Parameter(torch.zeros(n_bold, dtype=torch.float64))
        self.b_sub = nn.Parameter(torch.zeros(max(len(participants), 1), n_bold, dtype=torch.float64))
        self.register_buffer('eeg_blocks', torch.as_tensor(eeg_blocks, dtype=torch.float64))
        self.register_buffer('bold_blocks', torch.as_tensor(bold_blocks, dtype=torch.float64))

    @property
    def state_dim(self):
        return self.A.shape[-1] * (self.lags + 1)

    def index(self, subs):
        lookup = {s: i for i, s in enumerate(self.participants)}
        return np.array([lookup.get(str(s), -1) for s in subs])

    def export(self, dtype=torch.float64):
        d = self.A.shape[-1]
        c = lambda x: x.to(dtype)
        return SimpleNamespace(
            A=c(self.A), B=c(self.B), Q=c(torch.exp(self.log_q)), trans=c(self.trans), trans_u=c(self.trans_u),
            W_e=c(self.W_e), var_e=c(torch.exp(2.0 * self.log_se)), alpha_e=c(F.softplus(self.alpha_e)), G_e=c(self.G_e),
            W_b=c(self.W_b), var_b=c(torch.exp(2.0 * self.log_sb)), alpha_b=c(F.softplus(self.alpha_b)), D_b=c(self.D_b),
            gamma_e=c(torch.cat([self.anomaly_scale * self.eeg_blocks, torch.zeros_like(self.eeg_blocks[:1])])),
            mask_b=c(torch.cat([self.anomaly_scale * self.bold_blocks, torch.zeros_like(self.bold_blocks[:1])])),
            ell=torch.arange(self.lags + 1, dtype=dtype), eye=torch.eye(d, dtype=dtype),
            eye_lag=torch.eye(d, self.state_dim, dtype=dtype))

    def phi(self, idx):
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        known = (idx >= 0).to(torch.float64)[:, None]
        i = idx.clamp(min=0)
        dev = self.hrf_sub[i] * known
        return (self.hrf_pop[0] + dev[:, 0], torch.exp(self.hrf_pop[1] + dev[:, 1]), torch.exp(self.log_amp[i] * known),
                self.b_pop + self.b_sub[i] * known)

    def plan(self, idx, regime, eta=None):
        B, T = regime.shape
        lat, disp, amp, base = self.phi(idx)
        eta = torch.as_tensor(np.tile([0.0, 1.0, 1.0], (B, 1)) if eta is None else np.asarray(eta), dtype=torch.float64)
        none = torch.full((B, T), -1, dtype=torch.long)
        return {'regime': regime.long(), 'lat': (lat + eta[:, 0])[:, None].expand(B, T), 'disp': disp[:, None].expand(B, T),
                'amp': amp, 'base': base, 'se': eta[:, 1], 'sb': eta[:, 2], 'anom_e': none, 'anom_b': none}

    def prior(self, args):
        K = self.trans.shape[0]
        conc = args.trans_concentration + args.sticky * torch.eye(K, dtype=torch.float64)
        sd = torch.tensor(args.hrf_prior_sd, dtype=torch.float64)
        return (((conc - 1.0) * torch.log_softmax(self.trans, 1)).sum() - 0.5 * ((self.hrf_sub / sd) ** 2).sum()
                - 0.5 * ((self.log_amp / args.amp_prior_sd) ** 2).sum() - 0.5 * ((self.b_sub / args.baseline_prior_sd) ** 2).sum()
                - args.nuisance_l1 * (self.G_e.abs().sum() + self.D_b.abs().sum()))

    def regime_logp(self, regime, u):
        logits = self.trans[regime[:, :-1]] + u[:, 1:] @ self.trans_u.T
        return torch.log_softmax(logits, -1).gather(-1, regime[:, 1:, None]).sum()

    @torch.no_grad()
    def initialize(self, data, seed):
        d, K = self.A.shape[-1], self.A.shape[0]
        ye = data['y_e'] - data['q_e'] @ self.G_e.T
        flat = ye.reshape(-1, ye.shape[-1])
        _, S, V = torch.linalg.svd(flat - flat.mean(0), full_matrices=False)
        scale = S[:d] / math.sqrt(len(flat))
        self.W_e.copy_(V[:d].T * scale)
        self.log_se.copy_(0.5 * torch.log((flat.var(0) - (self.W_e ** 2).sum(1)).clamp(min=1e-2 * flat.var(0))))
        z = (ye - flat.mean(0)) @ V[:d].T / scale
        h = hrf(torch.arange(self.lags + 1, dtype=torch.float64)[None] + data['frac'][:, data['has_b']][:, :1], torch.ones(1, dtype=torch.float64))
        pad = torch.cat([z.new_zeros(z.shape[0], self.lags, d), z], 1)
        steps = np.flatnonzero(data['has_b'])
        x = torch.stack([torch.einsum('nl,nld->nd', h, pad[:, s:s + self.lags + 1].flip(1)) for s in steps], 1)
        yb = data['y_b'][:, steps].reshape(-1, data['y_b'].shape[-1])
        X = torch.cat([x.reshape(-1, d), x.new_ones(len(yb), 1)], 1)
        coef = torch.linalg.lstsq(X, yb).solution
        self.W_b.copy_(coef[:d].T)
        self.b_pop.copy_(coef[d])
        self.log_sb.copy_(0.5 * torch.log((yb - X @ coef).var(0).clamp(min=1e-4)))
        smooth = torch.nn.functional.avg_pool1d(z.transpose(1, 2), 10, 10).transpose(1, 2).reshape(-1, d).numpy()
        centers, _ = kmeans2(smooth, K, seed=seed, minit='++')
        return torch.as_tensor(centers, dtype=torch.float64)

    @torch.no_grad()
    def split_regimes(self, centers):
        eye = torch.eye(self.A.shape[-1], dtype=torch.float64)
        for k in range(self.A.shape[0]):
            self.A[k] = self.A[0]
            self.log_q[k] = self.log_q[0]
            self.B[k] = self.B[0]
            self.B[k, :, 0] = (eye - self.A[0]) @ centers[k]

    def fit(self, data, args, log, seed):
        g = torch.Generator().manual_seed(seed)
        N, T = data['y_e'].shape[:2]
        K, D = self.A.shape[0], self.state_dim
        centers = self.initialize(data, seed)
        for stage, steps in enumerate(args.fit_steps):
            if stage == 1:
                self.split_regimes(centers)
            for name, prm in self.named_parameters():
                prm.requires_grad_(name in STAGES[stage])
            opt = torch.optim.Adam([prm for prm in self.parameters() if prm.requires_grad], lr=args.lr)
            for it in range(steps):
                idx = torch.randperm(N, generator=g)[:args.fit_batch]
                seg = {k: (v[idx] if torch.is_tensor(v) else v) for k, v in data.items()}
                B = len(idx)
                m0, P0 = torch.zeros(B, D, dtype=torch.float64), torch.eye(D, dtype=torch.float64).repeat(B, 1, 1)
                regime = torch.zeros(B, T, dtype=torch.long)
                if stage > 0:
                    with torch.no_grad():
                        probs, mats, _ = gpb1(self.export(), seg, self.plan(seg['sub'], regime), m0, P0,
                                              torch.full((B, K), 1.0 / K, dtype=torch.float64))
                    regime = backward_sample(probs, mats, g)
                stats = kalman(self.export(), seg, self.plan(seg['sub'], regime), m0, P0)[0]
                bound = loglik(stats).sum() + (self.regime_logp(regime, seg['u']) if stage > 0 else 0.0) + self.prior(args) * B / N
                loss = -bound / stats[:, 0].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if it % args.log_every == 0 or it == steps - 1:
                    log(f'fit stage {stage + 1}/{len(args.fit_steps)} step {it}: bound per observation {-loss.item():.4f}')
        for prm in self.parameters():
            prm.requires_grad_(False)
        return self
