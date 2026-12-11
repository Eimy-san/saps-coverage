import numpy as np
import torch


class RunningStats:
    """Diagonal (per-dim) running statistics for a domain."""

    def __init__(self, dim, momentum=0.05):
        self.dim = dim
        self.momentum = momentum
        self.n = 0
        self.mean = torch.zeros(dim)
        self.var = torch.ones(dim)

    def update(self, feats):
        with torch.no_grad():
            f = feats.detach().float().cpu()
            n = f.shape[0]
            if n == 0:
                return
            mean_b = f.mean(0)
            var_b = f.var(0, unbiased=False) + 1e-6
            if self.n == 0:
                self.mean, self.var, self.n = mean_b, var_b, n
            else:
                m = self.momentum
                self.mean = (1 - m) * self.mean + m * mean_b
                self.var = (1 - m) * self.var + m * var_b
                self.n += n

    @property
    def sigma(self):
        return self.var.clamp_min(1e-8).sqrt()


def style_att(train_stats, domains, eps=1e-6):
    """Per-dim style-share weights from domain-conditional stats.

    w_j = std_d(mu_dj) / (pooled within-domain std_j)  -- higher means the dim
    varies mostly ACROSS domains (style), lower means within (semantic).
    Returns att in [0,1]^dim (1 = semantic, 0 = pure style).
    With fewer than 2 domains, between-domain variance is undefined -> att = 1.
    """
    if len(domains) < 2:
        d = train_stats[domains[0]].mean.shape[0]
        return torch.ones(d), torch.zeros(d)
    means = torch.stack([train_stats[d].mean for d in domains])
    within = (
        torch.stack([train_stats[d].var for d in domains]).mean(0).clamp_min(eps).sqrt()
    )
    between = means.std(0, unbiased=False)
    ratio = between / (within + eps)
    ratio = ratio / (ratio.max() + eps)
    return 1.0 - ratio, ratio


def neutralize_diag(z, mu_d, sigma_d, att, lam):
    """Domain-conditional per-dim standardization with style attenuation.

    lam=0 -> identity; lam=1 -> (z - mu_d)/sigma_d * att.
    Same functional form at train (domain stats) and test (target stats).
    """
    lam = float(lam)
    if lam == 0.0:
        return z
    s = (z - lam * mu_d) / sigma_d.pow(lam)
    return s * att.pow(lam)


def diag_style_embed(mu, sigma):
    return torch.cat([mu, torch.log(sigma + 1e-8)])


def diag_dsi(mu_t, sig_t, mu_d, sig_d):
    """Distance between diagonal Gaussians in standardized space."""
    d = ((mu_t - mu_d) / (sig_t + 1e-8)).pow(2).sum()
    d = d + 2.0 * (torch.log(sig_t + 1e-8) - torch.log(sig_d + 1e-8)).pow(2).sum()
    return float(d.sqrt())


def w2_gauss(m1, c1, m2, c2):
    """Squared 2-Wasserstein distance between full Gaussians (ablation use)."""
    d_m = (m1 - m2).pow(2).sum()
    d = c1.shape[0]
    eye = torch.eye(d, device=c1.device, dtype=c1.dtype)
    c1 = c1 + eye * 1e-6
    c2 = c2 + eye * 1e-6
    evals1, evecs1 = torch.linalg.eigh(c1)
    s1 = (evecs1 * torch.clamp(evals1, min=1e-10).sqrt()) @ evecs1.T
    inner = s1 @ c2 @ s1
    evals_i = torch.clamp(torch.linalg.eigvalsh(inner), min=0.0)
    tr = torch.diagonal(c1).sum() + torch.diagonal(c2).sum() - 2 * evals_i.sqrt().sum()
    return float(d_m + tr)
