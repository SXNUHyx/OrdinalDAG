"""Ordinal structural EM (Luo, Moffa and Kuipers 2021) for independent rows.
E-step: Gibbs sampling of the latent Gaussian variables given the categories.
M-step: BIC-penalised Gaussian DAG search over the expected covariance
(hill climbing with iterated local search), optionally restricted by tiers.
Missing categories are coded -1; their latent values are drawn from the untruncated
full conditional (missing at random under the latent model)."""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm
from .core import regularize, fit_gaussian, oce, acyclic
from .search_ils import ils, exact_search

class OSEM:
    def __init__(self, lam=1., R=20, burn=10, min_em=5, max_em=15, restarts=4, kicks=15, seed=0, allowed=None, exact=False):
        self.lam = lam; self.R = R; self.burn = burn; self.min_em = min_em; self.max_em = max_em
        self.restarts = restarts; self.kicks = kicks; self.seed = seed; self.allowed0 = allowed; self.exact = exact

    def fit(self, C, levels=None):
        C = np.asarray(C).astype(int); n, d = C.shape; miss = C < 0; Cc = np.where(miss, 0, C)
        self.levels = list(np.max(C, 0) + 1) if levels is None else list(levels)
        self.allowed = ~np.eye(d, dtype=bool) if self.allowed0 is None else self.allowed0.copy()
        rng = np.random.default_rng(self.seed); self.cuts = []; Y = np.empty((n, d)); LO = np.empty((n, d)); HI = np.empty((n, d))
        for j, q in enumerate(self.levels):   # thresholds: Eq. (alphahat), observed categories only
            cnt = np.bincount(C[~miss[:, j], j], minlength=q) + .5; prob = np.cumsum(cnt) / cnt.sum()
            c = np.r_[-np.inf, ndtri(prob[:-1]), np.inf]; self.cuts.append(c); prev = np.r_[0, prob[:-1]]
            Y[:, j] = np.where(miss[:, j], 0., ndtri((prev[Cc[:, j]] + prob[Cc[:, j]]) / 2))
            LO[:, j] = np.where(miss[:, j], -np.inf, c[Cc[:, j]]); HI[:, j] = np.where(miss[:, j], np.inf, c[Cc[:, j] + 1])
        S = regularize(np.cov(Y, rowvar=False)); A = np.zeros((d, d), bool); self.trace = []; stable = 0
        for it in range(self.max_em):
            P = np.linalg.inv(S); acc = np.zeros((d, d))
            for draw in range(self.burn + self.R):
                for j in range(d):
                    mean = Y[:, j] - Y @ P[:, j] / P[j, j]; sd = 1 / np.sqrt(P[j, j])
                    lo_b = LO[:, j]; hi_b = HI[:, j]
                    lo = ndtr((lo_b - mean) / sd); hi = ndtr((hi_b - mean) / sd)
                    y = mean + sd * ndtri(np.clip(lo + (hi - lo) * rng.random(n), 1e-14, 1 - 1e-14))
                    bad = (hi - lo < 1e-12) | (y < lo_b) | (y >= hi_b)
                    if np.any(bad):
                        y[bad] = truncnorm.rvs((lo_b[bad] - mean[bad]) / sd, (hi_b[bad] - mean[bad]) / sd, loc=mean[bad], scale=sd, random_state=rng)
                    Y[:, j] = y
                if draw >= self.burn: acc += Y.T @ Y
            Se = regularize(acc / (n * self.R))
            if self.exact: new, score = exact_search(Se, n, self.lam, self.allowed)   # exact M-step (small p)
            else: new, score = ils(Se, n, self.lam, self.allowed, A, self.restarts, self.kicks, seed=self.seed + it)
            B, v, S = fit_gaussian(Se, new); changed = int(np.sum(new != A))
            self.trace.append(dict(iteration=it + 1, changed=changed, score=float(score)))
            stable = stable + 1 if changed == 0 else 0; A = new
            if stable >= 2 and it + 1 >= self.min_em: break
        self.A, self.B, self.v, self.Sigma, self.Se = A, B, v, S, Se
        self.converged = stable >= 2
        assert acyclic(A) and not np.any(A & ~self.allowed)
        return self

    def effect(self, s, t, low=0, high=None):
        return oce(self.B, self.v, self.cuts, s, t, low, high)
