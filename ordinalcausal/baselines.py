"""Existing structure learning algorithms used for comparison (Section 5.6 and Section 6).

* PC algorithm (Spirtes, Glymour and Scheines 2000), order-independent version of Colombo and
  Maathuis (2014), with Fisher's z test of zero partial correlation:
    - pc_pearson : Pearson correlations of the recorded values (a Gaussian model for the raw data);
    - pc_rank    : rank-based correlations 2 sin(pi rho_S / 6) (Harris and Drton 2013), valid for a
                   Gaussian copula with continuous margins.
* Gaussian BIC: the score of Eq. (mstep) applied to the correlation matrix of the raw values or of
  the integer codes of the ordinal states, maximised exactly (or by iterated local search).
* Multinomial BIC: the BIC of a discrete Bayesian network in which the ordinal states are treated as
  nominal categories (conditional probability tables), maximised exactly by dynamic programming.

Every function returns a partially directed graph (D, U): D[i, j] = True for a directed edge i -> j,
U symmetric for undirected edges, so that every method is compared on the scale of a CPDAG."""
import itertools
import numpy as np
from scipy.stats import norm
from .tools import _closure, cpdag, skeleton
from .search_ils import exact_search

# ------------------------------------------------------------------ correlations
def pearson(X):
    """Pairwise-complete Pearson correlations and the smallest pairwise sample size."""
    import pandas as pd
    df = pd.DataFrame(X); R = df.corr().values; ok = (~df.isna()).values.astype(float)
    return R, int((ok.T @ ok).min())

def rank_corr(X):
    """Harris and Drton (2013): Spearman's rho_S mapped to the Pearson scale, 2 sin(pi rho_S / 6)."""
    import pandas as pd
    df = pd.DataFrame(X); rs = df.corr(method='spearman').values; ok = (~df.isna()).values.astype(float)
    R = 2 * np.sin(np.pi * rs / 6); np.fill_diagonal(R, 1.)
    return R, int((ok.T @ ok).min())

def _nearest_pd(R, eps=1e-6):
    w, V = np.linalg.eigh((R + R.T) / 2); w = np.maximum(w, eps); S = V @ np.diag(w) @ V.T
    d = np.sqrt(np.diag(S)); return S / d[:, None] / d[None, :]

# ------------------------------------------------------------------ PC algorithm
def _pcor(R, i, j, K):
    if not K: return R[i, j]
    idx = [i, j] + list(K); P = np.linalg.pinv(R[np.ix_(idx, idx)])
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])

def pc(R, n, alpha=.01, max_order=None, sink=None):
    """PC-stable with Fisher's z test on the correlation matrix R (sample size n).
    v-structures are oriented from the separating sets; conflicting orientations are left
    undirected; Meek's rules R1-R3 complete the orientation. With sink=t (background knowledge
    that node t has no children), every edge at t is oriented into t before Meek's rules,
    and v-structures that point out of t are discarded. Returns (D, U)."""
    R = _nearest_pd(np.asarray(R, float)); d = len(R); adj = ~np.eye(d, dtype=bool); sep = {}
    zc = norm.ppf(1 - alpha / 2); ell = 0
    while True:
        adj_now = adj.copy(); any_tested = False
        for i in range(d):
            for j in range(d):
                if i == j or not adj[i, j]: continue
                nb = [k for k in np.flatnonzero(adj_now[i]) if k != j]
                if len(nb) < ell: continue
                any_tested = True
                for K in itertools.combinations(nb, ell):
                    r = np.clip(_pcor(R, i, j, K), -.999999, .999999)
                    z = np.sqrt(max(n - len(K) - 3, 1)) * .5 * np.log((1 + r) / (1 - r))
                    if abs(z) < zc:
                        adj[i, j] = adj[j, i] = False; sep[(i, j)] = sep[(j, i)] = set(K); break
        ell += 1
        if not any_tested or (max_order is not None and ell > max_order): break
    # v-structures
    arrow = np.zeros((d, d), bool)
    for k in range(d):
        for i, j in itertools.combinations(np.flatnonzero(adj[k]), 2):
            if not adj[i, j] and k not in sep.get((i, j), set()):
                arrow[i, k] = True; arrow[j, k] = True
    if sink is not None: arrow[sink, :] = False
    both = arrow & arrow.T
    D = arrow & ~both
    allowed = np.ones((d, d), bool)
    if sink is not None:
        allowed[sink, :] = False; D[:, sink] = adj[:, sink]
    U = adj & ~D & ~D.T
    D, U = _closure(D, U, allowed, adj)
    return D, U

def pc_pearson(X, alpha=.01, sink=None):
    R, n = pearson(X); return pc(R, n, alpha, sink=sink)

def pc_rank(X, alpha=.01, sink=None):
    R, n = rank_corr(X); return pc(R, n, alpha, sink=sink)

def _allowed(d, sink):
    A = ~np.eye(d, dtype=bool)
    if sink is not None: A[sink, :] = False
    return A

# ------------------------------------------------------------------ score-based
def gaussian_bic(X, exact=True, lam=1., sink=None):
    """Gaussian BIC on the (pairwise-complete) correlation matrix of X; returns the CPDAG
    (with sink=t: the class restricted to DAGs in which t has no children)."""
    from .search_ils import ils
    R, n = pearson(X); R = _nearest_pd(R); d = len(R); al = _allowed(d, sink)
    A = exact_search(R, n, lam, al)[0] if exact else ils(R, n, lam, al)[0]
    return cpdag(A, None if sink is None else al)

def _exact_generic(d, local, allowed=None):
    """Dynamic programming over subsets for a decomposable score local(j, parents)."""
    allowed = ~np.eye(d, dtype=bool) if allowed is None else allowed; best = {}
    for j in range(d):
        rest = [k for k in range(d) if k != j]
        for r in range(len(rest) + 1):
            for U in itertools.combinations(rest, r):
                sc = (local(j, U), U) if all(allowed[k, j] for k in U) else (-np.inf, ())
                for k in U:
                    b = best[(j, tuple(x for x in U if x != k))]
                    if b[0] > sc[0]: sc = b
                best[(j, U)] = sc
    F = {(): (0., [])}
    for r in range(1, d + 1):
        for W in itertools.combinations(range(d), r):
            opt = None
            for j in W:
                Rr = tuple(x for x in W if x != j); sc = F[Rr][0] + best[(j, Rr)][0]
                if opt is None or sc > opt[0]: opt = (sc, F[Rr][1] + [(j, best[(j, Rr)][1])])
            F[W] = opt
    sc, fam = F[tuple(range(d))]; A = np.zeros((d, d), bool)
    for j, pa in fam: A[list(pa), j] = True
    return A, sc

def multinomial_bic(C, levels=None, max_parents=4, sink=None):
    """Discrete BIC with conditional probability tables (states treated as nominal), maximised
    exactly. Rows with a missing state (coded -1) are dropped. Returns the CPDAG."""
    C = np.asarray(C).astype(int); C = C[(C >= 0).all(1)]; n, d = C.shape
    lv = (C.max(0) + 1) if levels is None else np.asarray(levels)
    logn = np.log(n)
    def local(j, pa):
        if len(pa) > max_parents: return -np.inf
        if pa:
            cfg = np.zeros(n, np.int64)
            for k in pa: cfg = cfg * lv[k] + C[:, k]
            q = int(np.prod([lv[k] for k in pa]))
        else:
            cfg = np.zeros(n, np.int64); q = 1
        N = np.bincount(cfg * lv[j] + C[:, j], minlength=q * lv[j]).reshape(q, lv[j]).astype(float)
        Nk = N.sum(1, keepdims=True); m = N > 0
        ll = np.sum(N[m] * np.log(N[m] / np.broadcast_to(Nk, N.shape)[m]))
        return ll - .5 * logn * (lv[j] - 1) * q
    al = _allowed(d, sink); A, _ = _exact_generic(d, local, al)
    return cpdag(A, None if sink is None else al)

# ------------------------------------------------------------------ comparison on the CPDAG scale
def pdag_metrics(Dh, Uh, Atrue, allowed=None):
    """SHD between partially directed graphs, and skeleton TPR, FDR, F1 (as tools.cpdag_metrics).
    With `allowed`, the true graph is represented by its restricted class."""
    Dt, Ut = cpdag(Atrue, allowed); d = len(Atrue); shd = 0
    for i in range(d):
        for j in range(i + 1, d):
            if (Dh[i, j], Dh[j, i], Uh[i, j]) != (Dt[i, j], Dt[j, i], Ut[i, j]): shd += 1
    sk_h = Dh | Dh.T | Uh; sk_t = skeleton(Atrue); iu = np.triu_indices(d, 1)
    tp = np.sum(sk_h[iu] & sk_t[iu]); fp = np.sum(sk_h[iu] & ~sk_t[iu]); fn = np.sum(~sk_h[iu] & sk_t[iu])
    return dict(SHD=int(shd), TPR=float(tp / max(1, tp + fn)), FDR=float(fp / max(1, tp + fp)), F1=float(2 * tp / max(1, 2 * tp + fp + fn)))

def pdag_compare(D1, U1, D2, U2):
    """SHD between two partially directed graphs."""
    d = len(D1)
    return int(sum((D1[i, j], D1[j, i], U1[i, j]) != (D2[i, j], D2[j, i], U2[i, j]) for i in range(d) for j in range(i + 1, d)))

def target_neighbours(D, U, t):
    """Parents (directed into t), children, and undirected neighbours of node t."""
    return dict(parents=[int(i) for i in np.flatnonzero(D[:, t])], children=[int(i) for i in np.flatnonzero(D[t])],
                undirected=[int(i) for i in np.flatnonzero(U[t])])
