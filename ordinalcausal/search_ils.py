"""Score-based DAG search for the M-step: hill climbing (add, delete, reverse)
followed by iterated local search with random perturbations and restarts."""
import numpy as np
from .core import search, acyclic

def bic_total(A, S, N, lam=1.):
    s = 0.
    for j in range(len(S)):
        pa = np.flatnonzero(A[:, j]); r = S[j, j]
        if len(pa): r -= S[j, pa] @ np.linalg.solve(S[np.ix_(pa, pa)], S[pa, j])
        s += -N * .5 * np.log(max(r, 1e-8)) - lam * .5 * np.log(max(N, 2)) * len(pa)
    return s

def random_dag(allowed, rng, prob=.3):
    d = len(allowed); order = rng.permutation(d); A = np.zeros((d, d), bool)
    for a in range(d):
        for b in range(a + 1, d):
            i, j = order[a], order[b]
            if rng.random() < prob:
                if allowed[i, j]: A[i, j] = True
                elif allowed[j, i]: A[j, i] = True
    return A

def perturb(A, allowed, rng, k=3):
    A = A.copy(); d = len(A)
    for _ in range(k):
        i, j = rng.choice(d, 2, replace=False)
        if A[i, j]:
            A[i, j] = False
            if allowed[j, i] and rng.random() < .5:
                A[j, i] = True
                if not acyclic(A): A[j, i] = False
        elif not A[j, i] and allowed[i, j]:
            A[i, j] = True
            if not acyclic(A): A[i, j] = False
    return A

def ils(S, N, lam, allowed, start=None, restarts=5, kicks=20, seed=0):
    rng = np.random.default_rng(seed); d = len(S)
    starts = [np.zeros((d, d), bool) if start is None else start.copy()] + [random_dag(allowed, rng) for _ in range(restarts)]
    best = None; bestscore = -np.inf
    for A0 in starts:
        A, _, _ = search(S, N, lam, allowed, A0); sc = bic_total(A, S, N, lam)
        for _ in range(kicks):
            B, _, _ = search(S, N, lam, allowed, perturb(A, allowed, rng)); sb = bic_total(B, S, N, lam)
            if sb > sc + 1e-8: A, sc = B, sb
        if sc > bestscore + 1e-8: best, bestscore = A, sc
    return best, bestscore

def exact_search(S, N, lam=1., allowed=None):
    """Exact maximiser of the decomposable BIC score (Eq. mstep) over all DAGs whose edges are
    allowed (tiers), by dynamic programming over subsets (Silander and Myllymaki 2006).
    Feasible for up to about 15 variables."""
    import itertools
    d = len(S); allowed = ~np.eye(d, dtype=bool) if allowed is None else allowed
    def local(j, pa):
        r = S[j, j]
        if pa: pa = list(pa); r -= S[j, pa] @ np.linalg.solve(S[np.ix_(pa, pa)], S[pa, j])
        return -N * .5 * np.log(max(r, 1e-8)) - lam * .5 * np.log(max(N, 2)) * len(pa)
    best = {}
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
                R = tuple(x for x in W if x != j); sc = F[R][0] + best[(j, R)][0]
                if opt is None or sc > opt[0]: opt = (sc, F[R][1] + [(j, best[(j, R)][1])])
            F[W] = opt
    sc, fam = F[tuple(range(d))]; A = np.zeros((d, d), bool)
    for j, pa in fam: A[list(pa), j] = True
    return A, sc
