"""Independent-row ordinal causal analysis: data generation, interval maps,
OSEM fit with optional tiers, equivalence-class enumeration, OCE truth and sets.
Rows are independent draws of p variables (Luo et al. 2021 setting)."""
import itertools, numpy as np
from sklearn.tree import DecisionTreeRegressor
from .core import fit_gaussian, oce, acyclic, search

# ---------------------------------------------------------------- SEM
def sem_cov(B, omega):
    W = np.linalg.inv(np.eye(len(B)) - B)
    return W @ np.diag(omega) @ W.T

def standardise(B, omega):
    """Rescale a linear SEM (B[target,source]) to unit variances."""
    S = sem_cov(B, omega); s = np.sqrt(np.diag(S))
    return B * s[None, :] / s[:, None], omega / s**2

def sample(B, omega, n, rng):
    d = len(B); e = rng.normal(size=(n, d)) * np.sqrt(omega)
    return e @ np.linalg.inv(np.eye(d) - B).T

# monotone measurement maps X = h(Y)
H = {'identity': (lambda y: y, lambda x: x),
     'exp': (np.exp, np.log),
     'cube': (lambda y: y**3, np.cbrt)}

def measure(Y, hs):
    return np.column_stack([H[h][0](Y[:, j]) for j, h in enumerate(hs)])

# ---------------------------------------------------------------- designs
def design_main():
    """p=6: Z1, Z2 -> V (v-structure), V -> M -> O, V -> O, Z1 -> O, O -> W.
    Every edge is compelled, so the OCE of V on O is point identified."""
    names = ['Z1', 'Z2', 'V', 'M', 'O', 'W']; d = 6; B = np.zeros((d, d))
    Z1, Z2, V, M, O, W = range(6)
    B[V, Z1] = .5; B[V, Z2] = .5; B[M, V] = .6; B[O, M] = .5; B[O, V] = .3; B[O, Z1] = .4; B[W, O] = .6
    B, om = standardise(B, np.ones(d))
    return dict(names=names, B=B, omega=om, source=V, target=O, tiers=None)

def design_nonid(a=.6, r=.5, phi=0.):
    """Example 1: U, V, O complete; U->V (M1). The class also contains V->U (M2)."""
    names = ['U', 'V', 'O']; B = np.zeros((3, 3)); B[1, 0] = r; B[2, 0] = a; B[2, 1] = 0.
    om = np.array([1., 1 - r * r, 1.]); B, om = standardise(B, om)
    return dict(names=names, B=B, omega=om, source=1, target=2, tiers=None)

def design_random(p, rng, deg=2., wmin=.3, wmax=.8):
    order = rng.permutation(p); B = np.zeros((p, p)); prob = deg / (p - 1)
    for a in range(p):
        for b in range(a + 1, p):
            if rng.random() < prob:
                i, j = order[a], order[b]; B[j, i] = rng.choice([-1, 1]) * rng.uniform(wmin, wmax)
    B, om = standardise(B, np.ones(p))
    return dict(names=[f'X{j+1}' for j in range(p)], B=B, omega=om, source=None, target=None, tiers=None)

# ---------------------------------------------------------------- maps
def fit_maps(X, Q=4, scheme='cart', response=None, fixed=None):
    """One interval map per variable. CART: regression tree of the response on
    the variable; the response itself is mapped by its quantiles.
    fixed: dict j -> cutpoints that override the scheme (fixed estimand)."""
    p = X.shape[1]; maps = []
    for j in range(p):
        x = X[:, j]; u = np.unique(x)
        if fixed is not None and j in fixed: c = np.asarray(fixed[j])
        elif len(u) <= Q: c = (u[:-1] + u[1:]) / 2
        elif scheme == 'cart' and response is not None and j != response:
            t = DecisionTreeRegressor(max_leaf_nodes=Q, min_samples_leaf=max(5, len(x) // 50), random_state=0).fit(x[:, None], X[:, response])
            c = np.sort(t.tree_.threshold[t.tree_.children_left != -1])
        elif scheme == 'width': c = np.linspace(x.min(), x.max(), Q + 1)[1:-1]
        else: c = np.quantile(x, np.arange(1, Q) / Q)
        maps.append(np.unique(c))
    return maps

def encode(X, maps):
    return np.column_stack([np.searchsorted(maps[j], X[:, j], side='right') for j in range(X.shape[1])])

def latent_cuts(maps, hs):
    """Thresholds on the latent scale: alpha = h^{-1}(c)."""
    return [np.r_[-np.inf, H[h][1](np.asarray(c)), np.inf] for c, h in zip(maps, hs)]

# ---------------------------------------------------------------- graphs
def skeleton(A): return A | A.T

def vstructs(A):
    d = len(A); out = set()
    for k in range(d):
        pa = np.flatnonzero(A[:, k])
        for i, j in itertools.combinations(pa, 2):
            if not (A[i, j] or A[j, i]): out.add((min(i, j), max(i, j), k))
    return out

def _closure(D, U, allowed, adj):
    """Apply Meek's rules R1-R3 and the tier constraint to a partially directed graph.
    D[i, j]: i -> j; U symmetric: undirected. Returns (D, U) or None on a conflict."""
    D = D.copy(); U = U.copy(); d = len(D)
    while True:
        changed = False
        for i, j in zip(*np.nonzero(U)):
            if not U[i, j]: continue
            if not allowed[i, j]: orient = (j, i)          # tier forbids i -> j
            elif not allowed[j, i]: orient = (i, j)
            else:
                orient = None
                # R1: k -> i, i - j, k not adj j  =>  i -> j
                if np.any(D[:, i] & ~adj[:, j] & (np.arange(d) != j)): orient = (i, j)
                # R2: i -> k -> j, i - j  =>  i -> j
                elif np.any(D[i, :] & D[:, j]): orient = (i, j)
                else:
                    # R3: i - k1 -> j, i - k2 -> j, k1 not adj k2  =>  i -> j
                    ks = np.flatnonzero(U[i] & D[:, j])
                    if any(not adj[k1, k2] for x, k1 in enumerate(ks) for k2 in ks[x + 1:]): orient = (i, j)
            if orient is not None:
                a, b = orient; U[a, b] = U[b, a] = False; D[a, b] = True; changed = True
        if not changed: return D, U

def class_members(A, allowed=None, limit=200000):
    """All DAGs with the skeleton and v-structures of A that respect `allowed` (tiers):
    v-structures and tier orientations are fixed, Meek's rules propagate each choice,
    and every leaf is checked for acyclicity and for the v-structures of A."""
    d = len(A); allowed = np.ones((d, d), bool) if allowed is None else allowed
    adj = skeleton(A); vs = vstructs(A)
    D = np.zeros((d, d), bool)
    for i, j, k in vs: D[i, k] = D[j, k] = True
    U = adj & ~D & ~D.T
    out = []
    def rec(D, U):
        r = _closure(D, U, allowed, adj)
        if r is None: return
        D, U = r
        if np.any(D & ~allowed) or not acyclic(D): return
        for k in range(d):   # a new v-structure among already directed edges
            pa = np.flatnonzero(D[:, k])
            for x, i in enumerate(pa):
                for j in pa[x + 1:]:
                    if not adj[i, j] and (min(i, j), max(i, j), k) not in vs: return
        if not U.any():
            if vstructs(D) == vs: out.append(D)
            return
        i, j = [int(x) for x in np.argwhere(np.triu(U))[0]]
        for a, b in ((i, j), (j, i)):
            if len(out) >= limit: return
            D2 = D.copy(); U2 = U.copy(); U2[a, b] = U2[b, a] = False; D2[a, b] = True
            rec(D2, U2)
    rec(D, U)
    return out

def cpdag(A, allowed=None):
    M = class_members(A, allowed); D = np.all(M, axis=0)  # directed in every member
    U = skeleton(A) & ~D & ~D.T
    return D, U   # directed edges, undirected edges (symmetric)

def cpdag_metrics(Ahat, Atrue, allowed=None):
    Dh, Uh = cpdag(Ahat, allowed); Dt, Ut = cpdag(Atrue, allowed)
    d = len(Ahat); shd = 0
    for i in range(d):
        for j in range(i + 1, d):
            mh = (Dh[i, j], Dh[j, i], Uh[i, j]); mt = (Dt[i, j], Dt[j, i], Ut[i, j])
            if mh != mt: shd += 1
    sk_h = skeleton(Ahat); sk_t = skeleton(Atrue); iu = np.triu_indices(d, 1)
    tp = np.sum(sk_h[iu] & sk_t[iu]); fp = np.sum(sk_h[iu] & ~sk_t[iu]); fn = np.sum(~sk_h[iu] & sk_t[iu])
    return dict(SHD=int(shd), TPR=float(tp / max(1, tp + fn)), FDR=float(fp / max(1, tp + fp)), F1=float(2 * tp / max(1, 2 * tp + fp + fn)))

def ancestor(A, s, t):
    seen = {s}; todo = [s]
    while todo:
        i = todo.pop()
        for j in np.flatnonzero(A[i]):
            if j == t: return True
            if j not in seen: seen.add(j); todo.append(j)
    return False

# ---------------------------------------------------------------- effects
def oce_full(B, v, cuts, s, t, low=0, high=None):
    return oce(B, v, cuts, s, t, low, high)

def oce_set(model, s, t, allowed=None):
    """OCEs over the estimated equivalence class (least-squares parameters from Sigma)."""
    vals = []; pars = set()
    for G in class_members(model.A, allowed):
        key = tuple(np.flatnonzero(G[:, s]))
        if key in pars: continue
        pars.add(key); Bm, vm, _ = fit_gaussian(model.Sigma, G)
        vals.append(oce(Bm, vm, model.cuts, s, t))
    return np.asarray(vals)

