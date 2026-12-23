"""Simulation studies of Section 5. run_design(DESIGN, OUTDIR, REPS) writes OUTDIR/sim_DESIGN.json.
DESIGN in {main, fixed, broad, nonid, algo, cover, injury}. The design 'injury' is built from the
application (OUTDIR/injury_results.json and the data file), so the application must be run first."""
import sys, json, os, itertools, numpy as np
from multiprocessing import Pool
from .tools import *
from .model import OSEM
from .search_ils import ils, bic_total
from .core import fit_gaussian, oce, regularize
from .baselines import pc_pearson, pc_rank, multinomial_bic, pdag_metrics

Q = 4; NMAP = 1000

def levels(maps): return [len(c) + 1 for c in maps]

def naive_structure(C, n):
    S = regularize(np.corrcoef(C, rowvar=False)); A, _ = ils(S, n, 1., ~np.eye(C.shape[1], dtype=bool)); return A

def cont_structure(X, n):
    S = regularize(np.corrcoef(X, rowvar=False)); A, _ = ils(S, n, 1., ~np.eye(X.shape[1], dtype=bool)); return A

def truth_oce(D, maps, hs, s, t):
    return oce(D['B'], D['omega'], latent_cuts(maps, hs), s, t)

def one_main(args):
    rep, n, scen, fixed = args
    D = design_main(); hs = ['identity'] * 6 if scen == 'identity' else ['exp'] * 6
    rng = np.random.default_rng(2026 + 1000 * (scen != 'identity') + 10 * n + rep)
    X = measure(sample(D['B'], D['omega'], NMAP + n, rng), hs); Xm, Xa = X[:NMAP], X[NMAP:]
    At = D['B'].T != 0; s, t = D['source'], D['target']; out = []
    fixcuts = None
    if fixed:  # source and outcome mapped by quartiles in every scheme: one estimand
        fixcuts = {j: np.quantile(Xm[:, j], [.25, .5, .75]) for j in (s, t)}
    for scheme in ('cart', 'quantile', 'width'):
        maps = fit_maps(Xm, Q, scheme, response=t, fixed=fixcuts); C = encode(Xa, maps)
        m = OSEM(seed=rep).fit(C, levels(maps)); tru = truth_oce(D, maps, hs, s, t)
        est = m.effect(s, t); S = oce_set(m, s, t)
        r = dict(rep=rep, n=n, scen=scen, fixed=fixed, scheme=scheme, **cpdag_metrics(m.A, At),
                 anc=bool(ancestor(m.A, s, t)), est=est.tolist(), truth=tru.tolist(), set_size=len(S),
                 set_min=S[:, 3].min().item(), set_max=S[:, 3].max().item(), iters=len(m.trace), conv=bool(m.converged),
                 cuts_source=maps[s].tolist())
        out.append(r)
    if not fixed:
        maps = fit_maps(Xm, Q, 'quantile', response=t); C = encode(Xa, maps)
        out.append(dict(rep=rep, n=n, scen=scen, fixed=fixed, scheme='codes', **cpdag_metrics(naive_structure(C, n), At)))
        out.append(dict(rep=rep, n=n, scen=scen, fixed=fixed, scheme='continuous', **cpdag_metrics(cont_structure(Xa, n), At)))
        out += baseline_records(Xa, Xm, t, At, dict(rep=rep, n=n, scen=scen, fixed=fixed))
    return out

def baseline_records(Xa, Xm, t, At, base):
    """Existing algorithms: PC (Pearson, rank) on the recorded values, multinomial BIC on the CART states."""
    maps = fit_maps(Xm, Q, 'cart', response=t); C = encode(Xa, maps)
    return [dict(**base, scheme='pc', **pdag_metrics(*pc_pearson(Xa), At)), dict(**base, scheme='rankpc', **pdag_metrics(*pc_rank(Xa), At)),
            dict(**base, scheme='mult', **pdag_metrics(*multinomial_bic(C, levels(maps)), At))]

def one_broad(args):
    rep, n = args; rng = np.random.default_rng(5000 + 10 * n + rep); p = 10
    D = design_random(p, rng); At = D['B'].T != 0
    pairs = [(i, j) for i in range(p) for j in range(p) if i != j and ancestor(At, i, j)]
    s, t = pairs[rng.integers(len(pairs))]
    X = sample(D['B'], D['omega'], NMAP + n, rng); Xm, Xa = X[:NMAP], X[NMAP:]; hs = ['identity'] * p; out = []
    for scheme in ('cart', 'quantile', 'width'):
        maps = fit_maps(Xm, Q, scheme, response=t); C = encode(Xa, maps)
        m = OSEM(seed=rep, restarts=4, kicks=15).fit(C, levels(maps)); tru = truth_oce(D, maps, hs, s, t)
        S = oce_set(m, s, t)
        inset = bool(np.any(np.max(np.abs(S - tru), axis=1) < 0.05)) if len(S) else False
        out.append(dict(rep=rep, n=n, scheme=scheme, edges=int(At.sum()), **cpdag_metrics(m.A, At), est=m.effect(s, t).tolist(),
                        truth=tru.tolist(), set_size=len(S), truth_near_set=inset))
    maps = fit_maps(Xm, Q, 'quantile', response=t); C = encode(Xa, maps)
    out.append(dict(rep=rep, n=n, scheme='codes', edges=int(At.sum()), **cpdag_metrics(naive_structure(C, n), At)))
    out.append(dict(rep=rep, n=n, scheme='continuous', edges=int(At.sum()), **cpdag_metrics(cont_structure(Xa, n), At)))
    out += baseline_records(Xa, Xm, t, At, dict(rep=rep, n=n, edges=int(At.sum())))
    return out

def one_nonid(rep, n=2000):
    D = design_nonid(); rng = np.random.default_rng(7000 + rep); hs = ['identity'] * 3
    X = sample(D['B'], D['omega'], NMAP + n, rng); maps = fit_maps(X[:NMAP], Q, 'quantile'); C = encode(X[NMAP:], maps)
    m = OSEM(seed=rep).fit(C, levels(maps)); S = oce_set(m, 1, 2)
    cuts = latent_cuts(maps, hs)
    # the two structural readings: M1 U->V (effect 0), M2 V->U (effect through U)
    B1, v1 = D['B'], D['omega']; A2 = np.zeros((3, 3), bool); A2[1, 0] = True; A2[0, 2] = True
    B2, v2, _ = fit_gaussian(sem_cov(B1, v1), A2)
    return [dict(rep=rep, n=n, A=m.A.astype(int).tolist(), est=m.effect(1, 2).tolist(), set=S.tolist(),
                 truth_M1=oce(B1, v1, cuts, 1, 2).tolist(), truth_M2=oce(B2, v2, cuts, 1, 2).tolist())]

def exact_max(S, N, lam=1.):
    """Exact BIC maximiser over all DAGs by dynamic programming over subsets."""
    d = len(S); others = range(d)
    def local(j, pa):
        r = S[j, j]
        if pa: pa = list(pa); r -= S[j, pa] @ np.linalg.solve(S[np.ix_(pa, pa)], S[pa, j])
        return -N * .5 * np.log(max(r, 1e-8)) - lam * .5 * np.log(N) * len(pa)
    best = {}  # best[(j, U)] = (score, parents) with parents subset of U
    for j in range(d):
        rest = [k for k in range(d) if k != j]
        for r in range(len(rest) + 1):
            for U in itertools.combinations(rest, r):
                sc = (local(j, U), U)
                for k in U:
                    sub = tuple(x for x in U if x != k); b = best[(j, sub)]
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

def one_algo(rep, n=2000):
    D = design_main(); rng = np.random.default_rng(9000 + rep); At = D['B'].T != 0
    X = sample(D['B'], D['omega'], NMAP + n, rng); maps = fit_maps(X[:NMAP], Q, 'cart', response=4); C = encode(X[NMAP:], maps)
    base = OSEM(seed=rep).fit(C, levels(maps))
    Aex, sex = exact_max(base.Se, n); sc_alg = bic_total(base.A, base.Se, n)
    def same(A1, A2):
        D1, U1 = cpdag(A1); D2, U2 = cpdag(A2); return bool(np.array_equal(D1, D2) and np.array_equal(U1, U2))
    seeds = [OSEM(seed=100 + k).fit(C, levels(maps)) for k in range(4)]
    longer = OSEM(seed=rep, R=100, burn=50, max_em=30, min_em=15).fit(C, levels(maps))
    hc = OSEM(seed=rep, restarts=0, kicks=0).fit(C, levels(maps))  # plain hill climbing as in the original code
    return [dict(rep=rep, n=n, exact_equal=same(base.A, Aex), score_gap=float(sex - sc_alg),
                 seeds_equal=int(sum(same(base.A, m.A) for m in seeds)), longer_equal=same(base.A, longer.A),
                 hc_equal=same(hc.A, base.A), hc_shd=cpdag_metrics(hc.A, At)['SHD'], base_shd=cpdag_metrics(base.A, At)['SHD'],
                 iters=len(base.trace), trace=base.trace, est=base.effect(2, 4).tolist(), est_long=longer.effect(2, 4).tolist())]

def refit_fixed(C, lv, A, seed, R=20, burn=10, iters=5):
    """EM with the graph A held fixed (no structure search)."""
    from scipy.special import ndtr, ndtri
    C = np.asarray(C).astype(int); n, d = C.shape; rng = np.random.default_rng(seed); cuts = []; Y = np.empty((n, d))
    for j, q in enumerate(lv):
        cnt = np.bincount(C[:, j], minlength=q) + .5; prob = np.cumsum(cnt) / cnt.sum()
        cuts.append(np.r_[-np.inf, ndtri(prob[:-1]), np.inf]); prev = np.r_[0, prob[:-1]]; Y[:, j] = ndtri((prev[C[:, j]] + prob[C[:, j]]) / 2)
    S = regularize(np.cov(Y, rowvar=False))
    for it in range(iters):
        P = np.linalg.inv(S); acc = np.zeros((d, d))
        for draw in range(burn + R):
            for j in range(d):
                mean = Y[:, j] - Y @ P[:, j] / P[j, j]; sd = 1 / np.sqrt(P[j, j]); c = cuts[j]
                lo = ndtr((c[C[:, j]] - mean) / sd); hi = ndtr((c[C[:, j] + 1] - mean) / sd)
                Y[:, j] = mean + sd * ndtri(np.clip(lo + (hi - lo) * rng.random(n), 1e-14, 1 - 1e-14))
            if draw >= burn: acc += Y.T @ Y
        B, v, S = fit_gaussian(regularize(acc / (n * R)), A)
    return B, v, cuts

def one_cover(args):
    rep, n = args; B_BOOT = int(os.environ.get('COVER_B', 100))
    D = design_main(); rng = np.random.default_rng(13000 + 10 * n + rep); At = D['B'].T != 0; s, t = 2, 4
    X = sample(D['B'], D['omega'], NMAP + n, rng); maps = fit_maps(X[:NMAP], Q, 'cart', response=t); lv = levels(maps)
    C = encode(X[NMAP:], maps); tru = truth_oce(D, maps, ['identity'] * 6, s, t)
    m = OSEM(seed=rep).fit(C, lv); est = m.effect(s, t)
    boot = {'O': [], 'F': [], 'S': []}; anc = 0
    for b in range(B_BOOT):
        idx = rng.integers(0, n, n); Cb = C[idx]
        for ver, A in (('O', At), ('F', m.A)):
            Bb, vb, cb = refit_fixed(Cb, lv, A, seed=b); boot[ver].append(oce(Bb, vb, cb, s, t).tolist())
        mb = OSEM(seed=b).fit(Cb, lv); boot['S'].append(mb.effect(s, t).tolist()); anc += ancestor(mb.A, s, t)
    return [dict(rep=rep, n=n, est=est.tolist(), truth=tru.tolist(), shd=cpdag_metrics(m.A, At)['SHD'], boot=boot, pibar=anc / B_BOOT)]

# ---------------------------------------------------------------- design built from the application
_INJ = {}

def _init_worker(G):
    """Pool initializer: stores the design in this module of the worker (works with 'fork' and 'spawn')."""
    _INJ.update(G)

def injury_design(results_dir, data_path):
    """Truths of the design 'injury': the latent Gaussian DAGs fitted in Section 6 (unrestricted and
    restricted), with the empirical marginal distributions of the analysis rows as measurement maps,
    X_j = h_j(Y_j), h_j(y) = empirical quantile function of variable j evaluated at Phi(y)."""
    import json
    from . import injury as I
    res = json.load(open(os.path.join(results_dir, 'injury_results.json')))
    d = I.load_data(data_path); _, da = I.split_athletes(d)
    marg = [np.sort(da[v].dropna().values.astype(float)) for v in I.VARS]
    truths = {}
    for key, k in (('free', 'main'), ('restricted', 'restricted')):
        L = res[k]['latent']; B = np.array(L['B']); om = np.array(L['omega']); B, om = standardise(B, om)
        truths[key] = dict(B=B, omega=om)
    return dict(truths=truths, marg=marg, t=I.VARS.index(I.OUTCOME), sources=[I.VARS.index(s) for s in I.SOURCES])

def _quantile_map(y, xs):
    """h(y) = xs_(ceil(m Phi(y))): nondecreasing step function with the empirical distribution of xs."""
    from scipy.special import ndtr
    m = len(xs); k = np.clip(np.ceil(m * ndtr(y)).astype(int) - 1, 0, m - 1); return xs[k]

def _latent_cut(c, xs):
    """h(y) >= c  iff  y > Phi^{-1}(#{xs < c} / m)."""
    from scipy.special import ndtri
    return ndtri(np.clip(np.searchsorted(xs, c, side='left') / len(xs), 1e-12, 1 - 1e-12))

def one_injury(args):
    """Scenario 'free': truth = unrestricted fit, every method searches all DAGs.
    Scenario 'restricted': truth = fit with the injury category as a sink, and every method uses
    this background knowledge. Metrics are computed on the corresponding (restricted) classes."""
    from .baselines import gaussian_bic
    rep, n, tr = args; T = _INJ['truths'][tr]; marg = _INJ['marg']; t = _INJ['t']; p = len(marg)
    rng = np.random.default_rng(15000 + 100 * (tr == 'restricted') + 10 * (n // 1000) + rep); At = T['B'].T != 0
    Y = sample(T['B'], T['omega'], NMAP_INJ + n, rng); X = np.column_stack([_quantile_map(Y[:, j], marg[j]) for j in range(p)])
    Xm, Xa = X[:NMAP_INJ], X[NMAP_INJ:]; out = []; base = dict(rep=rep, n=n, truth=tr)
    sink = t if tr == 'restricted' else None
    al = None
    if sink is not None: al = ~np.eye(p, dtype=bool); al[t, :] = False
    Dt, Ut = cpdag(At, al)
    def nbhd(D, U):   # neighbourhood of the injury category identical to the truth
        return bool(np.array_equal(D[:, t], Dt[:, t]) and np.array_equal(D[t], Dt[t]) and np.array_equal(U[t], Ut[t]))
    for scheme in ('cart', 'quantile'):
        maps = fit_maps(Xm, Q, scheme, response=t); C = encode(Xa, maps); lv = levels(maps)
        m = OSEM(seed=rep, exact=True, allowed=al).fit(C, lv); D, U = cpdag(m.A, al)
        cuts = [np.r_[-np.inf, [_latent_cut(c, marg[j]) for c in maps[j]], np.inf] for j in range(p)]
        err = [float(np.max(np.abs(m.effect(s, t) - oce(T['B'], T['omega'], cuts, s, t)))) for s in _INJ['sources']]
        S = [oce_set(m, s, t, al) for s in _INJ['sources']]
        tru = [oce(T['B'], T['omega'], cuts, s, t) for s in _INJ['sources']]
        inset = [bool(np.any(np.max(np.abs(Sk - tk), axis=1) < .05)) for Sk, tk in zip(S, tru)]
        out.append(dict(**base, scheme=scheme, **pdag_metrics(D, U, At, al), nbhd=nbhd(D, U), err=float(np.mean(err)), err_max=float(np.max(err)),
                        err_by_source=err, in_set=inset, set_size=[len(Sk) for Sk in S]))
    Xcode = encode(Xa, fit_maps(Xm, Q, 'cart', response=t)).astype(float)
    for scheme, (D, U) in (('pc', pc_pearson(Xa, sink=sink)), ('rankpc', pc_rank(Xa, sink=sink)),
                           ('continuous', gaussian_bic(Xa, sink=sink)), ('codes', gaussian_bic(Xcode, sink=sink))):
        out.append(dict(**base, scheme=scheme, **pdag_metrics(D, U, At, al), nbhd=nbhd(D, U)))
    maps = fit_maps(Xm, Q, 'cart', response=t); D, U = multinomial_bic(encode(Xa, maps), levels(maps), sink=sink)
    out.append(dict(**base, scheme='mult', **pdag_metrics(D, U, At, al), nbhd=nbhd(D, U)))
    return out

NMAP_INJ = 4000

DEFAULT_REPS = dict(main=50, fixed=50, nonid=30, algo=30, broad=30, cover=30, injury=30)

def jobs(design, reps):
    return {'main': (one_main, [(r, n, sc, False) for sc in ('identity', 'exp') for n in (500, 2000) for r in range(reps)]),
            'fixed': (one_main, [(r, n, sc, True) for sc in ('identity', 'exp') for n in (500, 2000) for r in range(reps)]),
            'broad': (one_broad, [(r, n) for n in (500, 2000) for r in range(reps)]),
            'nonid': (one_nonid, list(range(reps))),
            'algo': (one_algo, list(range(reps))),
            'injury': (one_injury, [(r, n, tr) for tr in ('free', 'restricted') for n in (2000, 5000, 11470) for r in range(reps)]),
            'cover': (one_cover, [(r, n) for n in (500, 2000) for r in range(reps)])}[design]

def run_design(design, outdir, reps=None, nproc=2, cover_B=100, data_path=None):
    """Runs one simulation design in parallel and writes outdir/sim_{design}.json.
    The design 'injury' needs data_path and outdir/injury_results.json (run the application first)."""
    os.makedirs(outdir, exist_ok=True); os.environ['COVER_B'] = str(cover_B)
    f, args = jobs(design, DEFAULT_REPS[design] if reps is None else reps)
    G = injury_design(outdir, data_path) if design == 'injury' else {}; _INJ.update(G)
    if nproc > 1:   # the initializer passes the design to every worker (also with the 'spawn' start method)
        with Pool(nproc, initializer=_init_worker, initargs=(G,)) as pool: res = pool.map(f, args, chunksize=1)
    else:
        res = [f(a) for a in args]
    res = [x for r in res for x in r]
    json.dump(res, open(os.path.join(outdir, f'sim_{design}.json'), 'w'))
    return res
