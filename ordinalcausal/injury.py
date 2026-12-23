"""Application of Section 6: multimodal sports injury data (Kaggle, Bhegam et al. 2025).
Each recorded session is one row, and rows are treated as independent draws of one vector.
Ordinal states: CART interval maps (response = injury category) fitted on a separate mapping sample
(all rows of 40 randomly chosen athletes). Structure: ordinal structural EM over all DAGs;
effects: OCE sets over the Markov equivalence class; comparison with existing algorithms."""
import json, os, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import norm
from sklearn.tree import DecisionTreeRegressor
from .model import OSEM
from .tools import class_members, ancestor, vstructs
from .core import fit_gaussian, oce

# ---------------------------------------------------------------- variables
OUTCOME = 'injury_occurred'
WORKLOAD = ['training_intensity', 'training_duration', 'training_load', 'fatigue_index']
RECOVERY = ['sleep_quality', 'recovery_score', 'stress_level', 'heart_rate', 'hydration_level', 'body_temperature']
VARS = WORKLOAD + RECOVERY + [OUTCOME]
SHORT = dict(training_intensity='TI', training_duration='TD', training_load='TL', fatigue_index='FI', sleep_quality='SQ',
             recovery_score='RS', stress_level='SL', heart_rate='HR', hydration_level='HY', body_temperature='BT', injury_occurred='INJ',
             muscle_activity='MA', joint_angles='JA', gait_speed='GS', cadence='CA', step_count='SC', jump_height='JH',
             ground_reaction_force='GRF', range_of_motion='ROM', ambient_temperature='AT', humidity='HU', altitude='AL')
BIOMECH = ['muscle_activity', 'joint_angles', 'gait_speed', 'cadence', 'step_count', 'jump_height', 'ground_reaction_force', 'range_of_motion']
ENVIRON = ['ambient_temperature', 'humidity', 'altitude']
SOURCES = ['training_load', 'fatigue_index', 'recovery_score', 'sleep_quality']
Q = 4; N_MAP_ATHLETES = 40; SPLIT_SEED = 2026

def outcome_sink(vars_):
    """Search space of the sensitivity analysis 'outcome without children': every arrow is allowed
    except arrows out of the injury category."""
    d = len(vars_); A = ~np.eye(d, dtype=bool); A[vars_.index(OUTCOME), :] = False
    return A

# ---------------------------------------------------------------- data
def load_data(path):
    d = pd.read_csv(path)
    return d.sort_values(['athlete_id', 'session_id']).reset_index(drop=True)

def split_athletes(d, n_map=N_MAP_ATHLETES, seed=SPLIT_SEED):
    ids = np.sort(d.athlete_id.unique()); perm = np.random.default_rng(seed).permutation(ids)
    mp = set(perm[:n_map].tolist())
    return d[d.athlete_id.isin(mp)].reset_index(drop=True), d[~d.athlete_id.isin(mp)].reset_index(drop=True)

def diagnostics(d):
    """Descriptive checks reported in Section 6.1 and Appendix E."""
    num = [c for c in d.select_dtypes('number').columns if c not in ('athlete_id', 'session_id')]
    out = dict(n_rows=int(len(d)), n_athletes=int(d.athlete_id.nunique()),
               sessions_per_athlete=[int(d.groupby('athlete_id').size().min()), int(d.groupby('athlete_id').size().max())])
    out['missing'] = {c: float(d[c].isna().mean()) for c in num if d[c].isna().any()}
    out['complete_rows'] = float(d[VARS].notna().all(1).mean())
    out['within_sd_ratio'] = {c: float(d.groupby('athlete_id')[c].std().mean() / d[c].std()) for c in num}
    out['class_freq'] = {int(k): float(v) for k, v in d[OUTCOME].value_counts(normalize=True).sort_index().items()}
    out['at_bounds'] = {c: float(max((d[c] == d[c].min()).mean(), (d[c] == d[c].max()).mean())) for c in num if c not in (OUTCOME, 'playing_surface', 'age')}
    # normal scores, lag correlations of consecutive sessions within athletes (estimate of Gamma(l)_jj)
    z = d[num].rank(pct=True).apply(lambda s: norm.ppf((s * s.notna().sum() - .5) / s.notna().sum()))
    lag = {}
    for L in (1, 2, 3):
        same = (d.athlete_id.values[L:] == d.athlete_id.values[:-L])
        lag[L] = {c: float(pd.Series(z[c].values[L:][same]).corr(pd.Series(z[c].values[:-L][same]))) for c in VARS}
    out['lag_corr'] = lag
    # cross-lag correlations of the analysed variables (max absolute, lag 1)
    same = d.athlete_id.values[1:] == d.athlete_id.values[:-1]; Z1 = z[VARS].values[1:][same]; Z0 = z[VARS].values[:-1][same]
    M = pd.DataFrame(np.c_[Z1, Z0]).corr().values[:len(VARS), len(VARS):]
    out['max_abs_lag1_any'] = float(np.nanmax(np.abs(M)))
    sp = d[VARS + BIOMECH + ENVIRON].corr(method='spearman')
    out['max_abs_cross_block'] = float(sp.loc[VARS, BIOMECH + ENVIRON].abs().values.max())
    out['max_abs_biomech_injury'] = float(sp.loc[OUTCOME, BIOMECH + ENVIRON].abs().max())
    out['spearman'] = sp.round(4).to_dict()
    return out

# ---------------------------------------------------------------- maps
def fit_maps(dm, vars_, scheme='cart', q=Q):
    """Interval maps fitted on the mapping athletes. CART: regression tree of the injury
    category on the variable (at most q leaves, at least 2% of rows per leaf); the outcome is not mapped."""
    maps = {}
    for v in vars_:
        if v == OUTCOME: maps[v] = np.array([.5, 1.5]); continue
        ok = dm[v].notna().values; x = dm[v].values[ok]; y = dm[OUTCOME].values[ok]
        if scheme == 'cart':
            t = DecisionTreeRegressor(max_leaf_nodes=q, min_samples_leaf=max(5, len(x) // 50), random_state=0).fit(x[:, None], y)
            c = np.sort(t.tree_.threshold[t.tree_.children_left != -1])
        else:
            c = np.quantile(x, np.arange(1, q) / q)
        maps[v] = np.unique(c)
    return maps

def encode(d, maps, vars_):
    C = np.full((len(d), len(vars_)), -1, int)
    for j, v in enumerate(vars_):
        x = d[v].values; ok = ~np.isnan(x)
        C[ok, j] = np.searchsorted(maps[v], x[ok], side='right')
    return C

def levels(maps, vars_): return [len(maps[v]) + 1 for v in vars_]

def heldout_r2(maps, da):
    """Proportion of the variance of the injury category in the analysis rows that is explained
    by the four states of each variable (between-state variance / total variance)."""
    out = {}
    for v in maps:
        if v == OUTCOME: continue
        ok = da[v].notna(); s = np.searchsorted(maps[v], da[v][ok], side='right'); y = da[OUTCOME][ok].values
        mu = pd.Series(y).groupby(s).transform('mean').values
        out[v] = float(1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2))
    return out

# ---------------------------------------------------------------- fit and effects
R_DRAWS = 100; BURN = 20   # Gibbs sweeps per E-step in the application (Section 6)

def fit(C, lv, allowed, seed=0):
    """OSEM with the exact M-step (dynamic programming over subsets) for p <= 14 variables,
    and iterated local search otherwise."""
    exact = C.shape[1] <= 14
    return OSEM(seed=seed, allowed=allowed, exact=exact, R=R_DRAWS, burn=BURN).fit(C, lv)

def oce_sets(m, vars_, allowed, sources=SOURCES, target=OUTCOME):
    """For each source: OCE(.;1->Q) in every distinct parent set of the source within the class."""
    members = class_members(m.A, allowed); t = vars_.index(target); out = {}
    for sname in sources:
        s = vars_.index(sname); seen = {}
        for G in members:
            key = tuple(int(i) for i in np.flatnonzero(G[:, s]))
            if key in seen: seen[key]['members'] += 1; continue
            Bm, vm, _ = fit_gaussian(m.Sigma, G)
            seen[key] = dict(parents=[SHORT[vars_[i]] for i in key], oce=oce(Bm, vm, m.cuts, s, t).tolist(),
                             ancestor=bool(ancestor(G, s, t)), members=1)
        out[sname] = sorted(seen.values(), key=lambda e: e['parents'])
    return out, len(members)

def set_key(e): return 'pa={' + ','.join(e['parents']) + '}'

def association(C, vars_, sources=SOURCES, target=OUTCOME):
    """Label comparison (operation (i) of Section 4.1): P(INJ=k | top category) - P(INJ=k | bottom category)."""
    t = vars_.index(target); out = {}
    for sname in sources:
        s = vars_.index(sname); ok = (C[:, s] >= 0); top = C[:, s].max()
        p1 = np.bincount(C[ok & (C[:, s] == top), t], minlength=3); p0 = np.bincount(C[ok & (C[:, s] == 0), t], minlength=3)
        out[sname] = (p1 / p1.sum() - p0 / p0.sum()).tolist()
    return out

def describe_fit(m, vars_, allowed):
    members = class_members(m.A, allowed); D = np.all(members, axis=0); Adj = m.A | m.A.T
    U = Adj & ~D & ~D.T; t = vars_.index(OUTCOME)
    return dict(edges=[[SHORT[vars_[i]], SHORT[vars_[j]]] for i, j in np.argwhere(m.A)], n_edges=int(m.A.sum()),
                undirected=[[SHORT[vars_[i]], SHORT[vars_[j]]] for i, j in np.argwhere(np.triu(U))],
                injury_parents=[SHORT[vars_[i]] for i in np.flatnonzero(m.A[:, t])], class_size=len(members),
                iterations=len(m.trace), converged=bool(m.converged),
                Se=np.round(m.Se, 4).tolist(), cuts=[c[1:-1].tolist() for c in m.cuts])

# ---------------------------------------------------------------- bootstrap
_G = {}
def _init_worker(G):
    """Pool initializer: stores the data in this module of the worker (works with 'fork' and 'spawn')."""
    _G.update(G)

def _boot_one(b):
    C, groups, lv, allowed, vars_, kind = _G['C'], _G['groups'], _G['lv'], _G['allowed'], _G['vars'], _G['kind']
    rng = np.random.default_rng(10_000 + b)
    if kind == 'athlete':
        pick = rng.integers(0, len(groups), len(groups)); idx = np.concatenate([groups[i] for i in pick])
    else:
        idx = rng.integers(0, len(C), len(C))
    m = fit(C[idx], lv, allowed, seed=b); sets, size = oce_sets(m, vars_, allowed)
    t = vars_.index(OUTCOME)
    return dict(adj=(m.A | m.A.T).astype(int).tolist(), size=size, sets={k: {set_key(e): e['oce'] for e in v} for k, v in sets.items()},
                rep_anc={s: bool(ancestor(m.A, vars_.index(s), t)) for s in SOURCES},
                rep={s: m.effect(vars_.index(s), t).tolist() for s in SOURCES}, inj_parents_rep=[int(i) for i in np.flatnonzero(m.A[:, t])])

def bootstrap(C, athlete_ids, lv, allowed, vars_, B=200, nproc=2, kind='row'):
    """kind='row': resample rows (independent rows); kind='athlete': resample athletes with all their rows (check)."""
    groups = [np.flatnonzero(athlete_ids == a) for a in np.unique(athlete_ids)]
    G = dict(C=C, groups=groups, lv=lv, allowed=allowed, vars=vars_, kind=kind); _G.update(G)
    if nproc > 1:   # the initializer passes the data to every worker (also with the 'spawn' start method of Windows/macOS)
        with Pool(nproc, initializer=_init_worker, initargs=(G,)) as pool: res = pool.map(_boot_one, range(B), chunksize=1)
    else:
        res = [_boot_one(b) for b in range(B)]
    return res

def summarise_boot(res, vars_):
    out = dict(B=len(res), adjacency_freq=np.mean([r['adj'] for r in res], 0).round(4).tolist(),
               class_size_median=float(np.median([r['size'] for r in res])))
    t = vars_.index(OUTCOME)
    out['injury_adjacent_freq'] = {SHORT[v]: float(np.mean([r['adj'][vars_.index(v)][t] for r in res])) for v in vars_ if v != OUTCOME}
    for s in SOURCES:
        keys = sorted({k for r in res for k in r['sets'][s]}); el = {}
        for k in keys:
            v = np.array([r['sets'][s][k] for r in res if k in r['sets'][s]])
            el[k] = dict(freq=len(v) / len(res), lo=np.quantile(v, .025, 0).tolist(), hi=np.quantile(v, .975, 0).tolist(),
                         mean=v.mean(0).tolist(), zero_share=float(np.mean(np.all(np.abs(v) < 1e-12, 1))))
        rep = np.array([r['rep'][s] for r in res])
        out[s] = dict(elements=el, set_size=dict(pd.Series([len(r['sets'][s]) for r in res]).value_counts(normalize=True).sort_index().items()),
                      rep_ancestor_freq=float(np.mean([r['rep_anc'][s] for r in res])),
                      rep_lo=np.quantile(rep, .025, 0).tolist(), rep_hi=np.quantile(rep, .975, 0).tolist())
        out[s]['set_size'] = {str(int(k)): float(v) for k, v in out[s]['set_size'].items()}
    return out

# ---------------------------------------------------------------- full analysis
def analyse(da, maps, vars_, allowed, seed=0):
    C = encode(da, maps, vars_); lv = levels(maps, vars_); m = fit(C, lv, allowed, seed)
    sets, size = oce_sets(m, vars_, allowed)
    return m, C, lv, dict(n=int(len(C)), fit=describe_fit(m, vars_, allowed), sets=sets,
                          rep={s: m.effect(vars_.index(s), vars_.index(OUTCOME)).tolist() for s in SOURCES})

def comparison(da, maps, vars_, m, alpha=.01):
    """Existing algorithms on the analysis rows (Section 6.3): PC with Pearson and with rank
    correlations and Gaussian BIC on the recorded values; Gaussian BIC on the integer codes and
    multinomial BIC on the ordinal states. Each CPDAG is compared with the OSEM CPDAG."""
    from .baselines import pc_pearson, pc_rank, gaussian_bic, multinomial_bic, pdag_compare
    from .tools import cpdag
    X = da[vars_].values.astype(float); C = encode(da, maps, vars_); Cn = np.where(C < 0, np.nan, C).astype(float)
    t = vars_.index(OUTCOME); D0, U0 = cpdag(m.A); out = {}
    fits = {'OSEM, CART': (D0, U0), 'PC, Pearson': pc_pearson(X, alpha), 'PC, rank': pc_rank(X, alpha),
            'Gaussian BIC, values': gaussian_bic(X), 'Gaussian BIC, codes': gaussian_bic(Cn),
            'Multinomial BIC, states': multinomial_bic(C, levels(maps, vars_))}
    for k, (D, U) in fits.items():
        out[k] = dict(edges=int((D | D.T | U).sum() // 2), directed=int(D.sum()), undirected=int(U.sum() // 2),
                      injury_parents=[SHORT[vars_[i]] for i in np.flatnonzero(D[:, t])],
                      injury_children=[SHORT[vars_[i]] for i in np.flatnonzero(D[t])],
                      injury_undirected=[SHORT[vars_[i]] for i in np.flatnonzero(U[t])],
                      shd_to_osem=pdag_compare(D, U, D0, U0))
    return out

def run_application(data_path, outdir, B=200, nproc=2, extended=True, verbose=True):
    """Runs every analysis of Section 6 and Appendix E; writes outdir/injury_results.json."""
    os.makedirs(outdir, exist_ok=True); say = print if verbose else (lambda *a: None)
    d = load_data(data_path); dm, da = split_athletes(d); res = dict(diagnostics=diagnostics(d))
    res['split'] = dict(map_athletes=int(dm.athlete_id.nunique()), map_rows=int(len(dm)), analysis_athletes=int(da.athlete_id.nunique()), analysis_rows=int(len(da)))
    allowed = None                                   # search over all DAGs
    maps = fit_maps(dm, VARS, 'cart'); res['maps'] = {SHORT[k]: v.tolist() for k, v in maps.items()}
    res['map_r2'] = {SHORT[k]: v for k, v in heldout_r2(maps, da).items()}
    C = encode(da, maps, VARS); res['category_freq'] = {SHORT[v]: (np.bincount(C[C[:, j] >= 0, j], minlength=levels(maps, VARS)[j]) / (C[:, j] >= 0).sum()).tolist() for j, v in enumerate(VARS)}
    say('main fit'); m, C, lv, main = analyse(da, maps, VARS, allowed); res['main'] = main
    res['main']['latent'] = dict(A=m.A.astype(int).tolist(), B=m.B.tolist(), omega=np.asarray(m.v).tolist(), cuts=[c[1:-1].tolist() for c in m.cuts])
    res['association'] = association(C, VARS)
    t = VARS.index(OUTCOME); Se = m.Se
    res['main']['partial_given_parents'] = {}
    for s in SOURCES:   # latent partial correlation of source and injury given the other injury parents
        j = VARS.index(s); others = [i for i in np.flatnonzero(m.A[:, t]) if i != j]
        idx = [j, t] + others; P = np.linalg.inv(Se[np.ix_(idx, idx)])
        res['main']['partial_given_parents'][s] = float(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))
    say('comparison with existing algorithms'); res['comparison'] = comparison(da, maps, VARS, m)
    say('restricted analysis: injury category without children'); sink = outcome_sink(VARS)
    mr, _, _, restr = analyse(da, maps, VARS, sink); res['restricted'] = restr
    res['restricted']['latent'] = dict(A=mr.A.astype(int).tolist(), B=mr.B.tolist(), omega=np.asarray(mr.v).tolist(), cuts=[c[1:-1].tolist() for c in mr.cuts])
    res['restricted']['partial_given_parents'] = {}
    for s in SOURCES:
        j = VARS.index(s); others = [i for i in np.flatnonzero(mr.A[:, t]) if i != j]
        idx = [j, t] + others; P = np.linalg.inv(mr.Se[np.ix_(idx, idx)])
        res['restricted']['partial_given_parents'][s] = float(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))
    say('bootstrap over rows'); res['bootstrap'] = summarise_boot(bootstrap(C, da.athlete_id.values, lv, allowed, VARS, B, nproc, 'row'), VARS)
    say('bootstrap over rows, restricted'); res['restricted_bootstrap'] = summarise_boot(bootstrap(C, da.athlete_id.values, lv, sink, VARS, B, nproc, 'row'), VARS)
    say('bootstrap over athletes, restricted (check)'); res['restricted_bootstrap_athlete'] = summarise_boot(bootstrap(C, da.athlete_id.values, lv, sink, VARS, B, nproc, 'athlete'), VARS)
    say('sensitivity'); sens = {}
    sens['quantile_maps'] = analyse(da, fit_maps(dm, VARS, 'quantile'), VARS, allowed)[3]
    sens['complete_cases'] = analyse(da[da[VARS].notna().all(1)].reset_index(drop=True), maps, VARS, allowed)[3]
    sens['restricted_quantile_maps'] = analyse(da, fit_maps(dm, VARS, 'quantile'), VARS, sink)[3]
    sens['restricted_complete_cases'] = analyse(da[da[VARS].notna().all(1)].reset_index(drop=True), maps, VARS, sink)[3]
    sens['restricted_seeds'] = [analyse(da, maps, VARS, sink, seed=sd)[3] for sd in (1, 2, 3, 4)]
    sens['seeds'] = [analyse(da, maps, VARS, allowed, seed=sd)[3] for sd in (1, 2, 3, 4)]
    cls0 = {G.tobytes() for G in class_members(m.A, allowed)}
    sens['seeds_same_class'] = [{G.tobytes() for G in class_members(fit(C, lv, allowed, sd).A, allowed)} == cls0 for sd in (1, 2, 3, 4)]
    # search check: exact M-step versus iterated local search on the final E-step matrix of the main fit
    from .search_ils import ils, exact_search, bic_total
    full = ~np.eye(len(VARS), dtype=bool)
    Ae, se = exact_search(m.Se, len(C), 1., full); Ai, si = ils(m.Se, len(C), 1., full, None, 4, 15, seed=0)
    mi = OSEM(seed=0, allowed=None, exact=False, R=R_DRAWS, burn=BURN).fit(C, lv)
    Ar, sr = exact_search(m.Se, len(C), 1., sink)
    sens['search_check'] = dict(exact_score=float(se), ils_score=float(si), exact_edges=int(Ae.sum()), ils_edges=int(Ai.sum()),
                                restricted_exact_score=float(sr), restricted_exact_edges=int(Ar.sum()),
                                ils_osem_edges=int(mi.A.sum()), ils_osem_score_on_own_Se=float(bic_total(mi.A, mi.Se, len(C))),
                                exact_score_on_ils_Se=float(exact_search(mi.Se, len(C), 1., full)[1]))
    if extended:
        vx = WORKLOAD + RECOVERY + BIOMECH + ENVIRON + [OUTCOME]; mx = fit_maps(dm, vx, 'cart')
        Cx = encode(da, mx, vx); mxf = fit(Cx, levels(mx, vx), outcome_sink(vx), 0); tx = vx.index(OUTCOME)
        sens['extended'] = dict(p=len(vx), restricted=True, n_edges=int(mxf.A.sum()), injury_parents=[SHORT[vx[i]] for i in np.flatnonzero(mxf.A[:, tx])],
                                injury_adjacent=[SHORT[vx[i]] for i in np.flatnonzero((mxf.A | mxf.A.T)[:, tx])],
                                cross_block_edges=int(sum(1 for i, j in np.argwhere(mxf.A) if (vx[i] in BIOMECH + ENVIRON) != (vx[j] in BIOMECH + ENVIRON))),
                                rep={s: mxf.effect(vx.index(s), tx).tolist() for s in SOURCES})
    res['sensitivity'] = sens
    json.dump(res, open(os.path.join(outdir, 'injury_results.json'), 'w'), indent=1)
    return res
