"""Tables of the paper, built from results/summary.json (simulations) and
results/injury_results.json (application). Each function returns pandas DataFrames
whose entries are the numbers printed in the paper."""
import json, os
import numpy as np, pandas as pd
from .injury import VARS, SHORT, SOURCES, OUTCOME

LAB = {'cart': 'OSEM, CART', 'quantile': 'OSEM, quantile', 'width': 'OSEM, width', 'codes': 'Gaussian BIC, codes', 'continuous': 'Gaussian BIC, values',
       'pc': 'PC, Pearson', 'rankpc': 'PC, rank', 'mult': 'Multinomial BIC, states'}
METHODS = ('cart', 'quantile', 'width', 'codes', 'continuous', 'pc', 'rankpc', 'mult')

def _rec(S, name, **kw):
    for r in S[name]:
        if all(r[k] == v for k, v in kw.items()): return r
    raise KeyError(kw)

def r(x, d):
    """Rounds half away from zero, as in the paper."""
    return float(np.sign(x) * np.floor(abs(x) * 10 ** d + .5 + 1e-9) / 10 ** d)

# ------------------------------------------------------------------ simulations
def table_main(S):
    rows = []
    for h in ('identity', 'exp'):
        for sc in METHODS:
            row = {'h': h, 'Method': LAB[sc]}
            for n in (500, 2000):
                x = _rec(S, 'main', scen=h, n=n, scheme=sc)
                row.update({f'SHD n={n}': r(x['SHD'], 2), f'Exact n={n}': r(x['exact'], 2), f'FDR n={n}': r(x['FDR'], 3),
                            f'Error n={n}': (r(x['err'], 3) if sc in ('cart', 'quantile', 'width') else None)})
            rows.append(row)
    return pd.DataFrame(rows)

def table_mainfull(S):
    rows = []
    for h in ('identity', 'exp'):
        for sc in ('cart', 'quantile', 'width'):
            row = {'h': h, 'Map': sc}
            for n in (500, 2000):
                x = _rec(S, 'main', scen=h, n=n, scheme=sc)
                row.update({f'TPR n={n}': r(x['TPR'], 3), f'Anc n={n}': r(x['anc'], 2), f'OCE4 n={n}': r(x['t4'], 3)})
            rows.append(row)
    return pd.DataFrame(rows)

def table_fixed(S):
    rows = []
    for h in ('identity', 'exp'):
        for sc in ('cart', 'quantile', 'width'):
            row = {'h': h, 'Map': sc}
            for n in (500, 2000):
                x = _rec(S, 'fixed', scen=h, n=n, scheme=sc)
                row.update({f'SHD n={n}': r(x['SHD'], 2), f'Exact n={n}': r(x['exact'], 2), f'Bias n={n}': r(x['bias4'], 3), f'RMSE n={n}': r(x['rmse4'], 3)})
            rows.append(row)
    return pd.DataFrame(rows)

def table_broad(S):
    rows = []
    for n in (500, 2000):
        for sc in METHODS:
            x = _rec(S, 'broad', n=n, scheme=sc)
            rows.append({'n': n, 'Method': LAB[sc], 'SHD': r(x['SHD'], 2), 'TPR': r(x['TPR'], 3), 'FDR': r(x['FDR'], 3), 'F1': r(x['F1'], 3),
                         '|Theta|': (r(x['setsize'], 2) if sc in ('cart', 'quantile', 'width') else None),
                         'In set': (r(x['insets'], 2) if sc in ('cart', 'quantile', 'width') else None)})
    return pd.DataFrame(rows)

def table_cover(S):
    rows = []
    for n in (500, 2000):
        for v in 'OFS':
            x = _rec(S, 'cover', n=n, ver=v)
            try: y1 = _rec(S, 'cover_by_correct', n=n, ver=v, shd0=True)
            except KeyError: y1 = dict(cov4=np.nan, k=0)          # no replication with a correct CPDAG
            try: y0 = _rec(S, 'cover_by_correct', n=n, ver=v, shd0=False)
            except KeyError: y0 = dict(cov4=np.nan, k=0)
            rows.append({'n': n, 'Version': v, 'Cov': r(x['cov'], 2), 'Cov4': r(x['cov4'], 2), 'Width4': r(x['width4'], 3),
                         'Cov4 correct': r(y1['cov4'], 2), 'Cov4 incorrect': r(y0['cov4'], 2), 'pibar': r(x['pibar'], 2), 'n correct': int(y1['k'])})
    return pd.DataFrame(rows)

INJ_METHODS = ('cart', 'quantile', 'continuous', 'codes', 'pc', 'rankpc', 'mult')

def table_injury_sim(S):
    """Design built from the injury data (Section 5.6)."""
    rows = []
    for tr in ('free', 'restricted'):
        for n in (2000, 5000, 11470):
            for sc in INJ_METHODS:
                x = _rec(S, 'injury', truth=tr, n=n, scheme=sc); osem = sc in ('cart', 'quantile')
                rows.append({'Truth': tr, 'n': n, 'Method': LAB[sc], 'SHD': r(x['SHD'], 2), 'TPR': r(x['TPR'], 3), 'FDR': r(x['FDR'], 3),
                             'Nbhd': r(x['nbhd'], 2), 'Error': (r(x['err'], 3) if osem else None), 'In set': (r(x['in_set'], 2) if osem else None)})
    return pd.DataFrame(rows)

def simulation_text(S):
    """Numbers quoted in the text of Section 5."""
    A, N = S['algo'], S['nonid']
    return {'algo: exact maximum attained (of 30)': r(30 * A['exact_equal'], 0), 'algo: max score gap': A['gap_max'],
            'algo: all 4 seeds equal (of 30)': r(30 * A['seeds_equal_all'], 0), 'algo: share of seed fits equal': r(A['seeds_equal_mean'], 2),
            'algo: longer chain equal': A['longer_equal'], 'algo: mean OCE change longer chain': r(A['oce_long_diff'], 3),
            'algo: true CPDAG (of 30)': r(30 - 30 * A['base_shd'], 0), 'algo: plain greedy equal (of 30)': r(30 * A['hc_equal'], 0),
            'algo: plain greedy mean SHD': r(A['hc_shd'], 1), 'nonid: M2 OCE': [r(v, 3) for v in N['truth_M2']],
            'nonid: two-member classes (of 30)': r(30 * N['size2'], 0), 'nonid: contains M1': N['contains_M1'], 'nonid: contains M2': N['contains_M2'],
            'nonid: nonzero element mean': [r(v, 3) for v in N['nonzero_mean']], 'nonid: max sd': r(max(N['nonzero_sd']), 3),
            'nonid: returned graph gives zero (of 30)': r(30 * N['rep_zero'], 0)}

# ------------------------------------------------------------------ application
def table_variables(res):
    D = res['diagnostics']; rows = []
    for v in VARS:
        lag = D['lag_corr']
        rows.append({'Variable': v, 'Short': SHORT[v], 'Missing': r(D['missing'].get(v, 0.), 3), 'Within-SD ratio': r(D['within_sd_ratio'][v], 3),
                     'Lag-1': r((lag['1'] if '1' in lag else lag[1])[v], 3),
                     'Cutpoints': ', '.join(f'{c:.2f}' for c in res['maps'][SHORT[v]]) if v != OUTCOME else '0/1/2',
                     'R2': (r(res['map_r2'][SHORT[v]], 3) if v != OUTCOME else None),
                     'Category freq': ', '.join(f'{p:.3f}' for p in res['category_freq'][SHORT[v]])})
    return pd.DataFrame(rows)

def table_comparison(res):
    """Existing algorithms on the analysis rows (Section 6.3)."""
    rows = []
    for k, x in res['comparison'].items():
        rows.append({'Method': k, 'Edges': x['edges'], 'Directed': x['directed'], 'Undirected': x['undirected'],
                     'Injury parents': ', '.join(x['injury_parents']) or '-', 'Injury children': ', '.join(x['injury_children']) or '-',
                     'Injury undirected': ', '.join(x['injury_undirected']) or '-', 'SHD to OSEM': x['shd_to_osem']})
    return pd.DataFrame(rows)

def table_oce_sets(res, analysis='restricted'):
    """Elements of the OCE sets with row-bootstrap and athlete-bootstrap frequencies and intervals (injured category)."""
    rows = []; A = res[analysis]
    bt = res['restricted_bootstrap' if analysis == 'restricted' else 'bootstrap']; ba = res.get('restricted_bootstrap_athlete') if analysis == 'restricted' else None
    for s in SOURCES:
        for e in A['sets'][s]:
            key = 'pa={' + ','.join(e['parents']) + '}'; b = bt[s]['elements'].get(key); c = ba[s]['elements'].get(key) if ba else None
            rows.append({'Source': SHORT[s], 'Parent set': '{' + ', '.join(e['parents']) + '}', 'Members': e['members'], 'Ancestor': e['ancestor'],
                         'OCE healthy': r(e['oce'][0], 3), 'OCE low risk': r(e['oce'][1], 3), 'OCE injured': r(e['oce'][2], 3),
                         'Boot freq': (r(b['freq'], 3) if b else 0.), 'Injured 2.5%': (r(b['lo'][2], 3) if b else None), 'Injured 97.5%': (r(b['hi'][2], 3) if b else None),
                         'Athlete 2.5%': (r(c['lo'][2], 3) if c else None), 'Athlete 97.5%': (r(c['hi'][2], 3) if c else None)})
    return pd.DataFrame(rows)

def table_oce_summary(res):
    """Per analysis and source: range of each OCE component over the set, association, row-bootstrap envelope."""
    rows = []
    for name, key, bkey in (('unrestricted', 'main', 'bootstrap'), ('restricted', 'restricted', 'restricted_bootstrap')):
        for s in SOURCES:
            V = np.array([e['oce'] for e in res[key]['sets'][s]]); a = res['association'][s]; bt = res[bkey][s]
            lo = min(el['lo'][2] for el in bt['elements'].values()); hi = max(el['hi'][2] for el in bt['elements'].values())
            rows.append({'Analysis': name, 'Source': SHORT[s], 'Elements': len(V), 'Healthy min': r(V[:, 0].min(), 3), 'Healthy max': r(V[:, 0].max(), 3),
                         'Injured min': r(V[:, 2].min(), 3), 'Injured max': r(V[:, 2].max(), 3), 'Assoc healthy': r(a[0], 3), 'Assoc injured': r(a[2], 3),
                         'Boot injured lo': r(lo, 3), 'Boot injured hi': r(hi, 3), 'Rep ancestor freq': r(bt['rep_ancestor_freq'], 3),
                         'Partial corr': r(res[key]['partial_given_parents'][s], 3)})
    return pd.DataFrame(rows)

def _rng(sets, s):
    V = np.array([e['oce'][2] for e in sets[s]]); return f"[{r(V.min(), 3):.3f}, {r(V.max(), 3):.3f}]" if len(V) > 1 else f"{r(V[0], 3):.3f}"

def table_sensitivity(res):
    rows = []
    def add(name, x):
        rows.append({'Analysis': name, 'n': x['n'], 'Edges': x['fit']['n_edges'], 'Injury parents': ', '.join(x['fit']['injury_parents']) or '-',
                     'Class size': x['fit']['class_size'], **{SHORT[s]: _rng(x['sets'], s) for s in SOURCES}})
    S = res['sensitivity']
    add('Unrestricted: main (CART)', res['main']); add('Unrestricted: quartile maps', S['quantile_maps']); add('Unrestricted: complete cases', S['complete_cases'])
    for k, x in enumerate(S['seeds']): add(f'Unrestricted: seed {k + 1}', x)
    add('Restricted: main (CART)', res['restricted']); add('Restricted: quartile maps', S['restricted_quantile_maps']); add('Restricted: complete cases', S['restricted_complete_cases'])
    for k, x in enumerate(S['restricted_seeds']): add(f'Restricted: seed {k + 1}', x)
    return pd.DataFrame(rows)

def load(results_dir):
    S = json.load(open(os.path.join(results_dir, 'summary.json')))
    A = json.load(open(os.path.join(results_dir, 'injury_results.json')))
    return S, A
