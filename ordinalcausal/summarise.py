"""Summaries of the simulation results used in the paper (tables of Section 5 and Appendix D).
Usage: python summarise.py RESULTS_DIR  -> prints tables and writes RESULTS_DIR/summary.json"""
import os, json, numpy as np, pandas as pd
def summarise(D, verbose=False):
    """Summarises the simulation results in D and writes D/summary.json; returns the summary dict."""
    vprint = print if verbose else (lambda *a, **k: None)
    out = {}
    def load(name):
        f = os.path.join(D, f'sim_{name}.json')
        return pd.DataFrame(json.load(open(f))) if os.path.exists(f) else None

    def maxerr(r):
        return [np.max(np.abs(np.array(e) - np.array(t))) if isinstance(e, list) else np.nan for e, t in zip(r.est, r.truth)]

    for name in ('main', 'fixed'):
        r = load(name)
        if r is None: continue
        if 'est' in r:
            r['err'] = maxerr(r); r['t4'] = [t[3] if isinstance(t, list) else np.nan for t in r.truth]
            r['e4'] = [e[3] - t[3] if isinstance(e, list) else np.nan for e, t in zip(r.est, r.truth)]
        for c in ('anc', 'set_size'):
            if c in r: r[c] = pd.to_numeric(r[c], errors='coerce')
        g = r.groupby(['scen', 'n', 'scheme']).agg(SHD=('SHD', 'mean'), exact=('SHD', lambda s: (s == 0).mean()), TPR=('TPR', 'mean'),
                                                    FDR=('FDR', 'mean'), anc=('anc', 'mean'), t4=('t4', 'mean'), bias4=('e4', 'mean'),
                                                    rmse4=('e4', lambda s: np.sqrt(np.nanmean(s ** 2))), err=('err', 'mean'), setsize=('set_size', 'mean'))
        vprint('\n==', name); vprint(g.round(3).to_string()); out[name] = json.loads(g.round(6).reset_index().to_json(orient='records'))

    r = load('nonid')
    if r is not None:
        S = [np.array(s) for s in r.set]; m1 = np.array(r.truth_M1.iloc[0]); m2 = np.array(r.truth_M2.iloc[0])
        size = np.array([len(s) for s in S])
        cov1 = np.mean([np.any(np.max(np.abs(s - m1), 1) < .05) for s in S]); cov2 = np.mean([np.any(np.max(np.abs(s - m2), 1) < .05) for s in S])
        est = np.array(r.est.tolist()); rep_zero = np.mean(np.all(np.abs(est) < 1e-12, 1))
        nz = np.array([s[np.argmax(np.abs(s[:, 3]))] for s in S])
        o = dict(reps=len(r), set_size_mean=float(size.mean()), size2=float(np.mean(size == 2)), contains_M1=float(cov1), contains_M2=float(cov2),
                 truth_M1=m1.tolist(), truth_M2=m2.tolist(), rep_zero=float(rep_zero), nonzero_mean=nz.mean(0).tolist(), nonzero_sd=nz.std(0).tolist())
        vprint('\n== nonid', o); out['nonid'] = o

    r = load('algo')
    if r is not None:
        o = dict(reps=len(r), exact_equal=float(r.exact_equal.mean()), gap_max=float(r.score_gap.max()), gap_mean=float(r.score_gap.mean()),
                 seeds_equal_all=float((r.seeds_equal == 4).mean()), seeds_equal_mean=float(r.seeds_equal.mean() / 4), longer_equal=float(r.longer_equal.mean()),
                 hc_equal=float(r.hc_equal.mean()), hc_shd=float(r.hc_shd.mean()), base_shd=float(r.base_shd.mean()), iters=float(r.iters.mean()),
                 oce_long_diff=float(np.mean([np.max(np.abs(np.array(a) - np.array(b))) for a, b in zip(r.est, r.est_long)])))
        vprint('\n== algo', o); out['algo'] = o

    r = load('broad')
    if r is not None:
        if 'est' in r:
            r['err'] = maxerr(r)
        agg = dict(SHD=('SHD', 'mean'), TPR=('TPR', 'mean'), FDR=('FDR', 'mean'), F1=('F1', 'mean'), edges=('edges', 'mean'))
        g = r.groupby(['n', 'scheme']).agg(**agg)
        h = r[r.scheme.isin(['cart', 'quantile', 'width'])].groupby(['n', 'scheme']).agg(err=('err', 'mean'), setsize=('set_size', 'mean'), insets=('truth_near_set', 'mean'))
        g = g.join(h)
        vprint('\n== broad'); vprint(g.round(3).to_string()); out['broad'] = json.loads(g.round(6).reset_index().to_json(orient='records'))

    r = load('cover')
    if r is not None:
        rows = []
        for _, x in r.iterrows():
            tru = np.array(x.truth)
            for ver in ('O', 'F', 'S'):
                b = np.array(x.boot[ver]); lo, hi = np.quantile(b, .025, 0), np.quantile(b, .975, 0)
                rows.append(dict(n=x.n, ver=ver, cov=np.mean((lo <= tru) & (tru <= hi)), cov4=float(lo[3] <= tru[3] <= hi[3]), width4=hi[3] - lo[3],
                                 shd0=x.shd == 0, pibar=x.pibar))
        c = pd.DataFrame(rows)
        g = c.groupby(['n', 'ver']).agg(cov=('cov', 'mean'), cov4=('cov4', 'mean'), width4=('width4', 'mean'), pibar=('pibar', 'mean'), correct=('shd0', 'mean'))
        g2 = c.groupby(['n', 'ver', 'shd0']).agg(cov4=('cov4', 'mean'), k=('cov4', 'size'))
        vprint('\n== cover'); vprint(g.round(3).to_string()); vprint(g2.round(3).to_string())
        out['cover'] = json.loads(g.round(6).reset_index().to_json(orient='records'))
        out['cover_by_correct'] = json.loads(g2.round(6).reset_index().to_json(orient='records'))

    r = load('injury')
    if r is not None:
        r['nbhd'] = r.nbhd.astype(float)
        for c in ('err', 'err_max'):
            if c in r: r[c] = pd.to_numeric(r[c], errors='coerce')
        r['in_set_all'] = [float(np.all(x)) if isinstance(x, list) else np.nan for x in r.get('in_set', [np.nan] * len(r))]
        g = r.groupby(['truth', 'n', 'scheme']).agg(SHD=('SHD', 'mean'), exact=('SHD', lambda s: (s == 0).mean()), TPR=('TPR', 'mean'),
                                                     FDR=('FDR', 'mean'), F1=('F1', 'mean'), nbhd=('nbhd', 'mean'), err=('err', 'mean'),
                                                     in_set=('in_set_all', 'mean'), reps=('SHD', 'size'))
        vprint('\n== injury'); vprint(g.round(3).to_string()); out['injury'] = json.loads(g.round(6).reset_index().to_json(orient='records'))

    json.dump(out, open(os.path.join(D, 'summary.json'), 'w'), indent=1)

    return out
