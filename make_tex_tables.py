"""Writes the LaTeX table bodies used in the paper from results/ (summary.json, injury_results.json).
Usage: python make_tex_tables.py RESULTS_DIR OUT_DIR"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ordinalcausal import tables as T

def f(x, d=3, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)): return '---'
    s = f'{x:.{d}f}'
    return f'${s}$' if (sign and x < 0) else s

def pset(p):
    p = p.strip('{}')
    return r'$\emptyset$' if not p else r'$\{' + ', '.join(r'\mathrm{%s}' % v.strip() for v in p.split(',')) + r'\}$'

ZH = {'OSEM, CART': 'OSEM，CART', 'OSEM, quantile': 'OSEM，分位数', 'OSEM, width': 'OSEM，等宽', 'Gaussian BIC, codes': '高斯 BIC，编码',
      'Gaussian BIC, values': '高斯 BIC，数值', 'PC, Pearson': 'PC，Pearson', 'PC, rank': 'PC，秩', 'Multinomial BIC, states': '多项 BIC，状态'}

def write(out, name, en, zh=None):
    open(os.path.join(out, f'_{name}.tex'), 'w').write(en)
    open(os.path.join(out, f'_{name}_zh.tex'), 'w').write(zh if zh is not None else en)

def main(R, out):
    S, A = T.load(R); os.makedirs(out, exist_ok=True)
    # Table main
    d = T.table_main(S); en = []; zh = []
    for h in ('identity', 'exp'):
        g = d[d.h == h]
        for k, (_, x) in enumerate(g.iterrows()):
            cells = []
            for n in (500, 2000):
                cells += [f(x[f'SHD n={n}'], 2), f(x[f'Exact n={n}'], 2), f(x[f'FDR n={n}']), f(x[f'Error n={n}'])]
            lab = h if k == 0 else ''
            en.append(f"{lab} & {x.Method} & " + ' & '.join(cells) + r'\\'); zh.append(f"{lab} & {ZH[x.Method]} & " + ' & '.join(cells) + r'\\')
        if h == 'identity': en.append(r'\midrule'); zh.append(r'\midrule')
    write(out, 'tabmain', '\n'.join(en), '\n'.join(zh))
    # Table broad
    d = T.table_broad(S); en = []; zh = []
    for n in (500, 2000):
        g = d[d.n == n]
        for k, (_, x) in enumerate(g.iterrows()):
            cells = [f(x.SHD, 2), f(x.TPR), f(x.FDR), f(x.F1), f(x['|Theta|'], 2), f(x['In set'], 2)]
            lab = str(n) if k == 0 else ''
            en.append(f"{lab} & {x.Method} & " + ' & '.join(cells) + r'\\'); zh.append(f"{lab} & {ZH[x.Method]} & " + ' & '.join(cells) + r'\\')
        if n == 500: en.append(r'\midrule'); zh.append(r'\midrule')
    write(out, 'tabbroad', '\n'.join(en), '\n'.join(zh))
    # Table injury simulation
    d = T.table_injury_sim(S); en = []; zh = []
    for tr in ('free', 'restricted'):
        for n in (2000, 5000, 11470):
            g = d[(d.Truth == tr) & (d.n == n)]
            for k, (_, x) in enumerate(g.iterrows()):
                cells = [f(x.SHD, 2), f(x.TPR), f(x.FDR), f(x.Nbhd, 2), f(x.Error), f(x['In set'], 2)]
                lab = f'{n:,}'.replace(',', '{,}') if k == 0 else ''
                en.append(f"{lab} & {x.Method} & " + ' & '.join(cells) + r'\\'); zh.append(f"{lab} & {ZH[x.Method]} & " + ' & '.join(cells) + r'\\')
            if not (tr == 'restricted' and n == 11470): en.append(r'\midrule'); zh.append(r'\midrule')
        if tr == 'free':
            en.append(r'\multicolumn{8}{l}{\emph{Truth: fit with the injury category without children; every method uses this restriction}}\\' + '\n\\midrule')
            zh.append(r'\multicolumn{8}{l}{\emph{真值：损伤类别无子节点的拟合；所有方法都使用这一约束}}\\' + '\n\\midrule')
    write(out, 'tabsiminj', '\n'.join(en), '\n'.join(zh))
    # Application: comparison
    d = T.table_comparison(A); en = []; zh = []
    for _, x in d.iterrows():
        cells = [str(x.Edges), str(x.Directed), str(x.Undirected), x['Injury parents'], x['Injury children'], x['Injury undirected'], str(x['SHD to OSEM'])]
        en.append(f"{x.Method} & " + ' & '.join(cells) + r'\\'); zh.append(f"{ZH[x.Method]} & " + ' & '.join(cells) + r'\\')
    write(out, 'tabcomp', '\n'.join(en), '\n'.join(zh))
    # Application: OCE summary
    d = T.table_oce_summary(A); en = []; zh = []
    for an in ('unrestricted', 'restricted'):
        g = d[d.Analysis == an]
        for _, x in g.iterrows():
            cells = [str(x.Elements), f(x['Healthy min']), f(x['Healthy max']), f(x['Injured min']), f(x['Injured max']), f(x['Assoc injured']),
                     f"$[{x['Boot injured lo']:.3f},{x['Boot injured hi']:.3f}]$", f(x['Rep ancestor freq'], 2)]
            en.append(f"{x.Source} & " + ' & '.join(cells) + r'\\'); zh.append(f"{x.Source} & " + ' & '.join(cells) + r'\\')
        if an == 'unrestricted':
            en.append(r'\midrule' + '\n' + r'\multicolumn{9}{l}{\emph{Injury category without children}}\\'); zh.append(r'\midrule' + '\n' + r'\multicolumn{9}{l}{\emph{损伤类别无子节点}}\\')
    en.insert(0, r'\multicolumn{9}{l}{\emph{Unrestricted search}}\\'); zh.insert(0, r'\multicolumn{9}{l}{\emph{不加约束的搜索}}\\')
    write(out, 'tabinj', '\n'.join(en), '\n'.join(zh))
    # Application: OCE sets (restricted)
    d = T.table_oce_sets(A); en = []
    for _, x in d.iterrows():
        iv = f"$[{x['Injured 2.5%']:.3f},{x['Injured 97.5%']:.3f}]$" if x['Injured 2.5%'] is not None and not np.isnan(x['Injured 2.5%']) else '---'
        ia = f"$[{x['Athlete 2.5%']:.3f},{x['Athlete 97.5%']:.3f}]$" if x['Athlete 2.5%'] is not None and not np.isnan(x['Athlete 2.5%']) else '---'
        en.append(f"{x.Source} & {pset(x['Parent set'])} & {x.Members} & {f(x['OCE healthy'])} & {f(x['OCE low risk'])} & {f(x['OCE injured'])} & {x['Boot freq']:.3f} & {iv} & {ia}" + r'\\')
    write(out, 'tabsets', '\n'.join(en))
    # Application: variables
    d = T.table_variables(A); en = []
    for _, x in d.iterrows():
        en.append(f"{x.Short} & {x.Missing:.3f} & {x['Within-SD ratio']:.3f} & {f(x['Lag-1'])} & {x.Cutpoints} & {f(x.R2) if x.R2 is not None and not np.isnan(x.R2) else '---'} & {x['Category freq']}" + r'\\')
    write(out, 'tabvars', '\n'.join(en))
    # Application: sensitivity
    d = T.table_sensitivity(A); en = []; zh = []
    ZHA = {'Unrestricted': '不加约束', 'Restricted': '约束', 'main (CART)': '主分析（CART）', 'quartile maps': '四分位映射', 'complete cases': '完整课次'}
    def zl(a):
        h, t = a.split(': '); t = ZHA.get(t, t.replace('seed', '种子')); return ZHA[h] + '：' + t
    def rng(v):
        return '$' + v + '$' if v.startswith('[') or v.startswith('-') else v
    for k, (_, x) in enumerate(d.iterrows()):
        cells = [str(x.n), str(x.Edges), x['Injury parents'], str(x['Class size'])] + [rng(x[s]) for s in ('TL', 'FI', 'RS', 'SQ')]
        en.append(f"{x.Analysis} & " + ' & '.join(cells) + r'\\'); zh.append(f"{zl(x.Analysis)} & " + ' & '.join(cells) + r'\\')
        if x.Analysis == 'Unrestricted: seed 4': en.append(r'\midrule'); zh.append(r'\midrule')
    write(out, 'tabsens', '\n'.join(en), '\n'.join(zh))
    print('tables written to', out)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
