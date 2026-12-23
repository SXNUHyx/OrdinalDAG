"""Figures of the paper: fig_oce (Section 4.1), fig_model (Section 2), fig_design (Section 5)
and fig_injury (Section 6). Each function writes one PDF."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from scipy.stats import norm
from scipy.integrate import quad
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'mathtext.fontset': 'cm'})
R = 0.42

def node(ax, x, y, txt, fc='white', r=R, fs=7.5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec='#333', lw=1, zorder=3))
    ax.text(x, y, txt, ha='center', va='center', fontsize=fs, zorder=4)

def arrow(ax, p, q, color='#2b4c6f', ls='-', rad=0., lw=1.1, head=True, shrink=15, r=None):
    if r is not None:  # cut the segment at the circle boundaries (data units)
        p, q = np.array(p, float), np.array(q, float); u = (q - p) / np.linalg.norm(q - p); p, q = p + r * u, q - r * u; shrink = 0
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>' if head else '-', mutation_scale=10, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=shrink, shrinkB=shrink, zorder=2))


def fig_oce(out='fig_oce.pdf'):
    """Two-node toy model of Eq. (toy): gamma = 0.6, quartile thresholds; returns P and OCE(.;1->4)."""
    plt.rcParams.update({'font.size': 8.5})
    gamma=0.6; s=np.sqrt(1-gamma**2)                      # Var(W_v)=Var(W_o)=1
    a=norm.ppf([0.25,0.5,0.75]); cs=np.r_[-np.inf,a,np.inf]; co=cs.copy()
    def probs(q):
        lo,hi=cs[q],cs[q+1]; m=norm.cdf(hi)-norm.cdf(lo)
        return np.array([quad(lambda y:(norm.cdf((co[k+1]-gamma*y)/s)-norm.cdf((co[k]-gamma*y)/s))*norm.pdf(y)/m,lo,hi)[0] for k in range(4)])
    P=np.array([probs(q) for q in range(4)]); OCE=P[3]-P[0]
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.55),gridspec_kw=dict(width_ratios=[1.05,1.0,0.85]))
    ax=axs[0]; y=np.linspace(-3.2,3.2,600); cols=['#d4e3f2','#9cc0e3','#5b93c9','#24527a']
    for q in range(4):
        lo,hi=cs[q],cs[q+1]; m=norm.cdf(hi)-norm.cdf(lo); msk=(y>=lo)&(y<hi)
        ax.fill_between(y[msk],0,norm.pdf(y[msk])/m,color=cols[q],lw=0)
        xm=np.clip((max(lo,-3)+min(hi,3))/2,-2.6,2.6)
        ax.text(xm,norm.pdf(np.clip(xm,-3,3))/m+0.12,r'$g_{%d}$'%(q+1),ha='center',fontsize=8.5)
    ax.plot(y,norm.pdf(y),color='k',lw=1)
    for v in a: ax.axvline(v,color='#666',lw=0.7,ls=':')
    ax.set_xlabel(r'latent source $W_v$'); ax.set_ylabel('density'); ax.set_ylim(0,2.4); ax.set_xlim(-3.2,3.2)
    ax.set_title(r'(a) $g_q$ on $I_{v,q}$',fontsize=9); ax.spines[['top','right']].set_visible(False)
    ax=axs[1]; bottom=np.zeros(4); oc=['#f1e4d0','#e3b98a','#c98545','#8a4e1c']
    for k in range(4):
        ax.bar(np.arange(1,5),P[:,k],bottom=bottom,color=oc[k],edgecolor='white',lw=0.6,width=0.58,label=r'$k=%d$'%(k+1))
        #for q in range(4):
         #   if P[q,k]>=0.07: ax.text(q+1,bottom[q]+P[q,k]/2,'%.3f'%P[q,k],ha='center',va='center',fontsize=6.3,color='k' if k<2 else 'white')
          #  else: ax.text(q+1.31,bottom[q]+P[q,k]/2,'%.3f'%P[q,k],ha='left',va='center',fontsize=5.6)
        bottom+=P[:,k]
    ax.set_xlim(0.5,4.95); ax.set_xticks(range(1,5)); ax.set_xlabel(r'intervention level $q$'); ax.set_ylabel(r'$P\{W_o\in I_{o,k}\mid do(W_v\sim g_q)\}$',fontsize=8)
    ax.set_title(r'(b) $\gamma_{vo}=0.6$, $s_{o\mid v}=0.8$',fontsize=9); ax.set_ylim(0,1)
    ax.legend(fontsize=6.5,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.22),ncol=4,handlelength=1,columnspacing=0.8)
    ax.spines[['top','right']].set_visible(False)
    ax=axs[2]; c=['#b4472b' if v<0 else '#2f6f9f' for v in OCE]
    ax.bar(np.arange(1,5),OCE,color=c,width=0.6); ax.axhline(0,color='k',lw=0.7)
    for k,v in enumerate(OCE): ax.text(k+1,v+(0.03 if v>0 else -0.03),'%.3f'%v,ha='center',va='bottom' if v>0 else 'top',fontsize=6.8)
    ax.set_xticks(range(1,5)); ax.set_xlabel(r'outcome category $k$'); ax.set_ylabel(r'$\mathrm{OCE}_{vo}(k;1\to4)$',fontsize=8)
    ax.set_ylim(-0.65,0.65); ax.set_title(r'(c) sum $=%.3f$'%abs(OCE.sum()),fontsize=9); ax.spines[['top','right']].set_visible(False)
    plt.tight_layout(pad=0.3,w_pad=0.6); fig.savefig(out); plt.close(fig)

    plt.rcParams.update({'font.size': 9})
    return P, OCE

def fig_design(out='fig_design.pdf'):
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={'width_ratios': [1.55, 1]})
    ax = axs[0]; ax.set_xlim(-0.4, 6.4); ax.set_ylim(-0.8, 2.6); ax.axis('off')
    P = {'Z1': (0.3, 2.0), 'Z2': (0.3, 0.0), 'V': (1.8, 1.0), 'M': (3.2, 0.0), 'O': (4.6, 1.0), 'W': (6.0, 1.0)}
    for k, (x, y) in P.items():
        node(ax, x, y, '$' + k.replace('1', '_1').replace('2', '_2') + '$', fc='#e3eef9' if k in ('V', 'O') else 'white', r=0.36, fs=8.5)
    E = [('Z1', 'V', .408, 0), ('Z2', 'V', .408, 0), ('V', 'M', .592, 0), ('M', 'O', .419, 0), ('V', 'O', .248, 0), ('Z1', 'O', .270, -0.18), ('O', 'W', .664, 0)]
    for a, b, w, rad in E:
        arrow(ax, P[a], P[b], rad=rad, shrink=13)
        xm = (P[a][0] + P[b][0]) / 2; ym = (P[a][1] + P[b][1]) / 2
        off = {('Z1', 'O'): (0, .42), ('V', 'O'): (0, .13), ('Z1', 'V'): (.1, .12), ('Z2', 'V'): (.1, -.12), ('V', 'M'): (-.12, -.1), ('M', 'O'): (.14, -.1), ('O', 'W'): (0, .13)}[(a, b)]
        ax.text(xm + off[0], ym + off[1], f'{w:.2f}', fontsize=7, ha='center', va='center', color='#2b4c6f')
    ax.set_title('(a) Design of Section 5.1: source $V$, outcome $O$', fontsize=8.5)
    ax = axs[1]; ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.8, 2.6); ax.axis('off')
    for x0, M, uv in ((0.0, '$M_1$', True), (2.2, '$M_2$', False)):
        PU, PV, PO = (x0 + 0.4, 1.9), (x0 + 0.4, 0.1), (x0 + 1.6, 1.0)
        node(ax, *PU, '$U$', r=0.3); node(ax, *PV, '$V$', fc='#e3eef9', r=0.3); node(ax, *PO, '$O$', fc='#e3eef9', r=0.3)
        arrow(ax, PU, PV, shrink=11) if uv else arrow(ax, PV, PU, shrink=11)
        arrow(ax, PU, PO, shrink=11)
        ax.text(x0 + 1.0, -0.55, M + (': effect $0$' if uv else ': effect $\\neq0$'), ha='center', fontsize=7.5)
    ax.set_title('(b) Example 1: two readings', fontsize=8.5)
    plt.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)

def fig_model(out='fig_model.pdf'):
    """Schematic of the model for one row: (a) latent Gaussian DAG, monotone measurements and interval maps;
    (b) a nondecreasing measurement function h_j, cutpoints c_{j,q} and the implied latent thresholds tau_{j,q}."""
    from scipy.stats import norm
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axs[0]; ax.set_xlim(-0.4, 4.4); ax.set_ylim(-2.75, 2.45); ax.axis('off'); ax.set_aspect('equal')
    P = {1: (0.4, 1.35), 2: (1.6, 1.35), 3: (2.8, 1.35), 4: (4.0, 1.35)}; rr = 0.27
    for k, (x, y) in P.items(): node(ax, x, y, r'$W_%d$' % k, fs=8, r=rr)
    for a, b, rad in ((1, 2, 0), (2, 3, 0), (3, 4, 0), (1, 3, -.45), (2, 4, -.45)):
        p, q = np.array(P[a], float), np.array(P[b], float)
        ang = np.arctan2(*(q - p)[::-1]) + (np.pi / 2 if rad else 0) * np.sign(rad) * -1 * .55
        u0 = np.array([np.cos(ang), np.sin(ang)]); u1 = np.array([-np.cos(-ang + np.pi), np.sin(-ang + np.pi)]) if rad else -u0
        ax.add_patch(FancyArrowPatch(p + rr * u0, q + rr * (u1 if rad else -u0), arrowstyle='-|>', mutation_scale=9, color='#2b4c6f', lw=0.9,
                                     shrinkA=0, shrinkB=0, connectionstyle='arc3,rad=%s' % rad, zorder=2))
    ax.text(2.2, 2.25, r'latent Gaussian DAG $G^\star$ (Definition 2)', ha='center', fontsize=7.5, color='#44546a')
    for k, (x, y) in P.items():
        ax.add_patch(Rectangle((x - 0.36, -0.55), 0.72, 0.42, fc='#fafafa', ec='#333', lw=0.8)); ax.text(x, -0.34, r'$X_%d$' % k, ha='center', va='center', fontsize=8)
        ax.add_patch(FancyBboxPatch((x - 0.36, -1.95), 0.72, 0.42, boxstyle='round,pad=0.01,rounding_size=0.06', fc='white', ec='#333', lw=0.8, ls=(0, (2, 1.5))))
        ax.text(x, -1.74, r'$X^*_%d$' % k, ha='center', va='center', fontsize=8)
        ax.add_patch(FancyArrowPatch((x, y - rr), (x, -0.13), arrowstyle='-|>', mutation_scale=8, color='#666', lw=0.9))
        ax.add_patch(FancyArrowPatch((x, -0.55), (x, -1.53), arrowstyle='-|>', mutation_scale=8, color='#a0522d', lw=0.9))
    ax.text(0.45, 0.45, r'$h_j$ nondecreasing', fontsize=6.8, color='#666')
    ax.text(0.45, -1.08, r'interval map $\varphi_j$', fontsize=6.8, color='#a0522d')
    ax.text(2.0, -2.45, 'rows: i.i.d. copies of $(X_1,\\ldots,X_p)$;\ncutpoints from an independent mapping sample', ha='center', va='top', fontsize=6.4, color='#555')
    ax.set_title('(a) One row', fontsize=8.5)
    ax = axs[1]; y = np.linspace(-3, 3, 600)
    def h(y): return np.where(y < -1.2, -1.2, np.where(y < 0.4, y, np.where(y < 1.1, 0.4 + 0.15 * (y - 0.4) + 0.6, 1.105 + 0.6 * (y - 1.1))))
    hy = h(y); ax.plot(y, hy, color='#2b4c6f', lw=1.4)
    cuts = [-0.6, 0.2, 1.3]
    for q, c in enumerate(cuts, 1):
        tau = y[np.argmax(hy >= c)]
        ax.axhline(c, color='#a0522d', lw=0.7, ls='--'); ax.text(-2.95, c + 0.06, r'$c_{j,%d}$' % q, fontsize=7, color='#a0522d')
        ax.plot([tau, tau], [-1.6, c], color='#555', lw=0.7, ls=':'); ax.text(tau, -1.85, r'$\tau_{j,%d}$' % q, fontsize=7, ha='center', color='#333')
    ax.plot(y, -1.6 + 0.9 * norm.pdf(y) / norm.pdf(0) * 0.35, color='#999', lw=0.8)
    ax.set_xlabel(r'latent $y$', fontsize=7.5); ax.set_ylabel(r'$h_j(y)$', fontsize=7.5); ax.set_ylim(-2.0, 2.6); ax.set_xlim(-3, 3)
    ax.tick_params(labelsize=6.5); ax.spines[['top', 'right']].set_visible(False)
    ax.text(-2.3, -1.05, 'floor', fontsize=6.3, color='#555'); ax.text(0.5, 0.55, 'jump', fontsize=6.3, color='#555')
    ax.set_title(r'(b) Cutpoints $c$ and thresholds $\tau$', fontsize=8.5)
    plt.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)

def _draw_class(ax, fit, title):
    pos = {'TI': (0, 3.1), 'TD': (0, 1.95), 'TL': (0.75, 2.55), 'FI': (0.25, 0.3), 'SQ': (1.65, 3.3), 'RS': (1.65, 2.05), 'SL': (1.65, 0.9), 'HR': (1.65, -0.2),
           'HY': (2.9, 2.7), 'BT': (2.9, 0.45), 'INJ': (4.2, 1.5)}
    ax.set_xlim(-0.45, 4.6); ax.set_ylim(-0.6, 3.75); ax.axis('off'); r = 0.27
    und = {tuple(sorted(e)) for e in fit['undirected']}
    for a, b in fit['edges']:
        p, q = np.array(pos[a], float), np.array(pos[b], float); u = (q - p) / np.linalg.norm(q - p)
        undirected = tuple(sorted((a, b))) in und
        col = '#b03030' if 'INJ' in (a, b) else ('#999' if undirected else '#2b4c6f')
        ax.add_patch(FancyArrowPatch(p + r * u, q - (r + .02) * u, arrowstyle='-' if undirected else '-|>', mutation_scale=8, color=col,
                                     lw=1.0 if 'INJ' in (a, b) else 0.6, alpha=0.95, connectionstyle='arc3,rad=0.08' if 'INJ' in (a, b) else 'arc3,rad=0'))
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, fc='#e3eef9' if k == 'INJ' else ('#fdf1e0' if k in ('TL', 'FI', 'RS', 'SQ') else 'white'), ec='#333', lw=0.8, zorder=3))
        ax.text(x, y, k, ha='center', va='center', fontsize=6.4, zorder=4)
    ax.set_title(title % (fit['n_edges'], fit['class_size']), fontsize=8)

def fig_injury(res, out='fig_injury.pdf'):
    """(a) fitted class without restriction; (b) fitted class with the injury category as a sink;
    (c) OCE sets (injured category) of the restricted analysis with row-bootstrap percentile intervals."""
    from .injury import SHORT, SOURCES
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={'width_ratios': [1, 1, 0.95]})
    _draw_class(axs[0], res['main']['fit'], '(a) Unrestricted (%d edges, %d members)')
    _draw_class(axs[1], res['restricted']['fit'], '(b) Injury without children\n(%d edges, %d members)')
    axs[0].set_title(axs[0].get_title().replace(' (', '\n('), fontsize=8)
    ax = axs[2]; bt = res['restricted_bootstrap']; y0 = 0; ticks = []; labs = []
    for s in SOURCES:
        el = res['restricted']['sets'][s]
        for e in el:
            key = 'pa={' + ','.join(e['parents']) + '}'; v = e['oce'][-1]
            b = bt[s]['elements'].get(key)
            if b: ax.plot([b['lo'][-1], b['hi'][-1]], [y0, y0], color='#7aa6d6', lw=1.2)
            ax.plot([v], [y0], 'o', color='#2b4c6f', ms=3)
            y0 -= 1
        ticks.append(y0 + len(el) / 2 + 0.5); labs.append(SHORT[s] + ' (%d)' % len(el)); y0 -= 1.2
    ax.axvline(0, color='#333', lw=0.6); ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=7)
    ax.set_xlabel(r'$\mathrm{OCE}(\mathrm{injured};1\to4)$', fontsize=7.5); ax.tick_params(axis='x', labelsize=6.5)
    ax.set_title('(c) OCE sets in (b)', fontsize=8); ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)

def make_all(results_dir, outdir='.'):
    import os
    fig_oce(os.path.join(outdir, 'fig_oce.pdf'))
    fig_design(os.path.join(outdir, 'fig_design.pdf'))
    fig_model(os.path.join(outdir, 'fig_model.pdf'))
    res = json.load(open(os.path.join(results_dir, 'injury_results.json')))
    fig_injury(res, os.path.join(outdir, 'fig_injury.pdf'))

if __name__ == "__main__":
    make_all(results_dir="results", outdir="ordinalcausal")
