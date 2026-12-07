"""Figures 1-5 and the extra tables of the TCSS paper.

usage: python make_figures.py --cohort-dir data/cohort_t75 --results results --out figures
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left',
                     'savefig.dpi': 400, 'savefig.bbox': 'tight'})
COL = {'Baseline': '#7f7f7f', 'Unawareness': '#E69F00', 'Raw ratings + unawareness': '#009E73',
       'Propensity-only': '#CC79A7', 'CF-only': '#56B4E9', 'CausalCounter-TID': '#0072B2'}
ORDER = list(COL)
LBL = {'Raw ratings + unawareness': 'Raw ratings, no DOB'}
SEEDS = [21, 42, 63, 84, 105]


def letter(ax, s, dx=-0.3):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')


def fig1(out):
    fig, ax = plt.subplots(figsize=(3.4, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')

    def box(x, y, w, h, txt, fc='#f2f2f2'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#555555', lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=7)

    def arr(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333'))
    box(22, 88, 56, 9, 'Player history, FIFA 15–18')
    box(2, 68, 42, 12, 'Policy A: 1 Jan cutoff\n(factual)', '#e8f1f8')
    box(56, 68, 42, 12, 'Policy B: 1 Jul cutoff\n(counterfactual)', '#fdf0dc')
    box(2, 47, 42, 12, 'Age-group percentiles\n+ relative age', '#e8f1f8')
    box(56, 47, 42, 12, 'Age-group percentiles\n+ relative age', '#fdf0dc')
    box(33, 30, 34, 9, 'Same LSTM')
    box(2, 4, 42, 14, '$p_F$, $p_{CF}$\nRACG = $|p_F-p_{CF}|$')
    box(56, 4, 42, 14, 'Training loss =\nIPW-BCE + λ$(p_F-p_{CF})^2$', '#e6f4ef')
    for a in [(40, 87, 25, 81), (60, 87, 75, 81), (23, 67, 23, 60), (77, 67, 77, 60),
              (23, 46, 40, 40), (77, 46, 60, 40), (42, 29, 25, 19), (58, 29, 75, 19)]:
        arr(*a)
    fig.savefig(f'{out}/fig1_framework.png'); plt.close(fig)


def fig2(ath, out):
    cnt = ath.birth_quartile.value_counts().sort_index(); n = cnt.sum()
    rate = ath.groupby('birth_quartile').y.agg(['mean', 'count', 'sum'])
    z = 1.96
    ci = []
    for _, r in rate.iterrows():
        p, m = r['sum'] / r['count'], r['count']
        d = 1 + z ** 2 / m; c = (p + z ** 2 / (2 * m)) / d; h = z * np.sqrt(p * (1 - p) / m + z ** 2 / (4 * m * m)) / d
        ci.append((c - h, c + h))
    ci = np.array(ci)
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.3, 1.9))
    a.bar(range(1, 5), cnt.values / n * 100, color='#7f7f7f', width=0.65)
    a.axhline(25, ls='--', lw=0.8, color='k'); a.set_xticks(range(1, 5), ['Q1', 'Q2', 'Q3', 'Q4'])
    a.set_ylabel('Players (%)'); a.set_title('Who is selected')
    b.errorbar(range(1, 5), rate['mean'] * 100, yerr=[(rate['mean'] - ci[:, 0]) * 100, (ci[:, 1] - rate['mean']) * 100],
               fmt='o', color='#0072B2', ms=4, capsize=2, lw=0.9)
    b.set_xticks(range(1, 5), ['Q1', 'Q2', 'Q3', 'Q4']); b.set_ylabel('Reached elite (%)'); b.set_title('Who becomes elite')
    b.set_ylim(0, 16); b.margins(x=0.12)
    letter(a, 'a'); letter(b, 'b'); fig.tight_layout(w_pad=1.2)
    fig.savefig(f'{out}/fig2_rae.png'); plt.close(fig)


def fig3(hs, out):
    cuts = [('MeanRACG', '1 Jul', 'o'), ('RACG_April', '1 Apr (unseen)', 's'), ('RACG_September', '1 Sep (unseen)', '^')]
    mods = [m for m in ORDER if m != 'Raw ratings + unawareness']
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    for i, m in enumerate(mods):
        d = hs[hs.model == m]
        for j, (c, lab, mk) in enumerate(cuts):
            yy = i + (j - 1) * 0.22
            ax.scatter(d[c] * 100, [yy] * len(d), s=6, color=COL[m], alpha=0.4, lw=0)
            ax.scatter(d[c].mean() * 100, yy, s=22, marker=mk, color=COL[m], edgecolor='k', lw=0.4, label=lab if i == 0 else None)
    ax.set_yticks(range(len(mods)), mods); ax.invert_yaxis()
    ax.set_xlabel('RACG (percentage points)'); ax.set_xlim(0, 2.0)
    leg = ax.legend(loc='lower right', handletextpad=0.2, borderaxespad=0.2)
    for h in leg.legend_handles:
        h.set_facecolor('white')
    ax.set_title('Cutoff gap by model')
    fig.savefig(f'{out}/fig3_racg.png'); plt.close(fig)


def fig4(hs, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for m in ORDER:
        d = hs[hs.model == m]
        ax.scatter(d.MeanRACG * 100, d.AUC, s=8, color=COL[m], alpha=0.45, lw=0)
        ax.scatter(d.MeanRACG.mean() * 100, d.AUC.mean(), s=30, color=COL[m], edgecolor='k', lw=0.4, label=LBL.get(m, m), zorder=3)
    ax.set_xlabel('RACG (percentage points)'); ax.set_ylabel('AUC'); ax.margins(0.08)
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.25), ncol=2, handletextpad=0.1, columnspacing=0.8)
    ax.set_title('Accuracy vs cutoff gap')
    fig.savefig(f'{out}/fig4_tradeoff.png'); plt.close(fig)


def quartile_tables(res):
    z = np.load(f'{res}/main/holdout_predictions.npz', allow_pickle=True)
    y, q = z['y'], z['q']
    qc, sg = [], []
    for m in ORDER:
        r = {'model': m}
        for k in range(1, 5):
            r[f'Q{k}_pred_minus_obs'] = np.mean([z[f'{s}|{m}|F'][q == k].mean() - y[q == k].mean() for s in SEEDS])
        qc.append(r)
        g = [z[f'{s}|{m}|F'][q == 1].mean() - z[f'{s}|{m}|F'][q == 4].mean() for s in SEEDS]
        sg.append((m, np.mean(g), np.std(g)))
    qc = pd.DataFrame(qc); qc.to_csv(f'{res}/main/quartile_calibration.csv', index=False)
    pd.DataFrame(sg, columns=['model', 'signed_Q1minusQ4_mean_score', 'sd']).to_csv(f'{res}/main/signed_quartile_gap.csv', index=False)
    print('test elite rate Q1 %.4f Q4 %.4f' % (y[q == 1].mean(), y[q == 4].mean()))
    return qc


def threshold_table(res):
    thr = {t: pd.read_csv(f'{res}/{d}/holdout_per_seed.csv') for t, d in [(72, 't72'), (75, 'main'), (78, 't78')]}
    rows = []
    for t, d in thr.items():
        for m in ORDER:
            dd = d[d.model == m]
            rows.append((t, m, dd.MeanRACG.mean(), dd.MeanRACG.std(), dd.AUC.mean(), dd.AUC.std(), dd.Brier.mean()))
    ts = pd.DataFrame(rows, columns=['threshold', 'model', 'RACG', 'RACG_sd', 'AUC', 'AUC_sd', 'Brier'])
    ts.to_csv(f'{res}/threshold_summary.csv', index=False)
    return ts


def fig5(ts, qc, out):
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 3.6))
    for k, m in enumerate(['Baseline', 'Unawareness', 'CausalCounter-TID']):
        d = ts[ts.model == m]
        a.errorbar(np.arange(3) + (k - 1) * 0.08, d.RACG * 100, yerr=d.RACG_sd * 100, fmt='o-', color=COL[m], ms=3.5, lw=0.9, capsize=1.5)
    a.set_xticks(range(3), ['72', '75', '78']); a.set_xlabel('Elite threshold (overall rating)'); a.set_ylabel('RACG (pp)')
    a.set_ylim(0, 3.1); a.margins(x=0.08); a.set_title('Gap reduction holds at every threshold')
    for m in ['Baseline', 'Raw ratings + unawareness', 'CausalCounter-TID']:
        r = qc[qc.model == m].iloc[0]
        b.plot(range(1, 5), [r[f'Q{k}_pred_minus_obs'] * 100 for k in range(1, 5)], 'o-', color=COL[m], ms=3.5, lw=0.9)
    b.axhline(0, color='k', lw=0.6); b.set_xticks(range(1, 5), ['Q1 (Jan–Mar)', 'Q2', 'Q3', 'Q4 (Oct–Dec)'])
    b.set_ylabel('Pred. − obs. (pp)'); b.set_title('All models under-predict late-born players'); b.set_ylim(-4.5, 1.5); b.margins(x=0.06)
    letter(a, 'a', -0.2); letter(b, 'b', -0.2)
    h = [Line2D([], [], color=COL[m], marker='o', ms=3.5, lw=0.9, label=LBL.get(m, m))
         for m in ['Baseline', 'Unawareness', 'Raw ratings + unawareness', 'CausalCounter-TID']]
    fig.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.01), handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(h_pad=1.2, rect=(0, 0.09, 1, 1))
    fig.savefig(f'{out}/fig5_robustness.png'); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort-dir', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ath = pd.read_csv(f'{a.cohort_dir}/athletes.csv')
    hs = pd.read_csv(f'{a.results}/main/holdout_per_seed.csv')
    fig1(a.out); fig2(ath, a.out); fig3(hs, a.out); fig4(hs, a.out)
    qc = quartile_tables(a.results); ts = threshold_table(a.results); fig5(ts, qc, a.out)
    print('figures written to', a.out)
