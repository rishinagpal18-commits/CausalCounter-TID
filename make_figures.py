"""Figures for the real-data study. Usage: python make_figures.py --cohort-dir data/cohort --results results --out figures"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#b4b4b4', '#1f1f1f', '#5c5c5c'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#9c9c9c',
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True})


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(b.get_height()),
                ha='center', va='bottom', fontsize=8, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort-dir', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ath = pd.read_csv(os.path.join(a.cohort_dir, 'fifa_athletes.csv'))

    # Figure: relative-age profile of the real cohort
    cnt = ath.birth_quartile.value_counts().sort_index()
    days = np.array([90.25, 91, 92, 92])
    exp = days / days.sum()
    obs = (cnt / cnt.sum()).to_numpy()
    elite = ath.groupby('birth_quartile').y.mean().to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.arange(4)
    b1 = ax[0].bar(x - 0.2, obs * 100, 0.38, color=BLUE, label='Observed in youth cohort')
    ax[0].bar(x + 0.2, exp * 100, 0.38, color=GRAY, label='Expected (calendar days)')
    bar_labels(ax[0], b1, '{:.1f}')
    ax[0].set_xticks(x, ['Q1\nJan–Mar', 'Q2\nApr–Jun', 'Q3\nJul–Sep', 'Q4\nOct–Dec'])
    ax[0].set_ylabel('Share of players (%)')
    ax[0].set_title('(a) Birth-quartile distribution', fontsize=9, loc='left')
    ax[0].legend(frameon=False, fontsize=7.5, loc='upper right')
    ax[0].set_ylim(0, 37)
    b2 = ax[1].bar(x, elite * 100, 0.55, color=BLUE)
    bar_labels(ax[1], b2, '{:.1f}')
    ax[1].set_xticks(x, ['Q1', 'Q2', 'Q3', 'Q4'])
    ax[1].set_ylabel('Reached elite rating (%)')
    ax[1].set_title('(b) Later elite attainment by quartile', fontsize=9, loc='left')
    ax[1].set_ylim(0, 14)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'fig_real_rae.png'), dpi=300)
    plt.close(fig)

    # Figure: validation lambda sweep (two panels, one axis each)
    sw = pd.read_csv(os.path.join(a.results, 'lambda_sweep_validation.csv'))
    full = sw[sw.ipw & (sw['lambda'] > 0)].sort_values('lambda')
    base = sw[(sw['lambda'] == 0) & (~sw.ipw)].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, (col, lab) in enumerate([('MeanRACG', 'Mean RACG'), ('AUC', 'AUC')]):
        ax[k].plot(full['lambda'], full[col], color=BLUE, lw=2, marker='o', ms=4.5)
        ax[k].axhline(base[col], color=INK2, lw=1, ls='--')
        ax[k].text(full['lambda'].min(), base[col], ' baseline (λ = 0)', va='bottom', fontsize=7.5, color=INK2)
        ax[k].set_xscale('log')
        ax[k].set_xlabel('λ (log scale)')
        ax[k].set_ylabel(lab)
        ax[k].set_title(f'({"ab"[k]}) Validation {lab}', fontsize=9, loc='left')
    lo, hi = min(full.AUC.min(), base.AUC), max(full.AUC.max(), base.AUC)
    ax[1].set_ylim(lo - 0.004, hi + 0.004)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'fig_real_lambda.png'), dpi=300)
    plt.close(fig)

    # Figure: holdout mean RACG by model
    per = pd.read_csv(os.path.join(a.results, 'holdout_per_seed.csv'))
    order = ['Baseline', 'Propensity-only', 'CF-only', 'CausalCounter-TID']
    g = per.groupby('model').MeanRACG.agg(['mean', 'std']).loc[order]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    cols = [GRAY, GRAY, BLUE, BLUE]
    bars = ax.bar(range(4), g['mean'], 0.55, yerr=g['std'], color=cols, capsize=3,
                  error_kw={'elinewidth': 1, 'ecolor': INK2})
    for b, (m, s) in zip(bars, g.values):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.0003, f'{m:.4f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(4), ['Baseline', 'Propensity-\nonly', 'CF-only', 'CausalCounter-\nTID'])
    ax.set_ylabel('Mean RACG (holdout)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'fig_real_racg.png'), dpi=300)
    plt.close(fig)
    print('figures written')


if __name__ == '__main__':
    main()
