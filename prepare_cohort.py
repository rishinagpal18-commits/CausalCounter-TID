"""Build the longitudinal youth cohort and its age-group (cohort-relative) representations.

Source: FIFA 22 Complete Player Dataset (Kaggle, S. Leone), files players_15.csv ... players_21.csv.

Cohort  : outfield players aged 16-20 at first appearance, which must be in FIFA 15 or FIFA 16.
Inputs  : one observation per edition from FIFA 15-18 (up to 4 per player).
Outcome : y = 1 if overall rating >= THRESHOLD in FIFA 20 or FIFA 21 (absent from both -> 0).
S       : historical-selection proxy, club in a top-5 European league at first appearance.

Age-group representation
------------------------
Youth systems judge an athlete against peers of the same selection year. For a cutoff month m the
selection year of an athlete born on date d is year(d) if month(d) >= m, else year(d) - 1. For every
edition and every cutoff m in {1, 4, 7, 9}, each performance rating is converted into its percentile
among all outfield players in that edition who share the athlete's selection year. Changing the cutoff
therefore changes the athlete's peer group, and hence every cohort-relative score, while the athlete's
own ratings, body size and birth date stay exactly the same.

Usage: python prepare_cohort.py --fifa-dir data/raw --out-dir data/cohort --threshold 75
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import chisquare

TOP5 = ['English Premier League', 'Spain Primera Division', 'German 1. Bundesliga',
        'Italian Serie A', 'French Ligue 1']
PERF = ['power_strength', 'skill_ball_control', 'movement_sprint_speed', 'movement_agility',
        'power_jumping', 'overall']
KEEP = ['sofifa_id', 'age', 'dob', 'height_cm', 'weight_kg', 'club_name', 'league_name',
        'player_positions'] + PERF
CUTOFFS = [1, 4, 7, 9]


def selection_year(dob, m):
    return np.where(dob.dt.month >= m, dob.dt.year, dob.dt.year - 1)


def load(fifa_dir, ed):
    d = pd.read_csv(os.path.join(fifa_dir, f'players_{ed}.csv'), low_memory=False)
    d = d[[c for c in KEEP if c in d.columns]].copy()
    for c in PERF:  # some editions store 'base+bonus' (e.g. '60+2'); keep the base rating
        d[c] = pd.to_numeric(d[c].astype(str).str.extract(r'^(\d+)')[0], errors='coerce')
    d = d[~d.player_positions.str.contains('GK', na=False)].copy()
    d['dob'] = pd.to_datetime(d['dob'])
    d['edition'] = 2000 + ed
    for m in CUTOFFS:  # cohort-relative percentiles against the whole outfield population of that edition
        sy = selection_year(d['dob'], m)
        for c in PERF:
            d[f'pct_{c}_m{m}'] = d.groupby(sy)[c].rank(pct=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fifa-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--threshold', type=int, default=75)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    eds = {ed: load(a.fifa_dir, ed) for ed in range(15, 22)}
    panel = pd.concat([eds[e] for e in range(15, 19)], ignore_index=True)
    first = panel.sort_values('edition').groupby('sofifa_id').first()
    cohort = first[(first.edition <= 2016) & first.age.between(16, 20)].index
    panel = panel[panel.sofifa_id.isin(cohort)].sort_values(['sofifa_id', 'edition'])

    late = pd.concat([eds[20], eds[21]])
    best_late = late.groupby('sofifa_id')['overall'].max().reindex(cohort)
    ath = pd.DataFrame(index=cohort)
    ath.index.name = 'sofifa_id'
    ath['dob'] = first.loc[cohort, 'dob']
    ath['birth_quartile'] = (ath.dob.dt.month - 1) // 3 + 1
    ath['y'] = (best_late.fillna(0) >= a.threshold).astype(int)
    ath['S'] = first.loc[cohort, 'league_name'].astype(str).str.strip().isin(TOP5).astype(int)
    ath['present_late'] = best_late.notna().astype(int)

    panel.drop(columns=['league_name', 'club_name', 'player_positions']).to_csv(
        os.path.join(a.out_dir, 'panel.csv'), index=False)
    ath.to_csv(os.path.join(a.out_dir, 'athletes.csv'))

    cnt = ath.birth_quartile.value_counts().sort_index()
    days = np.array([90.25, 91, 92, 92])
    exp = days / days.sum() * cnt.sum()
    chi = chisquare(cnt.values, exp)
    # how much the age-group representation moves when the cutoff moves from 1 Jan to 1 Jul
    moved = {c: float((panel[f'pct_{c}_m1'] - panel[f'pct_{c}_m7']).abs().mean()) for c in PERF}
    lines = [
        f'threshold={a.threshold}',
        f'athletes={len(ath)} rows={len(panel)} mean_obs={len(panel) / len(ath):.2f}',
        f'obs_per_athlete={panel.groupby("sofifa_id").size().value_counts().sort_index().to_dict()}',
        f'positive_rate={ath.y.mean():.4f} S_rate={ath.S.mean():.4f} present_late={ath.present_late.mean():.4f}',
        f'quartile_counts={cnt.to_dict()}',
        f'quartile_share={(cnt / cnt.sum()).round(4).to_dict()}',
        f'chi2={chi.statistic:.2f} p={chi.pvalue:.3g} Q1/Q4={cnt[1] / cnt[4]:.3f}',
        f'elite_rate_by_quartile={ath.groupby("birth_quartile").y.mean().round(4).to_dict()}',
        f'mean_abs_pct_shift_jan_vs_jul={ {k: round(v, 4) for k, v in moved.items()} }',
    ]
    open(os.path.join(a.out_dir, 'cohort_summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
