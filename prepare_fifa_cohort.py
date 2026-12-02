"""Build the real-data longitudinal cohort used in the CausalCounter-TID real-data study.

Source data: EA Sports FIFA 15-21 career-mode player files (players_15.csv ... players_21.csv,
as distributed in the public "FIFA complete player dataset" on Kaggle).

Cohort  : outfield players aged 16-20 at their first appearance, which must be in FIFA 15 or FIFA 16.
Inputs  : one observation per edition from FIFA 15-18 (up to 4 per player).
Outcome : elite attainment, y = 1 if the player's overall rating is >= THRESHOLD in FIFA 20 or FIFA 21
          (players absent from both editions are coded 0).
S       : historical-selection proxy, 1 if the player was at a club in one of the top-5 European
          leagues at first appearance.

Usage: python prepare_fifa_cohort.py --fifa-dir data/raw --out-dir data --threshold 75
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import chisquare

TOP5 = ['English Premier League', 'Spain Primera Division', 'German 1. Bundesliga',
        'Italian Serie A', 'French Ligue 1']
KEEP = ['sofifa_id', 'age', 'dob', 'height_cm', 'weight_kg', 'club', 'overall', 'player_positions',
        'skill_ball_control', 'movement_sprint_speed', 'movement_agility', 'power_jumping',
        'power_strength', 'league_name']


def load(fifa_dir, ed):
    d = pd.read_csv(os.path.join(fifa_dir, f'players_{ed}.csv'), low_memory=False)
    d = d.rename(columns={'club_name': 'club'})
    d = d[[c for c in KEEP if c in d.columns]].copy()
    # some editions store attributes as 'base+bonus' (e.g. '60+2'); keep the base rating
    for c in ['skill_ball_control', 'movement_sprint_speed', 'movement_agility', 'power_jumping', 'power_strength']:
        d[c] = pd.to_numeric(d[c].astype(str).str.extract(r'^(\d+)')[0], errors='coerce')
    d['edition'] = 2000 + ed
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fifa-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--threshold', type=int, default=75)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    eds = {ed: load(a.fifa_dir, ed) for ed in range(15, 22)}
    lmap = pd.concat([eds[e][['club', 'league_name']] for e in range(16, 22) if 'league_name' in eds[e]])
    lmap = lmap.dropna().drop_duplicates('club').set_index('club')['league_name'].str.strip()

    panel = pd.concat([eds[e] for e in range(15, 19)], ignore_index=True)
    panel = panel[~panel.player_positions.str.contains('GK', na=False)]
    first = panel.sort_values('edition').groupby('sofifa_id').first()
    cohort = first[(first.edition <= 2016) & first.age.between(16, 20)].index
    panel = panel[panel.sofifa_id.isin(cohort)].sort_values(['sofifa_id', 'edition'])

    late = pd.concat([eds[20], eds[21]])
    best_late = late.groupby('sofifa_id')['overall'].max().reindex(cohort)
    ath = pd.DataFrame(index=cohort)
    ath.index.name = 'sofifa_id'
    ath['dob'] = pd.to_datetime(first.loc[cohort, 'dob'])
    ath['birth_quartile'] = (ath.dob.dt.month - 1) // 3 + 1
    ath['y'] = (best_late.fillna(0) >= a.threshold).astype(int)
    # league at first appearance (taken from that edition's own league_name when present)
    first_league = first.loc[cohort, 'league_name'] if 'league_name' in first else pd.Series(np.nan, index=cohort)
    first_league = first_league.fillna(first.loc[cohort, 'club'].map(lmap)).astype(str).str.strip()
    ath['S'] = first_league.isin(TOP5).astype(int)
    ath['first_age'] = first.loc[cohort, 'age']
    ath['present_late'] = best_late.notna().astype(int)

    panel.drop(columns='league_name', errors='ignore').to_csv(os.path.join(a.out_dir, 'fifa_panel.csv'), index=False)
    ath.to_csv(os.path.join(a.out_dir, 'fifa_athletes.csv'))

    # descriptive relative-age check: observed birth quartiles vs. calendar-day expectation
    cnt = ath.birth_quartile.value_counts().sort_index()
    days = np.array([90.25, 91, 92, 92])
    exp = days / days.sum() * cnt.sum()
    chi = chisquare(cnt.values, exp)
    lines = [
        f'threshold={a.threshold}',
        f'athletes={len(ath)} rows={len(panel)} mean_obs={len(panel) / len(ath):.2f}',
        f'obs_per_athlete={panel.groupby("sofifa_id").size().value_counts().sort_index().to_dict()}',
        f'positive_rate={ath.y.mean():.4f} S_rate={ath.S.mean():.4f} present_late={ath.present_late.mean():.4f}',
        f'quartile_counts={cnt.to_dict()}',
        f'quartile_share={(cnt / cnt.sum()).round(4).to_dict()}',
        f'expected_counts={dict(zip(range(1, 5), exp.round(1)))}',
        f'chi2={chi.statistic:.2f} p={chi.pvalue:.3g} Q1/Q4={cnt[1] / cnt[4]:.3f}',
        f'elite_rate_by_quartile={ath.groupby("birth_quartile").y.mean().round(4).to_dict()}',
        f'S_rate_by_quartile={ath.groupby("birth_quartile").S.mean().round(4).to_dict()}',
    ]
    open(os.path.join(a.out_dir, 'cohort_summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
