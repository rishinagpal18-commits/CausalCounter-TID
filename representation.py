"""Input representations for CausalCounter-TID.

Two representations of the same athlete-season are supported:

* 'cohort' (default, as used in talent systems): age, height, weight, six performance ratings expressed as
  percentiles within the athlete's selection-year peer group, and the relative-age position. Moving the cutoff
  changes the peer group, so the six percentiles and the relative-age position all change.
* 'raw': age, height, weight, the six raw ratings and the relative-age position. Only the relative-age position
  depends on the cutoff.

`use_rel=False` sets the relative-age channel to zero (fairness through unawareness).
"""
import numpy as np
import pandas as pd

PERF = ['power_strength', 'skill_ball_control', 'movement_sprint_speed', 'movement_agility',
        'power_jumping', 'overall']
FIXED = ['age', 'height_cm', 'weight_kg']
MAX_T = 4
N_CH = len(FIXED) + len(PERF) + 1


def relative_age(dob, cutoff_month):
    """Fraction of the selection year between the cutoff date and the birthday (0 = oldest in cohort)."""
    month_offset = (dob.dt.month - cutoff_month) % 12
    days = month_offset * 30.4375 + (dob.dt.day - 1)
    return (days / 365.25).to_numpy()


def _perf_cols(rep, month):
    return [f'pct_{c}_m{month}' for c in PERF] if rep == 'cohort' else PERF


def fit_scaler(panel, ath, train_ids, rep):
    """Standardization statistics from training athletes only (factual policy, 1 January)."""
    tr = panel[panel.sofifa_id.isin(train_ids)]
    cols = FIXED + _perf_cols(rep, 1)
    dob = ath.loc[tr.sofifa_id, 'dob'].reset_index(drop=True)
    r = np.concatenate([relative_age(dob, 1), relative_age(dob, 7)])
    x = tr[cols].astype(float)
    return {'mean': x.mean().to_numpy(), 'std': x.std().replace(0, 1).to_numpy(),
            'rel_mean': r.mean(), 'rel_std': r.std()}


def build(panel, ath, ids, scaler, rep, month, use_rel=True):
    """Tensor (N, T, 10) for the given athletes under the cohort policy with cutoff `month`."""
    sub = panel[panel.sofifa_id.isin(ids)].reset_index(drop=True)
    cols = FIXED + _perf_cols(rep, month)
    base = (sub[cols].astype(float).to_numpy() - scaler['mean']) / scaler['std']
    base = np.nan_to_num(base, nan=0.0)
    dob = ath.loc[sub.sofifa_id, 'dob'].reset_index(drop=True)
    rel = (relative_age(dob, month) - scaler['rel_mean']) / scaler['rel_std']
    if not use_rel:
        rel = np.zeros_like(rel)
    X = np.zeros((len(ids), MAX_T, N_CH), dtype=np.float32)
    lens = np.zeros(len(ids), dtype=np.int64)
    pos = {pid: k for k, pid in enumerate(ids)}
    for pid, idx in sub.groupby('sofifa_id', sort=False).groups.items():
        idx = np.asarray(idx)[:MAX_T]
        k = pos[pid]
        X[k, :len(idx), :-1] = base[idx]
        X[k, :len(idx), -1] = rel[idx]
        lens[k] = len(idx)
    return X, lens
