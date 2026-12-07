"""Experiments for CausalCounter-TID (age-group representation).

Protocol, fixed before any holdout result was seen:
1. Athlete-level stratified split 60/20/20 (split seed 2026). Scaling fitted on training athletes only.
2. Factual policy: 1 January cutoff. Training counterfactual: 1 July cutoff.
3. Lambda chosen on VALIDATION only for the full model (IPW + CF loss), averaged over five seeds:
   Balanced profile        : val AUC >= baseline val AUC - 0.01 and val Brier <= baseline val Brier + 0.01
   Fairness-priority       : val AUC >= baseline val AUC - 0.02
   Lowest-RACG feasible lambda (Balanced first, then Fairness-priority).
4. Locked lambda evaluated once on the holdout: six models x five seeds; F1 threshold chosen on validation.
5. Policy sensitivity also measured for two cutoffs never used in training (1 April, 1 September).
6. Paired athlete-level bootstrap (5,000 resamples per seed) against the baseline.

Usage:
  python run_experiments.py --cohort-dir data/cohort_t75 --out-dir results/main
  python run_experiments.py --cohort-dir data/cohort_t72 --out-dir results/t72 --fixed-lambda 100 --no-bootstrap
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split

import cctid_core as C
import representation as R

SEEDS = [21, 42, 63, 84, 105]
LAMBDAS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
# name: (representation, use relative-age channel, uses lambda, uses IPW)
MODELS = {
    'Baseline': ('cohort', True, False, False),
    'Unawareness': ('cohort', False, False, False),
    'Raw ratings + unawareness': ('raw', False, False, False),
    'Propensity-only': ('cohort', True, False, True),
    'CF-only': ('cohort', True, True, False),
    'CausalCounter-TID': ('cohort', True, True, True),
}
UNSEEN = {'April': 4, 'September': 9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--fixed-lambda', type=float, default=None)
    ap.add_argument('--no-bootstrap', action='store_true')
    ap.add_argument('--n-boot', type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()

    panel = pd.read_csv(os.path.join(a.cohort_dir, 'panel.csv'), parse_dates=['dob'])
    ath = pd.read_csv(os.path.join(a.cohort_dir, 'athletes.csv'), parse_dates=['dob']).set_index('sofifa_id')
    ids = ath.index.to_numpy()
    tr_ids, tmp = train_test_split(ids, test_size=0.4, stratify=ath.y, random_state=2026)
    va_ids, te_ids = train_test_split(tmp, test_size=0.5, stratify=ath.loc[tmp, 'y'], random_state=2026)
    parts = {'tr': tr_ids, 'va': va_ids, 'te': te_ids}

    # tensors for every representation / channel setting / policy month
    T = {}
    for rep in ['cohort', 'raw']:
        sc = R.fit_scaler(panel, ath, tr_ids, rep)
        for use_rel in [True, False]:
            for m in [1, 7, 4, 9]:
                for k, p in parts.items():
                    T[(rep, use_rel, m, k)] = R.build(panel, ath, p, sc, rep, m, use_rel)
    y = {k: ath.loc[p, 'y'].to_numpy(np.float32) for k, p in parts.items()}
    q = {k: ath.loc[p, 'birth_quartile'].to_numpy() for k, p in parts.items()}

    # structural checks: athlete's own measurements identical under every policy
    for k in parts:
        X1, X7 = T[('cohort', True, 1, k)][0], T[('cohort', True, 7, k)][0]
        assert np.abs(X1[:, :, :3] - X7[:, :, :3]).max() == 0.0
        R1, R7 = T[('raw', True, 1, k)][0], T[('raw', True, 7, k)][0]
        assert np.abs(R1[:, :, :-1] - R7[:, :, :-1]).max() == 0.0
    shift = float(np.abs(T[('cohort', True, 1, 'te')][0][:, :, 3:9] - T[('cohort', True, 7, 'te')][0][:, :, 3:9]).mean())

    # propensity weights from first-observation features (cohort representation, factual policy)
    Xs = np.concatenate([T[('cohort', True, 1, k)][0][:, 0, :] for k in parts])
    Ss = np.concatenate([ath.loc[p, 'S'].to_numpy() for p in parts.values()])
    mask = np.zeros(len(Ss), bool); mask[:len(tr_ids)] = True
    w_all = C.propensity_weights(Xs, Ss, mask)
    n1, n2 = len(tr_ids), len(va_ids)
    w = {'tr': w_all[:n1], 'va': w_all[n1:n1 + n2], 'te': w_all[n1 + n2:]}

    def pack(rep, use_rel, k):
        XF, L = T[(rep, use_rel, 1, k)]
        XCF, _ = T[(rep, use_rel, 7, k)]
        return dict(XF=XF, XCF=XCF, lens=L, y=y[k], w=w[k])

    def fit(name, lam, seed):
        rep, use_rel, uses_lam, ipw = MODELS[name]
        return C.train_model(pack(rep, use_rel, 'tr'), pack(rep, use_rel, 'va'), lam if uses_lam else 0.0, ipw, seed)

    def pred(m, name, k, month):
        rep, use_rel, _, _ = MODELS[name]
        X, L = T[(rep, use_rel, month, k)]
        return C.predict(m, X, L)

    # ---------- validation-only lambda selection ----------
    sweep = []
    if a.fixed_lambda is None:
        def val_row(name, lam):
            rows = []
            for s in SEEDS:
                m = fit(name, lam, s)
                rows.append(C.metrics(y['va'], pred(m, name, 'va', 1), pred(m, name, 'va', 7), q['va'], 0.5))
            return pd.DataFrame(rows).mean()
        ref = val_row('Baseline', 0.0)
        sweep.append({'model': 'Baseline', 'lambda': 0.0, **ref.to_dict()})
        print(f'val baseline AUC={ref.AUC:.4f} Brier={ref.Brier:.4f} RACG={ref.MeanRACG:.5f} [{time.time()-t0:.0f}s]', flush=True)
        for lam in LAMBDAS:
            r = val_row('CausalCounter-TID', lam)
            sweep.append({'model': 'CausalCounter-TID', 'lambda': lam, **r.to_dict()})
            print(f'val lam={lam:<6} AUC={r.AUC:.4f} Brier={r.Brier:.4f} RACG={r.MeanRACG:.5f} [{time.time()-t0:.0f}s]', flush=True)
        sweep = pd.DataFrame(sweep)
        sweep.to_csv(os.path.join(a.out_dir, 'lambda_sweep_validation.csv'), index=False)
        cand = sweep[sweep.model == 'CausalCounter-TID']
        bal = cand[(cand.AUC >= ref.AUC - 0.01) & (cand.Brier <= ref.Brier + 0.01)]
        fair = cand[cand.AUC >= ref.AUC - 0.02]
        if len(bal):
            lam_star, profile = float(bal.sort_values('MeanRACG').iloc[0]['lambda']), 'Balanced'
        elif len(fair):
            lam_star, profile = float(fair.sort_values('MeanRACG').iloc[0]['lambda']), 'Fairness-priority'
        else:
            lam_star, profile = float(cand.sort_values('MeanRACG').iloc[0]['lambda']), 'none feasible'
    else:
        lam_star, profile = a.fixed_lambda, 'fixed from main experiment'
    print(f'locked lambda = {lam_star} ({profile})', flush=True)

    # ---------- locked holdout ----------
    rows, preds = [], {}
    for s in SEEDS:
        for name in MODELS:
            m = fit(name, lam_star, s)
            thr = C.best_f1_threshold(y['va'], pred(m, name, 'va', 1))
            pF = pred(m, name, 'te', 1)
            pc = {mm: pred(m, name, 'te', mm) for mm in [7, 4, 9]}
            r = C.metrics(y['te'], pF, pc[7], q['te'], thr)
            for lab, mm in UNSEEN.items():
                r[f'RACG_{lab}'] = float(np.abs(pF - pc[mm]).mean())
            rows.append({'seed': s, 'model': name, 'threshold': thr, **r})
            preds[(s, name)] = (pF, pc[7])
            print(f'seed {s:<3} {name:<26} AUC={r["AUC"]:.4f} RACG={r["MeanRACG"]:.5f} '
                  f'Apr={r["RACG_April"]:.5f} Sep={r["RACG_September"]:.5f} [{time.time()-t0:.0f}s]', flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.out_dir, 'holdout_per_seed.csv'), index=False)
    per.drop(columns='seed').groupby('model').agg(['mean', 'std']).to_csv(os.path.join(a.out_dir, 'holdout_summary.csv'))

    # ---------- paired bootstrap against the baseline ----------
    if not a.no_bootstrap:
        rng = np.random.default_rng(2026)
        yt, out = y['te'], []
        for s in SEEDS:
            bF, bC = preds[(s, 'Baseline')]
            for name in ['CF-only', 'CausalCounter-TID', 'Unawareness']:
                fF, fC = preds[(s, name)]
                st = {'dAUC': [], 'dRACG': [], 'dBrier': []}
                for _ in range(a.n_boot):
                    i = rng.integers(0, len(yt), len(yt))
                    if yt[i].min() == yt[i].max():
                        continue
                    st['dAUC'].append(roc_auc_score(yt[i], fF[i]) - roc_auc_score(yt[i], bF[i]))
                    st['dRACG'].append(np.abs(fF[i] - fC[i]).mean() - np.abs(bF[i] - bC[i]).mean())
                    st['dBrier'].append(brier_score_loss(yt[i], fF[i]) - brier_score_loss(yt[i], bF[i]))
                for k, v in st.items():
                    v = np.array(v)
                    out.append({'seed': s, 'model': name, 'delta': k, 'mean': v.mean(),
                                'ci_low': np.percentile(v, 2.5), 'ci_high': np.percentile(v, 97.5)})
        pd.DataFrame(out).to_csv(os.path.join(a.out_dir, 'bootstrap_vs_baseline.csv'), index=False)

    np.savez(os.path.join(a.out_dir, 'holdout_predictions.npz'), y=y['te'], q=q['te'],
             **{f'{s}|{n}|{k}': v for (s, n), (pf, pc) in preds.items() for k, v in [('F', pf), ('CF', pc)]})
    json.dump({'split': {k: int(len(v)) for k, v in parts.items()},
               'pos_rate': {k: float(v.mean()) for k, v in y.items()},
               'lambda_star': lam_star, 'profile': profile, 'seeds': SEEDS,
               'mean_abs_standardized_shift_perf_channels_jan_vs_jul': shift,
               'runtime_s': time.time() - t0},
              open(os.path.join(a.out_dir, 'run_info.json'), 'w'), indent=2)
    print(per.drop(columns='seed').groupby('model').mean().round(5).to_string())


if __name__ == '__main__':
    main()
