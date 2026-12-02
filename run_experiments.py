"""Real-data experiment for CausalCounter-TID.

Protocol (fixed before looking at test results)
1. Athlete-level stratified split 60/20/20 (train/validation/holdout), split seed 2026.
2. All scaling fitted on training athletes only.
3. Lambda chosen on VALIDATION only, averaged over seeds 21/42/63, for the full model (IPW + CF loss):
   Balanced profile        : val AUC >= baseline val AUC - 0.01 and val Brier <= baseline val Brier + 0.01
   Fairness-priority       : val AUC >= baseline val AUC - 0.02
   Choose the lowest-RACG feasible lambda (Balanced first, then Fairness-priority).
4. Locked lambda evaluated once on the holdout for 4 models x 3 seeds; F1 threshold chosen on validation.
5. Paired athlete-level bootstrap (5,000 resamples) per seed for full model vs baseline.

Usage: python run_experiments.py --cohort-dir data/cohort --out-dir results
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss

import cctid as C

SEEDS = [21, 42, 63]
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
MODELS = {'Baseline': (False, False), 'CF-only': (True, False),
          'Propensity-only': (False, True), 'CausalCounter-TID': (True, True)}  # (uses lambda, uses IPW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--n-boot', type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()

    panel = pd.read_csv(os.path.join(a.cohort_dir, 'fifa_panel.csv'))
    ath = pd.read_csv(os.path.join(a.cohort_dir, 'fifa_athletes.csv'), parse_dates=['dob']).set_index('sofifa_id')
    ids = ath.index.to_numpy()
    tr_ids, tmp = train_test_split(ids, test_size=0.4, stratify=ath.y, random_state=2026)
    va_ids, te_ids = train_test_split(tmp, test_size=0.5, stratify=ath.loc[tmp, 'y'], random_state=2026)
    split = {'train': len(tr_ids), 'validation': len(va_ids), 'holdout': len(te_ids),
             'pos_rate': {k: float(ath.loc[v, 'y'].mean()) for k, v in
                          [('train', tr_ids), ('validation', va_ids), ('holdout', te_ids)]}}

    sc = C.fit_scaler(panel, ath, tr_ids)
    D = {}
    for name, part in [('tr', tr_ids), ('va', va_ids), ('te', te_ids)]:
        XF, XCF, L, y, S, q = C.build_tensors(panel, ath, part, sc)
        D[name] = dict(XF=XF, XCF=XCF, lens=L, y=y, S=S, q=q)

    # structural check: factual and counterfactual inputs differ only in the relative-age channel
    for k in D:
        diff = np.abs(D[k]['XF'][:, :, :-1] - D[k]['XCF'][:, :, :-1]).max()
        assert diff == 0.0, 'non-relative-age channels differ'
    struct_check = 'zero differences in all 9 non-relative-age channels (train/validation/holdout)'

    # propensity model on first-observation features (fitted on training athletes)
    allX = np.concatenate([D[k]['XF'][:, 0, :] for k in ['tr', 'va', 'te']])
    allS = np.concatenate([D[k]['S'] for k in ['tr', 'va', 'te']])
    mask = np.zeros(len(allS), bool); mask[:len(D['tr']['S'])] = True
    w = C.propensity_weights(allX, allS, mask)
    n1, n2 = len(D['tr']['y']), len(D['va']['y'])
    D['tr']['w'], D['va']['w'], D['te']['w'] = w[:n1], w[n1:n1 + n2], w[n1 + n2:]

    def pack(d):
        return {k: d[k] for k in ['XF', 'XCF', 'lens', 'y', 'w']}

    # ---------- validation-only lambda selection ----------
    sweep = []
    for lam in LAMBDAS:
        for use_ipw in ([False, True] if lam == 0 else [True]):
            rows = []
            for s in SEEDS:
                m = C.train_model(pack(D['tr']), pack(D['va']), lam, use_ipw, s)
                pF, pCF = C.predict(m, D['va']['XF'], D['va']['lens']), C.predict(m, D['va']['XCF'], D['va']['lens'])
                rows.append(C.metrics(D['va']['y'], pF, pCF, D['va']['q'], 0.5))
            r = pd.DataFrame(rows).mean()
            sweep.append({'lambda': lam, 'ipw': use_ipw, **r.to_dict()})
            print(f'val lam={lam:<6} ipw={use_ipw!s:<5} AUC={r.AUC:.4f} Brier={r.Brier:.4f} RACG={r.MeanRACG:.5f}'
                  f'  [{time.time() - t0:.0f}s]', flush=True)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(os.path.join(a.out_dir, 'lambda_sweep_validation.csv'), index=False)
    ref = sweep[(sweep['lambda'] == 0) & (~sweep.ipw)].iloc[0]
    cand = sweep[(sweep['lambda'] > 0)]
    bal = cand[(cand.AUC >= ref.AUC - 0.01) & (cand.Brier <= ref.Brier + 0.01)]
    fair = cand[cand.AUC >= ref.AUC - 0.02]
    if len(bal):
        lam_star, profile = float(bal.sort_values('MeanRACG').iloc[0]['lambda']), 'Balanced'
    elif len(fair):
        lam_star, profile = float(fair.sort_values('MeanRACG').iloc[0]['lambda']), 'Fairness-priority'
    else:
        lam_star, profile = float(cand.sort_values('MeanRACG').iloc[0]['lambda']), 'none feasible (lowest RACG)'
    print(f'locked lambda = {lam_star} ({profile})', flush=True)

    # ---------- locked holdout evaluation ----------
    final, preds = [], {}
    for s in SEEDS:
        for name, (use_lam, use_ipw) in MODELS.items():
            lam = lam_star if use_lam else 0.0
            m = C.train_model(pack(D['tr']), pack(D['va']), lam, use_ipw, s)
            pv = C.predict(m, D['va']['XF'], D['va']['lens'])
            thr = C.best_f1_threshold(D['va']['y'], pv)
            pF, pCF = C.predict(m, D['te']['XF'], D['te']['lens']), C.predict(m, D['te']['XCF'], D['te']['lens'])
            final.append({'seed': s, 'model': name, 'threshold': thr,
                          **C.metrics(D['te']['y'], pF, pCF, D['te']['q'], thr)})
            preds[(s, name)] = (pF, pCF)
            print(f'seed {s} {name:<18} AUC={final[-1]["AUC"]:.4f} RACG={final[-1]["MeanRACG"]:.5f}', flush=True)
    final = pd.DataFrame(final)
    final.to_csv(os.path.join(a.out_dir, 'holdout_per_seed.csv'), index=False)
    summ = final.drop(columns='seed').groupby('model').agg(['mean', 'std'])
    summ.to_csv(os.path.join(a.out_dir, 'holdout_summary.csv'))

    # ---------- paired athlete-level bootstrap: full model vs baseline ----------
    y, q = D['te']['y'], D['te']['q']
    rng = np.random.default_rng(2026)
    boot = []
    for s in SEEDS:
        bF, bCF = preds[(s, 'Baseline')]
        fF, fCF = preds[(s, 'CausalCounter-TID')]
        stats = {'dAUC': [], 'dRACG': [], 'dBrier': []}
        n = len(y)
        for _ in range(a.n_boot):
            i = rng.integers(0, n, n)
            if y[i].min() == y[i].max():
                continue
            stats['dAUC'].append(roc_auc_score(y[i], fF[i]) - roc_auc_score(y[i], bF[i]))
            stats['dRACG'].append(np.abs(fF[i] - fCF[i]).mean() - np.abs(bF[i] - bCF[i]).mean())
            stats['dBrier'].append(brier_score_loss(y[i], fF[i]) - brier_score_loss(y[i], bF[i]))
        for k, v in stats.items():
            v = np.array(v)
            boot.append({'seed': s, 'delta': k, 'mean': v.mean(), 'ci_low': np.percentile(v, 2.5),
                         'ci_high': np.percentile(v, 97.5), 'p_gt0': (v > 0).mean()})
    boot = pd.DataFrame(boot)
    boot.to_csv(os.path.join(a.out_dir, 'bootstrap_full_vs_baseline.csv'), index=False)

    np.savez(os.path.join(a.out_dir, 'holdout_predictions.npz'), y=y, q=q,
             **{f'{s}_{n}_{k}': v for (s, n), (pf, pc) in preds.items() for k, v in [('F', pf), ('CF', pc)]})
    json.dump({'split': split, 'lambda_star': lam_star, 'profile': profile, 'structural_check': struct_check,
               'reference_val': ref.to_dict(), 'runtime_s': time.time() - t0},
              open(os.path.join(a.out_dir, 'run_info.json'), 'w'), indent=2, default=float)
    print(summ.round(6).to_string())
    print(boot.round(6).to_string())


if __name__ == '__main__':
    main()
