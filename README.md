# CausalCounter-TID: cutoff-date policy audit for algorithmic talent selection

Code and results for the paper **"When the Calendar Decides: A Counterfactual Audit of Cutoff-Date Policy
Dependence in Algorithmic Youth Talent Selection"** (submitted to *IEEE Transactions on Computational Social Systems*).

Youth sport groups players by a birth-date cutoff. This code asks how much a talent-selection model's prediction
for the same player changes when only the cutoff moves (1 January → 1 July, and the unseen 1 April and 1 September).
That change is the **Relative-Age Counterfactual Gap (RACG)**. Performance ratings are expressed as percentiles within
each player's age group, so moving the cutoff changes every performance input, not only the birth-date channel.

## Files

| Path | What it does |
|---|---|
| `prepare_cohort.py` | Builds the cohort (4,496 outfield players aged 16–20 at first appearance in FIFA 15/16) and age-group percentiles for cutoffs 1 Jan, 1 Apr, 1 Jul and 1 Sep |
| `representation.py` | Builds the 10-channel input (age, height, weight, six ratings, relative age) for the age-group or raw representation |
| `cctid_core.py` | LSTM model, propensity weights, training loop with the counterfactual-consistency penalty, metrics |
| `run_experiments.py` | Validation-only λ selection, six models × five seeds on the held-out test set, unseen cutoffs, paired bootstrap |
| `make_figures.py` | Figures 1–5 and the quartile-calibration and threshold tables |
| `results/` | Output of the runs reported in the paper (`main` = threshold 75, `t72`, `t78`) |
| `figures/` | Figures as used in the paper |

## Data

Public **FIFA 22 Complete Player Dataset** by Stefano Leone on Kaggle:
https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset

Put `players_15.csv` … `players_21.csv` in `data/raw/`. The raw files are not redistributed here.

## Reproduce

```bash
pip install -r requirements.txt
for T in 72 75 78; do python prepare_cohort.py --fifa-dir data/raw --out-dir data/cohort_t$T --threshold $T; done
python run_experiments.py --cohort-dir data/cohort_t75 --out-dir results/main          # ~12 min on CPU
python run_experiments.py --cohort-dir data/cohort_t72 --out-dir results/t72 --fixed-lambda 100 --no-bootstrap
python run_experiments.py --cohort-dir data/cohort_t78 --out-dir results/t78 --fixed-lambda 100 --no-bootstrap
python make_figures.py --cohort-dir data/cohort_t75 --results results --out figures
```

## Models

| Model | Input | Loss |
|---|---|---|
| Baseline | age-group percentiles + relative age | cross-entropy |
| Unawareness | age-group percentiles, relative age set to 0 | cross-entropy |
| Raw ratings + unawareness | raw ratings, relative age set to 0 (RACG = 0 by construction) | cross-entropy |
| Propensity-only | as Baseline | inverse-probability-weighted cross-entropy |
| CF-only | as Baseline | cross-entropy + λ·(p_F − p_CF)² |
| CausalCounter-TID | as Baseline | weighted cross-entropy + λ·(p_F − p_CF)² |

## Key results (test set, 900 players, mean of five seeds, threshold 75)

| Model | AUC | RACG 1 Jul (pp) | RACG 1 Apr (pp) | RACG 1 Sep (pp) |
|---|---|---|---|---|
| Baseline | 0.936 | 1.51 | 1.30 | 1.33 |
| Unawareness | 0.936 | 1.35 | 1.25 | 1.03 |
| Raw ratings + unawareness | 0.939 | 0 | 0 | 0 |
| Propensity-only | 0.935 | 1.59 | 1.25 | 1.37 |
| CF-only | 0.938 | 0.33 | 0.37 | 0.32 |
| CausalCounter-TID | 0.935 | 0.32 | 0.36 | 0.30 |

Selected λ = 100 (validation only). All models under-predict late-born (Q4) players; see
`results/main/quartile_calibration.csv`. Small differences in the last digits can occur across PyTorch versions.

Earlier versions of this code (raw-rating representation, three seeds) are in the git history.

## Data license

See the Kaggle dataset page for the terms of use of the data.
