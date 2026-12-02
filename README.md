# CausalCounter-TID

Code for the paper **"CausalCounter-TID: Policy-Counterfactual Fairness for Relative Age Bias in
Longitudinal Sports Talent Identification"** (submitted to *Machine Learning and Knowledge Extraction*, MDPI).

CausalCounter-TID measures and reduces how much a talent-identification model's prediction for the
same athlete changes when only the administrative age-group cutoff is moved (1 January → 1 July),
without changing the athlete's birth date or developmental record. The change is measured by the
**Relative-Age Counterfactual Gap (RACG)** and reduced with a counterfactual-consistency loss in an
LSTM sequence model.

## Repository contents

| Path | What it does |
|---|---|
| `prepare_fifa_cohort.py` | Builds the youth cohort (4496 outfield players aged 16–20 at first appearance) from `players_15.csv` … `players_21.csv` |
| `cctid.py` | Relative-age representation, factual/counterfactual inputs, LSTM model, propensity weights, training loop, RACG and calibration metrics |
| `run_experiments.py` | Validation-only λ selection, locked holdout evaluation (4 models × seeds 21/42/63), paired bootstrap |
| `make_figures.py` | Figures 1–3 of the paper |
| `results/` | Output of the run reported in the paper |
| `figures/` | Figures as used in the paper |

## Data

The study uses the public **FIFA 22 Complete Player Dataset** by Stefano Leone on Kaggle:
https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset

Download it (free Kaggle account) and put `players_15.csv` … `players_21.csv` in `data/raw/`.
The raw files are not redistributed in this repository.

## Reproduce the results

```bash
git clone https://github.com/rishinagpal18-commits/CausalCounter-TID.git
cd CausalCounter-TID
pip install -r requirements.txt
python prepare_fifa_cohort.py --fifa-dir data/raw --out-dir data/cohort --threshold 75
python run_experiments.py --cohort-dir data/cohort --out-dir results
python make_figures.py --cohort-dir data/cohort --results results --out figures
```

The full run takes about 5 minutes on a 2-core CPU (PyTorch, CPU only).

### Expected key numbers

| Quantity | Value |
|---|---|
| Cohort size | 4496 players (11,493 rows) |
| Birth-quartile share Q1 / Q4 | 31.5% / 19.7% |
| Train / validation / holdout athletes | 2697 / 899 / 900 |
| Selected λ (validation only) | 100 (Balanced profile) |
| Mean RACG, baseline → CausalCounter-TID | 0.014659 → 0.001040 (−92.90%) |
| Mean RACG, CF-only | 0.000637 (−95.65%) |
| Holdout AUC, baseline / CausalCounter-TID / CF-only | 0.936918 / 0.933023 / 0.941662 |

Small differences in the last digits can occur across PyTorch versions and hardware.

## Protocol in one paragraph

Athlete-level stratified split 60/20/20 (split seed 2026); all scaling fitted on training athletes only.
λ is chosen on the validation set only (mean of seeds 21, 42, 63) as the lowest-RACG value that keeps
validation AUC within 0.01 of the baseline and Brier score within +0.01 (Balanced profile), falling back to
the AUC condition alone (Fairness-priority). The locked λ is then evaluated once on the holdout. Only the
relative-age channel differs between the factual (1 January) and counterfactual (1 July) inputs; a
structural check in `run_experiments.py` asserts this.
