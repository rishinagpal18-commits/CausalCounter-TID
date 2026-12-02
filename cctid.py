"""CausalCounter-TID: policy-counterfactual consistency for relative-age robustness.

Core pieces
-----------
* relative_age(dob, cutoff_month)   : administrative relative-age representation R_i(C)
* build_tensors(...)                : factual and counterfactual sequence tensors (only R differs)
* SeqModel                          : 2-layer LSTM (hidden 64, dropout 0.2) + linear head + sigmoid
* train_model(...)                  : weighted BCE + lambda * counterfactual-consistency loss
* metrics(...)                      : AUC, F1, Brier, ECE, |Q1-Q4| gap, mean RACG, Q4 recall
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss

# ten sequence channels; the last one is the relative-age representation
CHANNELS = ['age', 'height_cm', 'weight_kg', 'power_strength', 'skill_ball_control',
            'movement_sprint_speed', 'movement_agility', 'power_jumping', 'overall', 'rel_age']
MAX_T = 4


def relative_age(dob: pd.Series, cutoff_month: int) -> np.ndarray:
    """Fraction of the selection year elapsed between the cutoff date and the birthday.
    0 = born on the cutoff day (relatively oldest), ~1 = born the day before the next cutoff."""
    month_offset = (dob.dt.month - cutoff_month) % 12
    days = month_offset * 30.4375 + (dob.dt.day - 1)
    return (days / 365.25).to_numpy()


def build_tensors(panel, ath, ids, scaler, factual_month=1, cf_month=7):
    """Return X_F, X_CF (N, T, 10), lengths, y, S, birth_quartile for the given athlete ids."""
    sub = panel[panel.sofifa_id.isin(ids)].copy()
    dob = ath.loc[sub.sofifa_id, 'dob'].reset_index(drop=True)
    sub = sub.reset_index(drop=True)
    feats = CHANNELS[:-1]
    base = (sub[feats].astype(float) - scaler['mean'][feats]) / scaler['std'][feats]
    base = base.fillna(0.0)  # missing attribute -> train mean
    rF = (relative_age(dob, factual_month) - scaler['rel_mean']) / scaler['rel_std']
    rCF = (relative_age(dob, cf_month) - scaler['rel_mean']) / scaler['rel_std']
    n = len(ids)
    XF = np.zeros((n, MAX_T, len(CHANNELS)), dtype=np.float32)
    XCF = np.zeros_like(XF)
    lens = np.zeros(n, dtype=np.int64)
    pos = {pid: k for k, pid in enumerate(ids)}
    for (pid, grp) in sub.groupby('sofifa_id', sort=False):
        k = pos[pid]
        idx = grp.index.to_numpy()[:MAX_T]
        L = len(idx)
        XF[k, :L, :-1] = base.loc[idx].to_numpy()
        XCF[k, :L, :-1] = base.loc[idx].to_numpy()
        XF[k, :L, -1] = rF[idx]
        XCF[k, :L, -1] = rCF[idx]
        lens[k] = L
    a = ath.loc[ids]
    return XF, XCF, lens, a.y.to_numpy(np.float32), a.S.to_numpy(), a.birth_quartile.to_numpy()


def fit_scaler(panel, ath, train_ids):
    """All normalisation statistics are fitted on training athletes only."""
    tr = panel[panel.sofifa_id.isin(train_ids)]
    feats = CHANNELS[:-1]
    dob = ath.loc[tr.sofifa_id, 'dob'].reset_index(drop=True)
    r = np.concatenate([relative_age(dob, 1), relative_age(dob, 7)])
    return {'mean': tr[feats].astype(float).mean(), 'std': tr[feats].astype(float).std().replace(0, 1),
            'rel_mean': r.mean(), 'rel_std': r.std()}


class SeqModel(nn.Module):
    def __init__(self, d_in=10, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, lens):
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.head(h[-1]).squeeze(-1)  # logits


def propensity_weights(X_static, S, train_mask, clip=(0.05, 0.95)):
    """Stabilised inverse-probability weights for the historical-selection indicator S."""
    lr = LogisticRegression(max_iter=2000).fit(X_static[train_mask], S[train_mask])
    e = np.clip(lr.predict_proba(X_static)[:, 1], *clip)
    pS = S[train_mask].mean()
    w = np.where(S == 1, pS / e, (1 - pS) / (1 - e))
    return (w / w[train_mask].mean()).astype(np.float32)


def predict(model, X, lens, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]), torch.from_numpy(lens[i:i + bs]))))
    return torch.cat(out).numpy()


def train_model(tr, va, lam, use_ipw, seed, epochs=60, patience=8, lr=1e-3, bs=128):
    """tr / va: dicts with XF, XCF, lens, y, w. Early stopping on validation weighted BCE + lam*L_CF."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqModel()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction='none')
    T = {k: torch.from_numpy(v) for k, v in tr.items()}
    V = {k: torch.from_numpy(v) for k, v in va.items()}
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    n = len(tr['y'])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            zF = model(T['XF'][b], T['lens'][b])
            w = T['w'][b] if use_ipw else torch.ones_like(zF)
            loss = (w * bce(zF, T['y'][b])).mean()
            if lam > 0:
                zCF = model(T['XCF'][b], T['lens'][b])
                loss = loss + lam * ((torch.sigmoid(zF) - torch.sigmoid(zCF)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            zF = model(V['XF'], V['lens'])
            w = V['w'] if use_ipw else torch.ones_like(zF)
            vl = (w * bce(zF, V['y'])).mean()
            if lam > 0:
                vl = vl + lam * ((torch.sigmoid(zF) - torch.sigmoid(model(V['XCF'], V['lens']))) ** 2).mean()
            vl = vl.item()
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def metrics(y, pF, pCF, q, thr):
    yhat = (pF >= thr).astype(int)
    q4 = q == 4
    return {
        'AUC': roc_auc_score(y, pF),
        'F1': f1_score(y, yhat),
        'Brier': brier_score_loss(y, pF),
        'ECE': ece(y, pF),
        'AbsQ1Q4Gap': abs(pF[q == 1].mean() - pF[q4].mean()),
        'MeanRACG': np.abs(pF - pCF).mean(),
        'Q4Recall': yhat[q4 & (y == 1)].mean() if (q4 & (y == 1)).any() else np.nan,
    }


def best_f1_threshold(y, p):
    grid = np.linspace(0.02, 0.9, 89)
    return float(grid[np.argmax([f1_score(y, (p >= t).astype(int)) for t in grid])])
