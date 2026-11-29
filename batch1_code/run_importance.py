"""Permutation importance (test windows, AUC drop) for D3 and D3 without reported latency; plus single-feature-group removal."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from dtsync import *
rows = []
for data in ('pems-bay', 'metr-la'):
    for seed in (42, 43, 44):
        ex = Experiment(Cfg(data=data, seed=seed)); ex.build()
        F_cal, F_te = ex.F_cal, ex.F_te; cut = F_cal.t.quantile(2 / 3); fit_m = (F_cal.t <= cut).values
        y = F_te.y.values
        for mname, cols in (('D3', TIMING), ('D3 without rep_lat', [f for f in TIMING if f != 'rep_lat'])):
            m = HistGradientBoostingClassifier(random_state=seed).fit(F_cal.loc[fit_m, cols], (F_cal.y[fit_m] >= 2).astype(int))
            Xt = F_te[cols].copy(); base = m.predict_proba(Xt)[:, 1]
            b_auc = roc_auc_score(y >= 2, base)
            sub = {k: (y == k) | (y <= 1) for k in (2, 3, 4)}
            b_k = {k: roc_auc_score(y[sub[k]] >= 2, base[sub[k]]) for k in (2, 3, 4)}
            rng = np.random.default_rng(seed)
            for f in cols:
                Xp = Xt.copy(); Xp[f] = rng.permutation(Xp[f].values); s = m.predict_proba(Xp)[:, 1]
                r = dict(data=data, seed=seed, model=mname, feature=f, dAUC_all=b_auc - roc_auc_score(y >= 2, s))
                for k in (2, 3, 4): r[f'dAUC_{NAMES[k]}'] = b_k[k] - roc_auc_score(y[sub[k]] >= 2, s[sub[k]])
                # benign-lag separation: AUC of attack vs benign-lag windows only
                mb = (y == 1) | (y >= 2)
                r['dAUC_attack_vs_benign'] = roc_auc_score(y[mb] >= 2, base[mb]) - roc_auc_score(y[mb] >= 2, s[mb])
                rows.append(r)
        print(data, seed, flush=True)
pd.DataFrame(rows).to_csv('res/S1_importance.csv', index=False)
