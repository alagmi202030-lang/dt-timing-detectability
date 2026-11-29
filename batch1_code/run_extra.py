"""Extra analyses on the main scenario (S1): MLP autoencoder baseline, cluster-bootstrap CIs, paired tests."""
import numpy as np, pandas as pd, warnings, time
from scipy import stats
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')
from dtsync import *

def ae_scores(ex, seed):
    """Multivariate MLP autoencoder (USAD-style reconstruction, no adversarial phase): input = last 12 received
    values of the sensor and its K neighbours (z-units), trained on normal + benign-lag calibration windows."""
    R = ex.R; W = ex.cfg.W
    def mat(F_):
        rows = []
        for i, t in zip(F_.i.values, F_.t.values):
            cols = [i] + list(ex.NB[i][:4])
            rows.append(R[t - W:t, cols].T.ravel())
        return np.asarray(rows)
    F_cal, F_te = ex.F_cal, ex.F_te
    cut = F_cal.t.quantile(2 / 3); fit_m = (F_cal.t <= cut).values; val_m = ~fit_m
    Xc = mat(F_cal); Xt = mat(F_te)
    tr = fit_m & np.isin(F_cal.y.values, [0, 1])
    rng = np.random.default_rng(seed); idx = rng.choice(np.flatnonzero(tr), min(40000, tr.sum()), replace=False)
    t0 = time.time()
    ae = MLPRegressor(hidden_layer_sizes=(64, 16, 64), max_iter=60, random_state=seed, early_stopping=True).fit(Xc[idx], Xc[idx])
    tt = time.time() - t0
    def err(X):
        Pp = ae.predict(X); return np.mean((Pp[:, :W] - X[:, :W]) ** 2, 1) + 0.25 * np.mean((Pp - X) ** 2, 1)
    return err(Xc[val_m]), err(Xt), tt

def cluster_boot(a, b, groups, n=2000, seed=0):
    """CI of mean(a)-mean(b) resampling whole sensors (windows overlap in time, so sensors are the independent units)."""
    g, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, a); sb = np.bincount(inv, b); cnt = np.bincount(inv)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(g), (n, len(g)))
    d = sa[idx].sum(1) / cnt[idx].sum(1) - sb[idx].sum(1) / cnt[idx].sum(1)
    return np.percentile(d, [2.5, 97.5])

rows, boots = [], []
for data in ('pems-bay', 'metr-la'):
    for seed in range(42, 47):
        ex = Experiment(Cfg(data=data, seed=seed)); ex.build(); ev = evaluate(ex, with_ablation=True)
        sv, st, tt = ae_scores(ex, seed)
        y = ex.F_te.y.values; yv = ex.F_cal.y.values[(ex.F_cal.t > ex.F_cal.t.quantile(2 / 3)).values]
        att = y >= 2
        for tgt in TARGETS:
            th = np.quantile(sv[np.isin(yv, [0, 1])], 1 - tgt); a = st > th
            r = dict(data=data, seed=seed, detector='AE MLP autoencoder', target=tgt, AUC=roc_auc_score(att, st),
                     pAUC05=roc_auc_score(att, st, max_fpr=0.05), AP=average_precision_score(att, st),
                     FAR_normal=a[y == 0].mean(), FAR_benign=a[y == 1].mean(), train_s=tt,
                     alarms_benign=int(a[y == 1].sum()), n_benign=int((y == 1).sum()),
                     precision=(a & att).sum() / max(a.sum(), 1), F1=2 * (a & att).sum() / max(a.sum() + att.sum(), 1))
            for k in (2, 3, 4): r[f'recall_{NAMES[k]}'] = a[y == k].mean()
            rows.append(r)
        # cluster bootstrap at the 1% target: D3 minus D0 / minus A6 / minus A1 for FDI recall and benign FAR
        g = ex.F_te.i.values
        A = {nm: per_window_alarms(ex, nm).astype(float) for nm in ('A7 full (D3)', 'D0 residual threshold', 'A6 full without reported latency', 'A1 value residuals')}
        for other in ('D0 residual threshold', 'A6 full without reported latency', 'A1 value residuals'):
            for lab_, mk in (('recall_FDI', y == 4), ('recall_replay', y == 3), ('recall_delay', y == 2), ('FAR_benign', y == 1)):
                lo, hi = cluster_boot(A['A7 full (D3)'][mk], A[other][mk], g[mk], seed=seed)
                boots.append(dict(data=data, seed=seed, comparison=f'D3 - {other}', metric=lab_,
                                  diff=A['A7 full (D3)'][mk].mean() - A[other][mk].mean(), lo=lo, hi=hi))
        print(data, seed, flush=True)
pd.DataFrame(rows).to_csv('res/S1_ae.csv', index=False)
B = pd.DataFrame(boots); B.to_csv('res/S1_bootstrap.csv', index=False)
# paired test across seeds (per dataset) using S1 results
S1 = pd.read_csv('res/S1_main.csv'); S1 = S1[S1.target == 0.01]
pt = []
for data in ('pems-bay', 'metr-la'):
    d = S1[S1.data == data].pivot(index='seed', columns='detector')
    for met in ('AUC', 'recall_FDI', 'recall_replay', 'recall_delay', 'pAUC05', 'AP'):
        for other in ('D0 residual threshold', 'A6 full without reported latency', 'A1 value residuals'):
            a, b = d[(met, 'A7 full (D3)')], d[(met, other)]
            diff = a - b; t = stats.ttest_rel(a, b)
            pt.append(dict(data=data, metric=met, comparison=f'D3 vs {other}', mean_diff=diff.mean(),
                           ci_lo=diff.mean() - stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)),
                           ci_hi=diff.mean() + stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)),
                           cohen_dz=diff.mean() / (diff.std(ddof=1) + 1e-12), p=t.pvalue, n=len(diff)))
pd.DataFrame(pt).to_csv('res/S1_paired.csv', index=False)
print('done')
