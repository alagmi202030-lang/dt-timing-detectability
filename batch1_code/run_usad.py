"""USAD baseline (NumPy implementation) on S1 and S9, same windows/thresholds as the other detectors."""
import numpy as np, pandas as pd, time, warnings, sys; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, average_precision_score
from dtsync import *
from usad_np import USAD
def mats(ex, F_):
    R = ex.R; W = ex.cfg.W
    return np.asarray([R[t - W:t, [i] + list(ex.NB[i][:4])].T.ravel() for i, t in zip(F_.i.values, F_.t.values)])
rows = []
SC = {'S1_main': {}, 'S9_realnet': dict(net='real')}
for sc, kw in SC.items():
    for data in ('pems-bay', 'metr-la'):
        for seed in range(42, 47):
            ex = Experiment(Cfg(data=data, seed=seed, **kw)); ex.build()
            F_cal, F_te = ex.F_cal, ex.F_te
            cut = F_cal.t.quantile(2 / 3); fit_m = (F_cal.t <= cut).values; val_m = ~fit_m
            Xc = mats(ex, F_cal); Xt = mats(ex, F_te)
            tr = np.flatnonzero(fit_m & np.isin(F_cal.y.values, [0, 1]))
            idx = np.random.default_rng(seed).choice(tr, min(40000, len(tr)), replace=False)
            t0 = time.time(); u = USAD(Xc.shape[1], latent=15, hidden=30, seed=seed).fit(Xc[idx], epochs=30, seed=seed); tt = time.time() - t0
            y = F_te.y.values; yv = F_cal.y.values[val_m]; att = y >= 2
            # alpha (beta = 1 - alpha) chosen on the held-out calibration windows, as the USAD paper tunes it
            best = max((roc_auc_score(yv >= 2, u.score(Xc[val_m], al, 1 - al)), al) for al in (0.1, 0.5, 0.9, 1.0))
            alpha = best[1]
            sv = u.score(Xc[val_m], alpha, 1 - alpha); t1 = time.perf_counter(); st = u.score(Xt, alpha, 1 - alpha); inf = (time.perf_counter() - t1) / len(Xt) * 1e6
            for tgt in TARGETS:
                th = np.quantile(sv[np.isin(yv, [0, 1])], 1 - tgt); a = st > th
                tp = (a & att).sum(); fp = (a & ~att).sum(); fn = (~a & att).sum()
                r = dict(scenario=sc, data=data, seed=seed, detector='USAD', target=tgt, AUC=roc_auc_score(att, st),
                         pAUC05=roc_auc_score(att, st, max_fpr=0.05), AP=average_precision_score(att, st),
                         FAR_normal=a[y == 0].mean(), FAR_benign=a[y == 1].mean(), alarms_benign=int(a[y == 1].sum()), n_benign=int((y == 1).sum()),
                         precision=tp / max(tp + fp, 1), F1=2 * tp / max(2 * tp + fp + fn, 1), train_s=tt, infer_us=inf,
                         loss1_final=u.history[-1][0], loss2_final=u.history[-1][1], alpha=alpha, cal_auc=best[0])
                for k in (2, 3, 4): r[f'recall_{NAMES[k]}'] = a[y == k].mean()
                rows.append(r)
            print(sc, data, seed, f'train {tt:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv('res/USAD.csv', index=False)
