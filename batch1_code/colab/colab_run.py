"""Runs the deep baselines (TranAD, GDN) and the Graph WaveNet-style twin with the v6 protocol.
Usage on Colab:  python colab_run.py [quick]   (quick = one seed per dataset, for a smoke test)
Writes res_colab/*.csv. All other settings are identical to the CPU experiments (dtsync.py)."""
import os, sys, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import dtsync
from dtsync import Experiment, Cfg, evaluate, eval_external
from colab_models import GWNTwin, TranAD, GDN, DEV

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
SEEDS = [42] if QUICK else list(range(42, 47))
EP = 2 if QUICK else None
OUT = os.environ.get('RES_DIR', 'res_colab')   # set RES_DIR to a Google Drive folder to keep results if the runtime disconnects
os.makedirs(OUT, exist_ok=True)

def done_keys(path, cols):
    if not os.path.exists(path): return set(), []
    d = pd.read_csv(path); return set(map(tuple, d[cols].drop_duplicates().values.tolist())), [d]
print('device:', DEV, flush=True)


def local_windows(ex, F_):
    """(n, W, 5): last W received values of the sensor and its 4 most correlated neighbours."""
    R = ex.R; W = ex.cfg.W
    return np.asarray([R[t - W:t, [i] + list(ex.NB[i][:4])] for i, t in zip(F_.i.values, F_.t.values)], np.float32)


# ---------------------------------------------------------------- 1. Graph WaveNet-style twin (S12)
_twins = {}
def twin_factory(ex):
    key = ex.cfg.data
    if key not in _twins:
        t0 = time.time(); _twins[key] = GWNTwin(ex, epochs=EP or 15); print(f'  twin trained in {time.time() - t0:.0f}s')
    return _twins[key]
dtsync.EXTERNAL_TWIN = twin_factory

done12, rows = done_keys(f'{OUT}/S12_gwntwin.csv', ['data', 'seed'])
for data in ('pems-bay', 'metr-la'):
    for seed in SEEDS:
        if (data, seed) in done12: print('skip S12', data, seed); continue
        t0 = time.time()
        ex = Experiment(Cfg(data=data, seed=seed, twin='external')); ex.build()
        r = evaluate(ex, with_ablation=True); r['data'] = data; r['seed'] = seed; r['twin_rmse'] = ex.twin_rmse
        rows.append(r); pd.concat(rows).to_csv(f'{OUT}/S12_gwntwin.csv', index=False)
        print('S12', data, seed, f'twin RMSE {ex.twin_rmse:.3f}', f'{time.time() - t0:.0f}s', flush=True)

# ---------------------------------------------------------------- 2. TranAD and GDN (S1 and S9)
doneb, rows = done_keys(f'{OUT}/deep_baselines.csv', ['scenario', 'data', 'seed']); _gdn = {}
for sc, kw in (('S1_main', {}), ('S9_realnet', dict(net='real'))):
    for data in ('pems-bay', 'metr-la'):
        for seed in SEEDS:
            if (sc, data, seed) in doneb: print('skip', sc, data, seed); continue
            ex = Experiment(Cfg(data=data, seed=seed, **kw)); ex.build()
            F_cal, F_te = ex.F_cal, ex.F_te
            cut = F_cal.t.quantile(2 / 3); fit_m = (F_cal.t <= cut).values; val_m = ~fit_m
            # TranAD on local windows, trained on normal + benign-lag calibration windows (as AE / USAD)
            Xc = local_windows(ex, F_cal); Xt = local_windows(ex, F_te)
            tr = np.flatnonzero(fit_m & np.isin(F_cal.y.values, [0, 1]))
            idx = np.random.default_rng(seed).choice(tr, min(40000, len(tr)), replace=False)
            t0 = time.time(); m = TranAD(ex.cfg.W, 5, seed=seed).fit(Xc[idx], epochs=EP or 10); tt = time.time() - t0
            e = eval_external(ex, m.score(Xc[val_m]), m.score(Xt), 'TranAD'); e['train_s'] = tt
            e['scenario'] = sc; e['data'] = data; e['seed'] = seed; rows.append(e)
            # GDN forecaster trained on clean training data (all sensors), node deviation over the window
            if data not in _gdn:
                t0 = time.time(); _gdn[data] = (GDN(ex.N, seed=0).fit(ex.Z[:ex.n_tr], epochs=EP or 15), time.time() - t0)
            g, tg = _gdn[data]
            E = g.errors(ex.R); ref = F_cal[fit_m & np.isin(F_cal.y.values, [0, 1])]
            med = np.zeros(ex.N); iqr = np.ones(ex.N)
            for i in range(ex.N):
                v = E[ref.t.values[ref.i.values == i] - 1, i]
                med[i] = np.median(v); iqr[i] = np.subtract(*np.percentile(v, [75, 25])) + 1e-6
            En = (E - med) / iqr
            Wn = ex.cfg.W
            def win_score(F_):
                return np.array([En[t - Wn:t, i].max() for i, t in zip(F_.i.values, F_.t.values)])
            e = eval_external(ex, win_score(F_cal[val_m]), win_score(F_te), 'GDN'); e['train_s'] = tg
            e['scenario'] = sc; e['data'] = data; e['seed'] = seed; rows.append(e)
            pd.concat(rows).to_csv(f'{OUT}/deep_baselines.csv', index=False)
            print(sc, data, seed, 'done', flush=True)
print('ALL DONE')
