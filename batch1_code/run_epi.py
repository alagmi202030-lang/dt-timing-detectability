"""Per-sensor window and episode alarm counts (for episode-level and sensor-block bootstrap statistics)."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from dtsync import *
DET = ('D0 residual threshold', 'A2 reported latency', 'A6 full without reported latency', 'A7 full (D3)', 'A8 data only (no metadata, no hold)')
rows = []; dec = []
for sc, kw in (('S1_main', {}), ('S9_realnet', dict(net='real'))):
    for data in ('pems-bay', 'metr-la'):
        for seed in range(42, 47):
            ex = Experiment(Cfg(data=data, seed=seed, **kw)); ex.build(); evaluate(ex, True)
            y = ex.F_te.y.values; ii = ex.F_te.i.values
            for nm in DET:
                a = per_window_alarms(ex, nm)
                E = episode_alarms(ex, a, kinds=(1, 2, 3, 4))
                for i in range(ex.N):
                    m = ii == i; Ei = E[E.i == i]
                    r = dict(scenario=sc, data=data, seed=seed, detector=nm, i=i)
                    for k, nmk in ((0, 'normal'), (1, 'benign'), (2, 'delay'), (3, 'replay'), (4, 'FDI')):
                        r[f'win_{nmk}'] = int((m & (y == k)).sum()); r[f'alarm_win_{nmk}'] = int((a & m & (y == k)).sum())
                        if k:
                            r[f'ep_{nmk}'] = int((Ei.kind == k).sum()); r[f'alarm_ep_{nmk}'] = int(Ei[Ei.kind == k].alarm.sum())
                    rows.append(r)
            for nm in DET:
                a = per_window_alarms(ex, nm)
                for k, nmk in ((2, 'delay'), (3, 'replay'), (4, 'FDI')):
                    m = y == k; imp = ex.F_te.impact.values[m]; q = np.quantile(imp, np.linspace(0, 1, 11))
                    b = np.clip(np.searchsorted(q, imp, side='right') - 1, 0, 9)
                    for j in range(10):
                        mb = b == j
                        dec.append(dict(scenario=sc, data=data, seed=seed, detector=nm, attack=nmk, decile=j + 1,
                                        impact_mean=imp[mb].mean() if mb.any() else np.nan, n=int(mb.sum()), recall=a[m][mb].mean() if mb.any() else np.nan))
            pd.DataFrame(dec).to_csv('res/impact_deciles.csv', index=False)
            print(sc, data, seed, flush=True)
            pd.DataFrame(rows).to_csv('res/episodes_per_sensor.csv', index=False)
