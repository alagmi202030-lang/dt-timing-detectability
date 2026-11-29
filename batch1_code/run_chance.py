import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from dtsync import *
rows=[]
for data in ('pems-bay','metr-la'):
    for seed in (42,43,44):
        ex=Experiment(Cfg(data=data,seed=seed)); ex.build(); evaluate(ex,with_ablation=True)
        rng=np.random.default_rng(seed)
        for nm in ('D0 residual threshold','A1 value residuals','A7 full (D3)'):
            a=per_window_alarms(ex,nm); F=ex.F_te.assign(a=a)
            hits=[]
            for i in range(ex.N):
                lab=ex.LAB[:, i]; g=F[F.i==i]; ga=g[g.a].t.values
                # pseudo-episodes: starts in the test period where the next 8 h contain no attack (normal or benign only)
                cand=np.arange(ex.n_cal+7*DAY+100, ex.T-100, 37)
                ok=[s for s in cand if lab[s:s+96].max()<=1]
                for s in rng.choice(ok, min(60,len(ok)), replace=False):
                    hits.append(((ga>s)&(ga<=s+96)).any())
            rows.append(dict(data=data,seed=seed,detector=nm,chance_detect_8h=np.mean(hits),n=len(hits)))
        print(data,seed,flush=True)
pd.DataFrame(rows).to_csv('res/S1_latency_chance.csv',index=False)
