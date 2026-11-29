import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import sys
SEEDS = [int(x) for x in sys.argv[1:]] or [42, 43, 44, 45, 46]
from dtsync import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
grid=[('k_neigh',2),('k_neigh',8),('W',6),('W',24),('w_lag',24),('w_lag',96),('cusum_k',0.3),('cusum_k',1.0),('default',None)]
rows=[]
def summ(ev,data,seed,param,val):
    for _,r in ev[(ev.target==0.01)&ev.detector.isin(['A7 full (D3)','A6 full without reported latency','D0 residual threshold'])].iterrows():
        rows.append(dict(data=data,seed=seed,param=param,value=val,detector=r.detector,AUC=r.AUC,recall_FDI=r.recall_FDI,recall_replay=r.recall_replay,recall_delay=r.recall_delay,FAR_normal=r.FAR_normal,FAR_benign=r.FAR_benign))
for data in ('pems-bay','metr-la'):
    for seed in SEEDS:
        for p,v in grid:
            kw={} if p=='default' else {p:v}
            ex=Experiment(Cfg(data=data,seed=seed,**kw)); ex.build(); ev=evaluate(ex,False); summ(ev,data,seed,p,v)
            if p=='default':
                for gbp in (dict(learning_rate=0.05),dict(learning_rate=0.2),dict(max_leaf_nodes=15),dict(max_leaf_nodes=63),dict(class_weight='balanced')):
                    ex.cfg.gb=gbp; ev=evaluate(ex,False); summ(ev,data,seed,'gb',str(gbp)); ex.cfg.gb={}
            print(data,seed,p,v,flush=True)
pd.DataFrame(rows).to_csv('res/S8_sensitivity_'+'_'.join(map(str,SEEDS))+'.csv',index=False)
