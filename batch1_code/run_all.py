import pandas as pd, numpy as np, warnings, sys, json, os, time; warnings.filterwarnings('ignore')
from dtsync import *
os.makedirs('res', exist_ok=True)
SCEN = {
 'S1_main':        dict(seeds=range(42,47), kw={}),
 'S2_heavy':       dict(seeds=range(42,52), kw=dict(benign_test_max=8)),
 'S3_congattack':  dict(seeds=range(42,47), kw=dict(p_cong_attack=0.5)),
 'S3b_congattack_train': dict(seeds=range(42,47), kw=dict(p_cong_attack=0.5, p_cong_attack_cal=0.5)),
 'S4_coord2':      dict(seeds=range(42,47), kw=dict(coord=2)),
 'S5_random':      dict(seeds=range(42,45), kw=dict(select='random')),
 'S5_midvar':      dict(seeds=range(42,45), kw=dict(select='midvar')),
 'S5_lowvar':      dict(seeds=range(42,45), kw=dict(select='lowvar')),
 'S6_richtwin':    dict(seeds=range(42,47), kw=dict(twin='ridge_rich')),
 'S7_v4preproc':   dict(seeds=range(42,47), kw=dict(preproc='v4', select='v4')),
 'S9_realnet':     dict(seeds=range(42,47), kw=dict(net='real')),
 'S9c_realnet_congattack': dict(seeds=range(42,47), kw=dict(net='real', p_cong_attack=0.5, p_cong_attack_cal=0.5)),
 'S10_graphtwin':  dict(seeds=range(42,47), kw=dict(twin='graph_mlp')),
 'S11_W6_L12':     dict(seeds=range(42,47), kw=dict(W=6, w_lag=12)),
 'S11_W6_L24':     dict(seeds=range(42,47), kw=dict(W=6, w_lag=24)),
 'S11_W12_L24':    dict(seeds=range(42,47), kw=dict(w_lag=24)),
}
LATSC = ('S1_main','S3_congattack','S4_coord2','S9_realnet','S9c_realnet_congattack','S10_graphtwin','S11_W6_L12','S11_W6_L24','S11_W12_L24')
EPN = ('D0 residual threshold','A2 reported latency','A6 full without reported latency','A7 full (D3)','A8 data only (no metadata, no hold)')
which = sys.argv[1:] or list(SCEN)
for sc in which:
    out, imps, lats, tims, eps = [], [], [], [], []
    for data in ('pems-bay','metr-la'):
        for seed in SCEN[sc]['seeds']:
            t0=time.time()
            ex = Experiment(Cfg(data=data, seed=seed, **SCEN[sc]['kw'])); ex.build()
            r = evaluate(ex, with_ablation=True); r['data']=data; r['seed']=seed; out.append(r)
            if sc in LATSC:
                it = impact_table(ex, ['D0 residual threshold','A1 value residuals','A7 full (D3)','D4 unsupervised fusion','A8 data only (no metadata, no hold)'])
                it['metric']='mean'; it['data']=data; it['seed']=seed; imps.append(it)
                for col,bins in (('impact_max',(-np.inf,0.5,1,2,np.inf)),('impact_flip',(-0.01,0,0.25,0.5,1.01))):
                    it2 = impact_table(ex, ['D0 residual threshold','A7 full (D3)','A8 data only (no metadata, no hold)'], bins=bins, col=col)
                    it2['metric']=col; it2['data']=data; it2['seed']=seed; imps.append(it2)
                for nm in ('D0 residual threshold','A7 full (D3)','A1 value residuals','A8 data only (no metadata, no hold)'):
                    L = detection_latency(ex, per_window_alarms(ex, nm)); L['detector']=nm; L['data']=data; L['seed']=seed; lats.append(L)
                # per-delay-size recall
            if sc=='S1_main':
                y=ex.F_te.y.values; kk=ex.F_te.k.values
                for nm in ('D0 residual threshold','A7 full (D3)','D4 unsupervised fusion','A1 value residuals','A8 data only (no metadata, no hold)'):
                    a=per_window_alarms(ex,nm)
                    for k in range(1,13):
                        m=(y==2)&(kk==k); imps.append(pd.DataFrame([dict(metric='bydelay',data=data,seed=seed,detector=nm,k=k,recall=a[m].mean(),n=int(m.sum()))]))
                if seed==42:
                    np.savez_compressed(f'res/scores_{data}_s42.npz', y=y, **{nm.split(' ')[0]: ex.scores[nm][1] for nm in ex.scores},
                                        yv=ex.F_cal.y.values[(ex.F_cal.t > ex.F_cal.t.quantile(2/3)).values],
                                        **{'v_'+nm.split(' ')[0]: ex.scores[nm][0] for nm in ex.scores})
            for nm in EPN:
                E = episode_alarms(ex, per_window_alarms(ex, nm), kinds=(1,2,3,4))
                eps.append(E.groupby('kind').agg(n=('alarm','size'), alarmed=('alarm','sum')).reset_index().assign(detector=nm, data=data, seed=seed))
            tims.append(dict(data=data, seed=seed, twin_rmse=ex.twin_rmse, **ex.timing, wall_s=time.time()-t0))
            print(sc, data, seed, f'{time.time()-t0:.0f}s', flush=True)
    pd.concat(out).to_csv(f'res/{sc}.csv', index=False)
    pd.DataFrame(tims).to_csv(f'res/{sc}_timing.csv', index=False)
    if imps: pd.concat(imps).to_csv(f'res/{sc}_impact.csv', index=False)
    pd.concat(eps).to_csv(f'res/{sc}_episodes.csv', index=False)
    if lats: pd.concat(lats).to_csv(f'res/{sc}_latency.csv', index=False)
