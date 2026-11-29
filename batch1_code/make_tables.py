"""Builds every LaTeX table of the paper (and the supplementary tables) directly from res/*.csv.
Also writes res/numbers.json with every number quoted in the text, so the text can be checked against the files."""
import numpy as np, pandas as pd, json, os, glob
from scipy.stats import beta
OUT = 'tables'; os.makedirs(OUT, exist_ok=True)
T = 0.01
DS = [('pems-bay', 'PEMS-BAY'), ('metr-la', 'METR-LA')]
FULL = {'D0': 'D0 residual threshold', 'D1': 'D1 IForest (value)', 'A1': 'A1 value residuals', 'A2': 'A2 reported latency',
        'A3': 'A3 data-level lag', 'A4': 'A4 value + reported latency', 'A5': 'A5 value + lag gap',
        'A6': 'A6 full without reported latency', 'D3': 'A7 full (D3)', 'A8': 'A8 data only (no metadata, no hold)',
        'A9': 'A9 data only + hold', 'XC': 'XC value + xcorr lag gap', 'XCthr': 'XCthr xcorr gap threshold',
        'D4': 'D4 unsupervised fusion', 'AE': 'AE MLP autoencoder', 'USAD': 'USAD', 'TranAD': 'TranAD', 'GDN': 'GDN'}
NUM = {}


def cp_hi(k, n, a=0.05):
    return 1.0 if k >= n else beta.ppf(1 - a / 2, k + 1, n - k)


def rd(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def f2(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)): return '--'
    if abs(x) < 0.5 * 10 ** -d and x == 0: return '0'
    s = f'{x:.{d}f}'
    return s[1:] if s.startswith('0.') else ('-' + s[2:] if s.startswith('-0.') else s)


def big(n):
    return f'{int(n):,}'.replace(',', '\\,')


def at(R, det, data):
    return R[(R.target == T) & (R.detector == FULL[det]) & (R.data == data)]


def load(sc):
    return rd(f'res/{sc}.csv')


# ------------------------------------------------------------------ main table (S1)
def tab_main():
    R = load('S1_main'); AE = rd('res/S1_ae.csv'); US = rd('res/USAD.csv'); DP = rd('res/colab_deep_baselines_t01.csv')
    if US is not None: US = US[US.scenario == 'S1_main']
    if DP is not None: DP = DP[DP.scenario == 'S1_main']
    R = pd.concat([x for x in (R, AE, US, DP) if x is not None])
    rows = []
    order = [('D0', 'D0 residual threshold'), ('D1', 'D1 Isolation Forest'), ('AE', 'AE autoencoder'), ('USAD', 'USAD'), ('TranAD', 'TranAD'), ('GDN', 'GDN'),
             ('A1', 'A1 value only'), ('A8', 'A8 data only'), ('XC', 'XC cross-correlation'), ('D3', 'D3 (A7, all features)'),
             ('D4', 'D4 fusion')]
    for data, dn in DS:
        first = True
        for key, lab in order:
            d = at(R, key, data)
            if d.empty: continue
            kb, nb = d.alarms_benign.sum(), d.n_benign.sum()
            NUM[f'S1.{data}.{key}'] = {c: float(d[c].mean()) for c in ['FAR_normal', 'FAR_benign', 'recall_delay', 'recall_replay', 'recall_FDI', 'AUC', 'pAUC05', 'AP', 'precision', 'F1'] if c in d}
            NUM[f'S1.{data}.{key}'].update(alarms_benign=int(kb), n_benign=int(nb), benign_cp_hi=float(cp_hi(kb, nb)))
            rows.append(' & '.join([dn if first else '', lab, f2(d.FAR_normal.mean(), 3), f2(d.FAR_benign.mean(), 3),
                                    f'{big(kb)} / {big(nb)}', f2(d.recall_delay.mean(), 3), f2(d.recall_replay.mean(), 3),
                                    f2(d.recall_FDI.mean(), 3), f2(d.precision.mean(), 2), f2(d.F1.mean(), 3),
                                    f2(d.AUC.mean(), 3), f2(d.pAUC05.mean(), 3), f2(d.AP.mean(), 3)]) + r' \\')
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Main scenario S1 at a 1\% false-alarm target set on held-out calibration windows (mean over five seeds; standard deviations and per-seed values in Supplementary Table~S1). FAR: achieved test false-alarm rate. Alarms on benign-lag windows are summed over seeds. Prec.: precision for attack versus non-attack windows.}\label{tab:main}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccccccccc}
\toprule
Data & Detector & FAR & FAR benign & Alarms / & Recall & Recall & Recall & Prec. & F1 & AUC & pAUC$_{.05}$ & AP \\
 & & normal & lag & benign windows & delay & replay & FDI & & & & & \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open(f'{OUT}/tab_main.tex', 'w').write(tex)


# ------------------------------------------------------------------ ablation (S1, S3, S3b)
def tab_ablation():
    S1, S3, S3b = load('S1_main'), load('S3_congattack'), load('S3b_congattack_train')
    keys = [('A1', 'A1 value residuals'), ('A2', 'A2 reported latency'), ('A3', 'A3 data-level lag'), ('A4', r'A4 value + rep.\ latency'),
            ('A5', 'A5 value + lag gap'), ('A6', r'A6 all but rep.\ latency'), ('D3', 'A7 all features (D3)'), ('A8', 'A8 data only'),
            ('A9', 'A9 data only + hold'), ('XC', r'XC cross-corr.\ + rep.\ latency'), ('D0', 'D0 residual threshold')]
    rows = []
    for key, lab in keys:
        def pr(R, col, d=2):
            return '/'.join(f2(at(R, key, data)[col].mean(), d) for data, _ in DS)
        for R, sc in ((S1, 'S1'), (S3, 'S3'), (S3b, 'S3b')):
            for data, _ in DS:
                d = at(R, key, data)
                NUM[f'{sc}.{data}.{key}'] = {c: float(d[c].mean()) for c in d.select_dtypes('number').columns if c not in ('seed', 'target', 'thr')}
        rows.append(' & '.join([lab, pr(S1, 'FAR_benign', 3), pr(S1, 'recall_FDI'), pr(S1, 'AUC'), pr(S3, 'AUC'), pr(S3, 'recall_FDI_cong'),
                                pr(S3, 'recall_delay_cong'), pr(S3b, 'FAR_benign', 3), pr(S3b, 'AUC')]) + r' \\')
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Feature ablation (mean over five seeds, 1\% target). S1: main scenario. S3: half of the test attacks during honest congestion (unseen in calibration); recall in congestion is over attack windows that coincide with congestion. S3b: congestion-time attacks also in calibration. Values are PEMS-BAY/METR-LA.}\label{tab:ablation}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{3}{c}{S1} & \multicolumn{3}{c}{S3} & \multicolumn{2}{c}{S3b} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}
Feature set & FAR benign & Recall FDI & AUC & AUC & FDI recall in congestion & Delay recall in congestion & FAR benign & AUC \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open(f'{OUT}/tab_ablation.tex', 'w').write(tex)


# ------------------------------------------------------------------ robustness (S2, S4, S5, S6, S9, S9c, S10)
def tab_robust():
    sc = [('S2_heavy', 'S2 heavy congestion'), ('S4_coord2', 'S4 coordinated'), ('S5_random', 'S5 random sensors'),
          ('S5_midvar', 'S5 median variance'), ('S5_lowvar', 'S5 low variance'), ('S6_richtwin', 'S6 richer linear twin'),
          ('S10_graphtwin', 'S10 nonlinear graph twin (MLP)'), ('S12_graphwavenet', 'S12 Graph WaveNet-style twin'), ('S9_realnet', 'S9 realistic network'),
          ('S9c_realnet_congattack', 'S9c realistic network, attacks in congestion')]
    rows = []
    for s, lab in sc:
        R = load(s)
        if R is None: continue
        ns = R.seed.nunique(); first = True
        for key in ('D0', 'A8', 'A6', 'D3'):
            dd = [at(R, key, data) for data, _ in DS]
            for (data, _), d in zip(DS, dd):
                NUM[f'{s}.{data}.{key}'] = {c: float(d[c].mean()) for c in ['FAR_normal', 'FAR_benign', 'recall_delay', 'recall_replay', 'recall_FDI', 'AUC', 'F1']}
            rows.append(' & '.join([f'{lab} ({ns})' if first else '', key] +
                                   ['/'.join(f2(d[c].mean(), 3 if c == 'FAR_benign' else 2) for d in dd) for c in ('FAR_benign', 'recall_FDI', 'recall_replay', 'recall_delay', 'AUC')]) + r' \\')
            first = False
        rows.append(r'\midrule')
    rows = rows[:-1]
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Robustness scenarios (1\% target; mean over the number of seeds in brackets). Values are PEMS-BAY/METR-LA. A8: data only, no metadata; A6: all features except the standalone reported latency; D3: all features.}\label{tab:robust}
\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Scenario (seeds) & Detector & FAR benign & Recall FDI & Recall replay & Recall delay & AUC \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open(f'{OUT}/tab_robust.tex', 'w').write(tex)
    for s, _ in sc:
        t = rd(f'res/{s}_timing.csv')
        if t is not None:
            for data, _ in DS: NUM[f'{s}.{data}.twin_rmse'] = float(t[t.data == data].twin_rmse.mean())


# ------------------------------------------------------------------ episode-level statistics (S1, S9)
def tab_episodes():
    E = rd('res/episodes_per_sensor.csv')
    if E is None: return
    rows = []; rng = np.random.default_rng(0)
    for s, sl in (('S1_main', 'S1'), ('S9_realnet', 'S9')):
        for data, dn in DS:
            first = True
            for key in ('D0', 'A2', 'A6', 'D3', 'A8'):
                d = E[(E.scenario == s) & (E.data == data) & (E.detector == FULL[key])]
                if d.empty: continue
                kw, nw = d.alarm_win_benign.sum(), d.win_benign.sum(); ke, ne = d.alarm_ep_benign.sum(), d.ep_benign.sum()
                # sensor-block bootstrap: resample (seed, sensor) clusters
                cl = d[['alarm_win_benign', 'win_benign', 'alarm_ep_benign', 'ep_benign']].values
                idx = rng.integers(0, len(cl), (2000, len(cl))); S = cl[idx].sum(1)
                bw = np.percentile(S[:, 0] / S[:, 1], [2.5, 97.5]); be = np.percentile(S[:, 2] / S[:, 3], [2.5, 97.5])
                fdi = d.alarm_ep_FDI.sum() / d.ep_FDI.sum(); dl = d.alarm_ep_delay.sum() / d.ep_delay.sum()
                NUM[f'EP.{s}.{data}.{key}'] = dict(win_alarms=int(kw), win_n=int(nw), win_far=float(kw / nw), win_ci=list(map(float, bw)),
                                                  ep_alarmed=int(ke), ep_n=int(ne), ep_far=float(ke / ne), ep_ci=list(map(float, be)),
                                                  ep_cp_hi=float(cp_hi(ke, ne)), ep_det_FDI=float(fdi), ep_det_delay=float(dl),
                                                  ep_det_replay=float(d.alarm_ep_replay.sum() / d.ep_replay.sum()))
                rows.append(' & '.join([f'{sl} {dn}' if first else '', key, f'{big(kw)} / {big(nw)}', f'{100 * kw / nw:.2f} [{100 * bw[0]:.2f}, {100 * bw[1]:.2f}]',
                                        f'{big(ke)} / {big(ne)}', f'{100 * ke / ne:.1f} [{100 * be[0]:.1f}, {100 * be[1]:.1f}]',
                                        f'{100 * dl:.0f}', f'{100 * d.alarm_ep_replay.sum() / d.ep_replay.sum():.0f}', f'{100 * fdi:.0f}']) + r' \\')
                first = False
            rows.append(r'\midrule')
    rows = rows[:-1]
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Window- and episode-level false alarms on benign lag (1\% target, five seeds pooled) with 95\% confidence intervals from a block bootstrap that resamples whole sensor streams (seed $\times$ sensor; 2\,000 replicates), and the share of attack episodes with at least one alarm. An episode counts as alarmed if any window ending inside it, or up to one window after it, raised an alarm.}\label{tab:episodes}
\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
 & & \multicolumn{2}{c}{Benign-lag windows} & \multicolumn{2}{c}{Benign-lag episodes} & \multicolumn{3}{c}{Attack episodes alarmed (\%)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}
Scenario & Det. & Alarms / windows & FAR \% [95\% CI] & Alarmed / episodes & \% [95\% CI] & Delay & Replay & FDI \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open(f'{OUT}/tab_episodes.tex', 'w').write(tex)


# ------------------------------------------------------------------ speed versus accuracy (S1 and S11)
def tab_speed():
    cfg = [('S11_W6_L12', 6, 12), ('S11_W6_L24', 6, 24), ('S11_W12_L24', 12, 24), ('S1_main', 12, 48)]
    rows = []
    for s, W, L in cfg:
        R = load(s); La = rd(f'res/{s}_latency.csv')
        if R is None or La is None: continue
        cells = [f'{W * 5} min', f'{L * 5 // 60 if L >= 12 else 0} h' if L % 12 == 0 else f'{L * 5} min']
        for key in ('D3', 'A8'):
            for data, _ in DS:
                d = at(R, key, data); l = La[(La.data == data) & (La.detector == FULL[key]) & (La.attack == 'FDI')]
                NUM[f'SPEED.{s}.{data}.{key}'] = dict(AUC=float(d.AUC.mean()), recall_FDI=float(d.recall_FDI.mean()), FAR_benign=float(d.FAR_benign.mean()),
                                                      ep_FDI_8h=float(l.delay_min.notna().mean()), med_FDI_h=float(l.delay_min.median() / 60))
            dd = [at(R, key, data) for data, _ in DS]
            ll = [La[(La.data == data) & (La.detector == FULL[key]) & (La.attack == 'FDI')] for data, _ in DS]
            cells += ['/'.join(f2(d.AUC.mean()) for d in dd), '/'.join(f2(d.recall_FDI.mean()) for d in dd),
                      '/'.join(f'{100 * l.delay_min.notna().mean():.0f}' for l in ll), '/'.join(f'{l.delay_min.median() / 60:.1f}' for l in ll)]
        rows.append(' & '.join(cells) + r' \\')
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Speed versus accuracy: window length $W$ and lag window $W_\ell$ (1\% target, five seeds; PEMS-BAY/METR-LA). Episodes: share of FDI episodes with an alarm within 8~h; median: median time to the first alarm of detected FDI episodes (h). The last row is the default configuration.}\label{tab:speed}
\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{4}{c}{D3 (all features)} & \multicolumn{4}{c}{A8 (data only)} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
$W$ & $W_\ell$ & AUC & FDI recall & Episodes \% & Median (h) & AUC & FDI recall & Episodes \% & Median (h) \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open(f'{OUT}/tab_speed.tex', 'w').write(tex)


# ------------------------------------------------------------------ sensitivity (S8, five seeds)
def tab_sens():
    fs = sorted(glob.glob('res/S8_sensitivity_4*.csv'))
    if not fs: return
    S = pd.concat([pd.read_csv(f) for f in fs]); S['value'] = S['value'].fillna('None').astype(str)
    seeds = S.seed.nunique()
    def vl(p, v):
        if p == 'default': return r'Default ($K{=}4$, $W{=}12$, $W_\ell{=}48$, $k{=}0.6$)'
        if p == 'gb':
            v = v.strip('{}').replace("'", ''); k, x = v.split(': ')
            return {'learning_rate': 'GB learning rate', 'max_leaf_nodes': 'GB max leaf nodes', 'class_weight': 'GB class weight'}[k] + f' {x}'
        return {'k_neigh': 'Neighbours $K', 'W': 'Window $W', 'w_lag': r'Lag window $W_\ell', 'cusum_k': 'CUSUM $k'}[p] + f' = {v}$'
    m = S.groupby(['param', 'value', 'data', 'detector'])[['AUC', 'recall_FDI', 'recall_replay', 'recall_delay', 'FAR_benign']].mean()
    sd = S.groupby(['param', 'value', 'data', 'detector'])[['AUC']].std()
    order = [('default', 'None')] + [(p, v) for p in ['k_neigh', 'W', 'w_lag', 'cusum_k', 'gb'] for v in S[S.param == p].value.unique()]
    D3, A6, D0 = FULL['D3'], FULL['A6'], FULL['D0']; rows = []
    for p, v in order:
        g = lambda det, col, f=2: '/'.join(f2(m.loc[(p, v, data, det)][col], f) for data, _ in DS)
        rows.append(' & '.join([vl(p, v), g(D3, 'AUC'), g(D3, 'recall_FDI'), g(A6, 'AUC'), g(A6, 'recall_FDI'), g(D0, 'AUC'), g(D3, 'recall_delay'),
                                g(D3, 'FAR_benign', 3), g(A6, 'FAR_benign', 3)]) + r' \\')
    au = m.AUC.unstack('detector')
    NUM['SENS'] = dict(seeds=int(seeds), D3_auc_range={dn: [float(au.xs(d, level='data')[D3].min()), float(au.xs(d, level='data')[D3].max())] for d, dn in DS},
                       A6_auc_range={dn: [float(au.xs(d, level='data')[A6].min()), float(au.xs(d, level='data')[A6].max())] for d, dn in DS},
                       D0_auc_range={dn: [float(au.xs(d, level='data')[D0].min()), float(au.xs(d, level='data')[D0].max())] for d, dn in DS},
                       gap_D3_A6=[float((au[D3] - au[A6]).min()), float((au[D3] - au[A6]).max())],
                       D3_delay_max=float(m.xs(D3, level='detector').recall_delay.max()), D3_benign_max=float(m.xs(D3, level='detector').FAR_benign.max()),
                       max_seed_sd_D3_auc=float(sd.xs(D3, level='detector').AUC.max()),
                       ranking_holds=bool(((au[D3] > au[A6]) & (au[A6] > au[D0])).all()),
                       W6_replay_pems=float(m.loc[('W', '6', 'pems-bay', D3)].recall_replay), W24_replay_pems=float(m.loc[('W', '24', 'pems-bay', D3)].recall_replay))
    tex = r"""\begin{table*}[!htbp]
\centering
\caption{Sensitivity analysis (S8): one setting changed at a time; mean of """ + str(seeds) + r""" seeds; 1\% non-attack FAR target. Cells are PEMS-BAY/METR-LA. rec.: recall.}\label{tab:sens}
\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
Setting & D3 AUC & D3 FDI rec. & A6 AUC & A6 FDI rec. & D0 AUC & D3 delay rec. & D3 benign FAR & A6 benign FAR \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    open(f'{OUT}/tab_sens.tex', 'w').write(tex)


# ------------------------------------------------------------------ impact (numbers for the text) and supplementary tables
def impact_numbers():
    I = rd('res/S1_main_impact.csv')
    if I is None: return
    for met in ('mean', 'impact_max', 'impact_flip'):
        d = I[I.metric == met]
        for data, _ in DS:
            for att in ('delay', 'replay', 'FDI'):
                x = d[(d.data == data) & (d.attack == att)]
                tot = x.n.sum()
                for band, g in x.groupby('band'):
                    n = g.n.sum()
                    r = dict(n=int(n), share=float(n / tot))
                    for key in ('D0', 'A1', 'A8', 'D3'):
                        if FULL[key] in g and n > 0: r[key] = float((g[FULL[key]] * g.n).sum() / n)
                    NUM[f'IMP.{met}.{data}.{att}.{band}'] = r
                NUM[f'IMP.{met}.{data}.{att}.share_sum'] = float(x.groupby('band').n.sum().sum() / tot)


def supp():
    R = load('S1_main'); AE = rd('res/S1_ae.csv'); US = rd('res/USAD.csv')
    if US is not None: US = US[US.scenario == 'S1_main']
    R = pd.concat([x for x in (R, AE, US) if x is not None]); R = R[R.target == T]
    cols = ['FAR_normal', 'FAR_benign', 'recall_delay', 'recall_replay', 'recall_FDI', 'AUC', 'pAUC05', 'AP', 'F1']
    L = []
    for data, dn in DS:
        for key in ('D0', 'D1', 'AE', 'USAD', 'A1', 'A6', 'A8', 'XC', 'D3', 'D4'):
            g = R[(R.data == data) & (R.detector == FULL[key])].sort_values('seed')
            if g.empty: continue
            for _, r in g.iterrows():
                L.append(f'{dn} & {key} & {int(r.seed)} & ' + ' & '.join(f'{r[c]:.3f}' for c in cols) + r' \\')
            L.append(f'{dn} & {key} & mean$\\pm$sd & ' + ' & '.join(f'{g[c].mean():.3f}$\\pm${g[c].std(ddof=1):.3f}' for c in cols) + r' \\ \midrule')
    s1 = '\n'.join(L)
    I = rd('res/S1_main_impact.csv'); L2 = []
    mn = {'mean': 'mean $|\\Delta|$', 'impact_max': 'max $|\\Delta|$', 'impact_flip': 'congestion flip'}
    bands = {'mean': ['<0.25', '0.25-0.5', '0.5-1', '>=1'], 'impact_max': ['<0.25', '0.25-0.5', '0.5-1', '>=1'], 'impact_flip': ['<0.25', '0.25-0.5', '0.5-1', '>=1']}
    blab = {'mean': ['$<$0.25', '0.25--0.5', '0.5--1', '$\\geq$1'], 'impact_max': ['$<$0.5', '0.5--1', '1--2', '$\\geq$2'],
            'impact_flip': ['0', '(0, 0.25]', '(0.25, 0.5]', '$>$0.5']}
    for data, dn in DS:
        for met in ('mean', 'impact_max', 'impact_flip'):
            for att in ('delay', 'replay', 'FDI'):
                x = I[(I.data == data) & (I.metric == met) & (I.attack == att)]; tot = x.n.sum()
                for b, bl in zip(bands[met], blab[met]):
                    g = x[x.band == b]; n = int(g.n.sum())
                    vals = [f'{(g[FULL[k]] * g.n).sum() / n:.3f}' if n and FULL[k] in g else '--' for k in ('D0', 'A8', 'D3')]
                    L2.append(f'{dn} & {mn[met]} & {att} & {bl} & {n} & {n / tot:.3f} & ' + ' & '.join(vals) + r' \\')
            L2.append(r'\midrule')
    s2 = '\n'.join(L2[:-1])
    Dc = rd('res/impact_deciles.csv'); L3 = []
    if Dc is not None:
        Dc = Dc[Dc.scenario == 'S1_main']
        for data, dn in DS:
            for att in ('delay', 'replay', 'FDI'):
                x = Dc[(Dc.data == data) & (Dc.attack == att)]
                for j in range(1, 11):
                    g = x[x.decile == j]
                    L3.append(f'{dn} & {att} & {j} & {g[g.detector == FULL["D0"]].impact_mean.mean():.3f} & ' +
                              ' & '.join(f'{g[g.detector == FULL[k]].recall.mean():.3f}' for k in ('D0', 'A8', 'D3')) + r' \\')
                L3.append(r'\midrule')
    s3 = '\n'.join(L3[:-1])
    tex = r"""\section*{Supplementary Table S1. Per-seed results of the main scenario (S1)}
1\% non-attack false-alarm target set on held-out calibration windows. FAR: achieved test false-alarm rate; recall per attack class; pAUC05: standardised partial AUC up to FPR 0.05; AP: average precision.
{\tiny\setlength{\tabcolsep}{1.2pt}
\begin{longtable}{lllccccccccc}
\toprule
Data & Det. & Seed & FAR normal & FAR benign & Rec. delay & Rec. replay & Rec. FDI & AUC & pAUC05 & AP & F1 \\
\midrule\endhead
""" + s1 + r"""
\bottomrule
\end{longtable}}
\section*{Supplementary Table S2. Impact-stratified recall (S1), all bands with counts}
Attack windows grouped by the distortion delivered to the twin input (in units of the sensor's standard deviation): mean absolute distortion over the window, maximum absolute distortion, and share of time steps whose congestion state (speed below 40 mph) is changed. $n$: attack windows summed over five seeds; share: fraction of that attack family's windows (the shares of each block sum to 1). Recall pooled over seeds at the 1\% target.
{\scriptsize
\begin{longtable}{llllrcccc}
\toprule
Data & Impact measure & Attack & Band & $n$ & Share & D0 & A8 & D3 \\
\midrule\endhead
""" + s2 + r"""
\bottomrule
\end{longtable}}
\section*{Supplementary Table S3. Recall by decile of mean distortion (S1)}
Band-free view of Table S2: attack windows of each family split into deciles of mean distortion (per seed), mean distortion of the decile ($\sigma$, mean over seeds) and recall at the 1\% target.
{\scriptsize
\begin{longtable}{lllcccc}
\toprule
Data & Attack & Decile & Mean distortion & D0 & A8 & D3 \\
\midrule\endhead
""" + s3 + r"""
\bottomrule
\end{longtable}}
"""
    DP = rd('res/colab_deep_baselines_t01.csv'); L4 = []
    if DP is not None:
        cols4 = ['AUC', 'pAUC05', 'FAR_benign', 'recall_delay', 'recall_replay', 'recall_FDI', 'F1']
        for (sc, data, det), g4 in DP.groupby(['scenario', 'data', 'detector'], sort=False):
            for _, r in g4.sort_values('seed').iterrows():
                L4.append(f"{sc.split('_')[0]} & {dict(DS)[data]} & {det} & {int(r.seed)} & " + ' & '.join(f'{r[c]:.3f}' for c in cols4) + r' \\')
            L4.append(f"{sc.split('_')[0]} & {dict(DS)[data]} & {det} & mean$\\pm$sd & " + ' & '.join(f'{g4[c].mean():.3f}$\\pm${g4[c].std(ddof=1):.3f}' for c in cols4) + r' \\ \midrule')
        tex += r'''\section*{Supplementary Table S4. TranAD and GDN (S1 and S9), per seed}
1\% target set on the same held-out calibration windows as all other detectors. TranAD: local windows of the sensor and four neighbours, trained on normal and benign-lag calibration windows; GDN: graph deviation score of the sensor, trained on clean training data. Run on Google Colab (T4 GPU, PyTorch 2.14, scikit-learn 1.6.1).
{\tiny\setlength{\tabcolsep}{2pt}
\begin{longtable}{llllccccccc}
\toprule
Scen. & Data & Det. & Seed & AUC & pAUC05 & FAR benign & Rec. delay & Rec. replay & Rec. FDI & F1 \\
\midrule\endhead
''' + '\n'.join(L4) + r'''
\bottomrule
\end{longtable}}
'''
    open(f'{OUT}/supp_tables.tex', 'w').write(tex)


if __name__ == '__main__':
    for f in (tab_main, tab_ablation, tab_robust, tab_episodes, tab_speed, tab_sens, impact_numbers, supp):
        try:
            f(); print('ok', f.__name__)
        except Exception as e:
            print('SKIP', f.__name__, type(e).__name__, e)
    json.dump(NUM, open('res/numbers.json', 'w'), indent=1)
