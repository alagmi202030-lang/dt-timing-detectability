import numpy as np, pandas as pd, matplotlib, os, sys
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, precision_recall_curve
OUT = 'figs'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titleweight': 'bold', 'savefig.dpi': 300, 'legend.fontsize': 7})
C = {'D0': '#7f7f7f', 'D1': '#bdbdbd', 'A1': '#56B4E9', 'A6': '#0072B2', 'A7': '#D55E00', 'D4': '#009E73', 'XC': '#CC79A7',
     'A2': '#E69F00', 'A3': '#F0E442', 'A4': '#999933', 'A5': '#88CCEE', 'AE': '#332288', 'A8': '#117733', 'A9': '#44AA99', 'US': '#882255'}
LAB = {'D0': 'D0 residual threshold', 'A1': 'D3v value only (A1)', 'A6': 'D3 w/o reported latency (A6)', 'A7': 'D3 full (A7)',
       'D4': 'D4 fusion', 'XC': 'XC cross-correlation lag', 'D1': 'D1 Isolation Forest', 'A8': 'A8 data only (no metadata)'}
DS = {'pems-bay': 'PEMS-BAY', 'metr-la': 'METR-LA'}
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', dpi=170); plt.close(fig)

# ---------------- Fig. 1 architecture and threat model
def fig_arch():
    fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.set_xlim(0, 112); ax.set_ylim(0, 46); ax.axis('off')
    def box(x, y, w, h, t, fc='#f2f2f2', ec='#555', bold=False, fs=6.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.1', fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.2)
    def arr(a, b, c='#333', ls='-'):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=0.9, color=c, linestyle=ls))
    ax.add_patch(FancyBboxPatch((0.5, 20), 25, 24, boxstyle='round,pad=0.3', fc='#fafafa', ec='#bbb', lw=0.6, ls='--'))
    ax.text(13, 42.3, 'Physical layer', ha='center', fontsize=7, color='#666')
    box(2, 30, 21, 9, 'Loop detectors /\nIoT sensors\n(speed, timestamp)')
    box(2, 21.5, 21, 6.5, 'Edge gateway\n(arrival time)', fs=6.5)
    box(31, 26, 19, 11, 'Wireless / backhaul\nnetwork\nbenign latency,\njitter, loss')
    box(57, 26, 18, 11, 'Received stream\n+ reported latency\n(arrival − sensor\ntimestamp)')
    box(81, 33, 29, 9, 'Neighbour-based twin\n(state estimate per sensor)')
    box(81, 19, 29, 11, 'Features: value residuals,\ndata-level lag, lag gap,\nCUSUM, history match')
    box(81, 4, 29, 11, 'Detector at fixed\nfalse-alarm target\n→ alarm / operator', fc='#fbe3d5', ec='#D55E00', bold=True)
    box(31, 3, 44, 13, 'Adversary (one or several sensors):\nforged delay (stale data, rewritten timestamps)\nreplay of earlier days  ·  false data injection (ramp)\n'
        'may coincide with honest congestion', fc='#fde8e8', ec='#c0392b', fs=6.4)
    arr((12.5, 30), (12.5, 28.3)); arr((23.3, 25), (31, 30)); arr((50.3, 31.5), (57, 31.5)); arr((75.3, 34), (81, 37))
    arr((75.3, 29), (81, 25)); arr((95.5, 33), (95.5, 30.3)); arr((95.5, 19), (95.5, 15.3))
    arr((53, 16.3), (40, 25.7), c='#c0392b', ls='--'); arr((60, 16.3), (64, 25.7), c='#c0392b', ls='--')
    ax.text(76.5, 0.5, 'reported latency is trusted only if\ntimestamps are authenticated', fontsize=6.2, color='#c0392b', ha='left', style='italic')
    save(fig, 'fig1_architecture')

# ---------------- Fig. 2 scenario illustration (real data, injected impairments)
def fig_scen():
    sys.path.insert(0, '.')
    from dtsync import Experiment, Cfg, NAMES
    ex = Experiment(Cfg(data='pems-bay', seed=42)); ex.build()
    i = 0; lab = ex.LAB[:, i]; t0 = ex.n_cal
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 1.9), sharey=False)
    for ax, k in zip(axs, (1, 2, 3, 4)):
        st = np.flatnonzero((lab[t0:] == k) & (np.r_[0, lab[t0:-1]] != k))
        # choose an episode during a traffic change (largest true variation)
        best = max(st[:40], key=lambda s: np.ptp(ex.Z[t0 + s:t0 + s + 60, i]))
        s = t0 + best; a, b = s - 24, s + 84
        tt = (np.arange(a, b) - s) * 5 / 60
        mph = lambda v: v * ex.sd[i] + ex.mu[i]
        ax.plot(tt, mph(ex.Z[a:b, i]), color='#222', lw=1.0, label='true state')
        ax.plot(tt, mph(ex.R[a:b, i]), color=C['A7'], lw=1.0, ls='--', label='received by twin')
        e = np.flatnonzero(lab[s:b] != k); end = (e[0] if len(e) else b - s) * 5 / 60
        ax.axvspan(0, end, color='#fde8e8' if k > 1 else '#e8f1fb', lw=0)
        ax.set_title(['', '(a) Benign lag', '(b) Forged delay', '(c) Replay', '(d) FDI ramp'][k], loc='left')
        ax.set_xlabel('Hours from episode start'); ax.grid(lw=0.3, alpha=0.5)
    axs[0].set_ylabel('Speed (mph)'); axs[0].legend(frameon=False, loc='lower left', fontsize=6.3)
    fig.tight_layout(); save(fig, 'fig2_scenarios')

# ---------------- Fig. 3 ablation and attacks during congestion
def fig_ablation():
    S1 = pd.read_csv('res/S1_main.csv'); S3 = pd.read_csv('res/S3_congattack.csv'); S3b = pd.read_csv('res/S3b_congattack_train.csv')
    keys = ['A1 value residuals', 'A2 reported latency', 'A3 data-level lag', 'A4 value + reported latency', 'A5 value + lag gap',
            'A6 full without reported latency', 'A7 full (D3)', 'A8 data only (no metadata, no hold)']
    short = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8']
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.3))
    for r, data in enumerate(('pems-bay', 'metr-la')):
        def m(D, col, cond=None):
            d = D[(D.target == 0.01) & (D.data == data)]
            return [d[d.detector == k][col].mean() for k in keys], [d[d.detector == k][col].std() for k in keys]
        x = np.arange(len(keys))
        v, s = m(S1, 'FAR_benign'); axs[r, 0].bar(x, v, yerr=s, color=[C[k[:2]] for k in keys], error_kw=dict(lw=.6, capsize=1.5))
        [axs[r, 0].text(xi, 0.0003, '0', ha='center', fontsize=6.5) for xi, vv in zip(x, v) if vv == 0]
        axs[r, 0].axhline(0.01, ls='--', lw=.7, color='#444'); axs[r, 0].set_ylabel(f'{DS[data]}\nFAR (benign lag)')
        v, s = m(S1, 'recall_FDI'); axs[r, 1].bar(x, v, yerr=s, color=[C[k[:2]] for k in keys], error_kw=dict(lw=.6, capsize=1.5))
        axs[r, 1].set_ylabel('FDI recall')
        a1, _ = m(S1, 'AUC'); a3, _ = m(S3, 'AUC'); a3b, _ = m(S3b, 'AUC'); w = .27
        axs[r, 2].bar(x - w, a1, w, color='#bbbbbb', label='main'); axs[r, 2].bar(x, a3, w, color='#c0392b', label='attacks in congestion (unseen)')
        axs[r, 2].bar(x + w, a3b, w, color='#f1948a', label='attacks in congestion (in training)')
        axs[r, 2].set_ylim(0.35, 0.85); axs[r, 2].axhline(0.5, lw=.6, color='#444', ls=':'); axs[r, 2].set_ylabel('AUC')
        for ax in axs[r]:
            ax.set_xticks(x); ax.set_xticklabels(short if r == 1 else [''] * len(x), fontsize=7); ax.grid(axis='y', lw=.3, alpha=.5); ax.set_axisbelow(True)
    axs[0, 0].set_title('(a) False alarms on benign lag', loc='left'); axs[0, 1].set_title('(b) FDI recall', loc='left')
    axs[0, 2].set_title('(c) AUC by scenario', loc='left'); axs[0, 2].legend(frameon=False, fontsize=6, loc='upper left')
    fig.tight_layout(); save(fig, 'fig3_ablation')

# ---------------- Fig. 4 ROC and PR curves (seed 42)
def fig_curves():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for c_, data in enumerate(('pems-bay', 'metr-la')):
        z = np.load(f'res/scores_{data}_s42.npz'); y = z['y'] >= 2
        for k, key in (('D0', 'D0'), ('A1', 'A1'), ('A8', 'A8'), ('A6', 'A6'), ('A7', 'A7'), ('D4', 'D4'), ('XC', 'XC')):
            s = z[key]; fpr, tpr, _ = roc_curve(y, s); p, r, _ = precision_recall_curve(y, s)
            axs[0, c_].plot(fpr, tpr, color=C[k], lw=1.1, label=LAB[k]); axs[1, c_].plot(r, p, color=C[k], lw=1.1)
        axs[0, c_].plot([0, 1], [0, 1], ':', color='#999', lw=.7); axs[0, c_].set_title(f'ROC – {DS[data]}', loc='left')
        axs[0, c_].set_xlabel('False-alarm rate'); axs[0, c_].set_ylabel('Recall (all attacks)')
        axs[1, c_].axhline(y.mean(), ls=':', color='#999', lw=.7); axs[1, c_].set_title(f'Precision–recall – {DS[data]}', loc='left')
        axs[1, c_].set_xlabel('Recall'); axs[1, c_].set_ylabel('Precision')
        ins = axs[0, c_].inset_axes([0.5, 0.08, 0.46, 0.42])
        for k, key in (('D0', 'D0'), ('A1', 'A1'), ('A8', 'A8'), ('A6', 'A6'), ('A7', 'A7'), ('XC', 'XC')):
            fpr, tpr, _ = roc_curve(y, z[key]); ins.plot(fpr, tpr, color=C[k], lw=1)
        ins.set_xlim(0, 0.05); ins.set_ylim(0, 0.35); ins.tick_params(labelsize=5.5); ins.set_title('FAR ≤ 5%', fontsize=6)
        for ax in axs[:, c_]: ax.grid(lw=.3, alpha=.5)
    axs[0, 0].legend(frameon=False, fontsize=6, loc='upper left')
    fig.tight_layout(); save(fig, 'fig4_roc_pr')

# ---------------- Fig. 5 recall versus false-alarm target
def fig_far():
    R = pd.read_csv('res/S1_main.csv')
    g = R.groupby(['data', 'detector', 'target'])[['FAR_nonattack', 'recall_delay', 'recall_replay', 'recall_FDI']].mean().reset_index()
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.1), sharex=True)
    for r, data in enumerate(('pems-bay', 'metr-la')):
        for c_, att in enumerate(('delay', 'replay', 'FDI')):
            ax = axs[r, c_]
            for k, name in (('D0', 'D0 residual threshold'), ('A1', 'A1 value residuals'), ('A8', 'A8 data only (no metadata, no hold)'), ('A6', 'A6 full without reported latency'), ('A7', 'A7 full (D3)'), ('XC', 'XC value + xcorr lag gap')):
                d = g[(g.data == data) & (g.detector == name)].sort_values('target')
                ax.plot(d.FAR_nonattack * 100, d[f'recall_{att}'], marker='o', ms=2.5, color=C[k], lw=1, label=LAB[k])
            ax.set_xscale('log'); ax.set_title(f'{att.capitalize() if att != "FDI" else "FDI"} – {DS[data]}', loc='left'); ax.grid(lw=.3, alpha=.5)
            if r == 1: ax.set_xlabel('Achieved test FAR (%)')
            if c_ == 0: ax.set_ylabel('Recall')
    axs[0, 2].legend(frameon=False, fontsize=6)
    fig.tight_layout(); save(fig, 'fig5_recall_far')

# ---------------- Fig. 6 impact-stratified (all bands)
def fig_impact():
    I = pd.read_csv('res/S1_main_impact.csv'); I = I[I.metric == 'mean']
    bands = ['<0.25', '0.25-0.5', '0.5-1', '>=1']; bl = ['<0.25', '0.25–0.5', '0.5–1', '≥1']
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.2), sharey=True)
    for r, data in enumerate(('pems-bay', 'metr-la')):
        for c_, att in enumerate(('delay', 'replay', 'FDI')):
            ax = axs[r, c_]; d = I[(I.data == data) & (I.attack == att)]
            agg = d.groupby('band')[['share', 'D0 residual threshold', 'A1 value residuals', 'A8 data only (no metadata, no hold)', 'A7 full (D3)']].mean().reindex(bands)
            n = d.groupby('band').n.sum().reindex(bands)
            x = np.arange(4); w = .2
            for j, (k, nm) in enumerate((('D0', 'D0 residual threshold'), ('A1', 'A1 value residuals'), ('A8', 'A8 data only (no metadata, no hold)'), ('A7', 'A7 full (D3)'))):
                ax.bar(x + (j - 1.5) * w, agg[nm].values, w, color=C[k], label=LAB[k])
            for xi, (sh, nn) in enumerate(zip(agg.share.values, n.values)):
                ax.text(xi, 0.68, f'{sh:.0%}\nn={int(nn):,}' if nn > 0 else 'n=0', ha='center', fontsize=5.6, color='#444')
            ax.set_xticks(x); ax.set_xticklabels(bl, fontsize=6.5); ax.set_ylim(0, 0.78); ax.grid(axis='y', lw=.3, alpha=.5); ax.set_axisbelow(True)
            ax.set_title(f'{att.capitalize() if att != "FDI" else "FDI"} – {DS[data]}', loc='left')
            if r == 1: ax.set_xlabel('Mean distortion of the window (σ)')
            if c_ == 0: ax.set_ylabel('Recall at 1% target')
    axs[0, 0].legend(frameon=False, fontsize=6, loc='center left')
    fig.tight_layout(); save(fig, 'fig6_impact')

# ---------------- Fig. 7 delay size and Fig. 8 detection latency
def fig_delay_latency():
    I = pd.read_csv('res/S1_main_impact.csv'); B = I[I.metric == 'bydelay']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, data in zip(axs, ('pems-bay', 'metr-la')):
        for k, nm in (('D0', 'D0 residual threshold'), ('A1', 'A1 value residuals'), ('A8', 'A8 data only (no metadata, no hold)'), ('A7', 'A7 full (D3)'), ('D4', 'D4 unsupervised fusion')):
            g = B[(B.data == data) & (B.detector == nm)].groupby('k').recall.agg(['mean', 'std'])
            ax.errorbar(g.index * 5, g['mean'], yerr=g['std'], color=C[k], marker='o', ms=2.5, lw=1, capsize=1.5, label=LAB[k])
        ax.set_title(DS[data], loc='left'); ax.set_xlabel('Delay (min)'); ax.grid(lw=.3, alpha=.5)
    axs[0].set_ylabel('Recall of delay windows'); axs[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); save(fig, 'fig7_delay_size')
    L = pd.read_csv('res/S1_main_latency.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for ax, data in zip(axs, ('pems-bay', 'metr-la')):
        pos = 0; ticks = []
        for att in ('delay', 'replay', 'FDI'):
            for j, (k, nm) in enumerate((('D0', 'D0 residual threshold'), ('A1', 'A1 value residuals'), ('A8', 'A8 data only (no metadata, no hold)'), ('A7', 'A7 full (D3)'))):
                d = L[(L.data == data) & (L.attack == att) & (L.detector == nm)].delay_min
                det = d.dropna() / 60
                bp = ax.boxplot(det, positions=[pos], widths=.6, patch_artist=True, showfliers=False)
                for b in bp['boxes']: b.set_facecolor(C[k]); b.set_alpha(.85)
                for med in bp['medians']: med.set_color('black')
                ax.text(pos, 8.25, f'{d.notna().mean():.0%}', ha='center', fontsize=5.5)
                pos += 1
            ticks.append(pos - 2.5); pos += .8
        ax.set_xticks(ticks); ax.set_xticklabels(['Delay', 'Replay', 'FDI']); ax.set_ylim(0, 8.8)
        ax.set_title(f'{DS[data]} (top: share of episodes detected within 8 h)', loc='left', fontsize=7.5); ax.grid(axis='y', lw=.3, alpha=.5)
    axs[0].set_ylabel('Time to first alarm (h)')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C[k], label=LAB[k]) for k in ('D0', 'A1', 'A8', 'A7')], frameon=False, fontsize=6.5, ncol=4, loc='lower center', bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(); save(fig, 'fig8_latency')

# ---------------- Fig. 9 speed versus accuracy (window lengths)
def fig_speed():
    cfg = [('S11_W6_L12', 'W=30 min, Wℓ=1 h'), ('S11_W6_L24', 'W=30 min, Wℓ=2 h'), ('S11_W12_L24', 'W=1 h, Wℓ=2 h'), ('S1_main', 'W=1 h, Wℓ=4 h (default)')]
    mk = ['v', '^', 's', 'o']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for ax, data in zip(axs, ('pems-bay', 'metr-la')):
        for (sc, lab), m in zip(cfg, mk):
            L = pd.read_csv(f'res/{sc}_latency.csv'); R = pd.read_csv(f'res/{sc}.csv')
            for k, nm in (('A7', 'A7 full (D3)'), ('A8', 'A8 data only (no metadata, no hold)')):
                l = L[(L.data == data) & (L.detector == nm) & (L.attack == 'FDI')]
                x = l.delay_min.median() / 60; y = l.delay_min.notna().mean()
                ax.scatter(x, y, marker=m, s=34, color=C[k], edgecolor='black', lw=.4, label=f'{LAB[k]} – {lab}' if data == 'pems-bay' else None)
        for k, nm in (('A7', 'A7 full (D3)'), ('A8', 'A8 data only (no metadata, no hold)')):
            pts = []
            for sc, _ in cfg:
                L = pd.read_csv(f'res/{sc}_latency.csv'); l = L[(L.data == data) & (L.detector == nm) & (L.attack == 'FDI')]
                pts.append((l.delay_min.median() / 60, l.delay_min.notna().mean()))
            ax.plot(*zip(*pts), color=C[k], lw=.7, alpha=.6)
        ax.set_title(DS[data], loc='left'); ax.set_xlabel('Median time to first alarm, FDI episodes (h)'); ax.grid(lw=.3, alpha=.5)
    axs[0].set_ylabel('FDI episodes detected within 8 h')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=5.6, ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(); save(fig, 'fig9_speed_accuracy')

# ---------------- Fig. 10 realistic network: benign-lag FAR and AUC, simple vs realistic network
def fig_net():
    sc = [('S1_main', 'S1 simple'), ('S3_congattack', 'S3 simple, attacks\nin congestion'), ('S9_realnet', 'S9 realistic'), ('S9c_realnet_congattack', 'S9c realistic, attacks\nin congestion')]
    keys = [('D0', 'D0 residual threshold'), ('A2', 'A2 reported latency'), ('A8', 'A8 data only (no metadata, no hold)'), ('A6', 'A6 full without reported latency'), ('A7', 'A7 full (D3)')]
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.0))
    for r, data in enumerate(('pems-bay', 'metr-la')):
        x = np.arange(len(sc)); w = .16
        for j, (k, nm) in enumerate(keys):
            far = []; auc = []
            for s, _ in sc:
                R = pd.read_csv(f'res/{s}.csv'); d = R[(R.target == 0.01) & (R.data == data) & (R.detector == nm)]
                far.append(d.FAR_benign.mean() * 100); auc.append(d.AUC.mean())
            axs[r, 0].bar(x + (j - 2) * w, far, w, color=C[k], label=k if k != 'A7' else 'D3 (A7)')
            axs[r, 1].bar(x + (j - 2) * w, auc, w, color=C[k])
        axs[r, 0].axhline(1, ls='--', lw=.7, color='#444'); axs[r, 0].set_ylabel(f'{DS[data]}\nFAR benign lag (%)')
        axs[r, 1].set_ylim(0.35, 0.9); axs[r, 1].axhline(0.5, ls=':', lw=.6, color='#444'); axs[r, 1].set_ylabel('AUC')
        for ax in axs[r]:
            ax.set_xticks(x); ax.set_xticklabels([l for _, l in sc] if r == 1 else [''] * len(sc), fontsize=6); ax.grid(axis='y', lw=.3, alpha=.5); ax.set_axisbelow(True)
    axs[0, 0].set_title('(a) False alarms on benign lag', loc='left'); axs[0, 1].set_title('(b) AUC', loc='left')
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6.5, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(); save(fig, 'fig10_network')

if __name__ == '__main__':
    which = sys.argv[1:] or ['arch', 'scen', 'ablation', 'curves', 'far', 'impact', 'dl', 'speed', 'net']
    f = dict(arch=fig_arch, scen=fig_scen, ablation=fig_ablation, curves=fig_curves, far=fig_far, impact=fig_impact, dl=fig_delay_latency, speed=fig_speed, net=fig_net)
    for w in which: f[w](); print('done', w)
