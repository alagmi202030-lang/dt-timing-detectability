"""DT synchronisation attacks – experiments v6 (second revision).

v6 adds: realistic network model (background jitter, time-varying latency within episodes,
Gilbert-Elliott burst loss, time-varying forged delay), a nonlinear graph twin (MLP on
neighbour and 2-hop diffusion inputs), episode-level false-alarm statistics, and fixes the
impact binning (windows with exactly zero distortion were dropped by pd.cut in v5).


Same pipeline as Experiments v4 (DT_Sync_Experiments_v4.ipynb) with:
  * vectorised feature extraction (numerically identical definitions),
  * causal preprocessing option and training-only sensor selection,
  * feature ablations A1–A7, a cross-correlation timing baseline,
  * attacks during honest congestion, coordinated multi-sensor attacks,
  * multi-threshold evaluation, PR/pAUC, alarm counts, detection latency,
  * extra impact metrics and per-stage timing.
All randomness is seeded. numpy / pandas / scikit-learn only.
"""
import numpy as np, pandas as pd, time, os, json, resource
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

DATA_DIR = os.environ.get('DTSYNC_DATA', '/mnt/user-data/uploads/Academic_AI/02_Research_Assistant/Colab_Experiments')
EXTERNAL_TWIN = None   # factory f(experiment) -> object with .predict(R) (T x N); used when cfg.twin == 'external'
SHAPES = {'metr-la': ((34272, 207), '2012-03-01'), 'pems-bay': ((52116, 325), '2017-01-01')}
DAY = 288
NAMES = {0: 'normal', 1: 'benign lag', 2: 'delay', 3: 'replay', 4: 'FDI'}
TARGETS = [0.001, 0.005, 0.01, 0.02, 0.05]


def read_h5(name):
    """Read the DCRNN pandas 'fixed' HDF5 file without PyTables (index int64 ns, then float64 block)."""
    (T, N), t0 = SHAPES[name]
    b = open(os.path.join(DATA_DIR, name + '.h5'), 'rb').read()
    pos = b.find(np.int64(np.datetime64(t0, 'ns').astype(np.int64)).tobytes())
    idx = np.frombuffer(b, '<i8', T, pos)
    X = np.frombuffer(b, '<f8', T * N, pos + T * 8).reshape(T, N).copy()
    assert idx[1] - idx[0] == 300 * 10**9 and np.isfinite(X).all() and X.min() >= 0
    return pd.DataFrame(X, index=pd.to_datetime(idx))


class Cfg:
    def __init__(self, **kw):
        self.data = 'pems-bay'; self.seed = 42; self.n_sensors = 50; self.k_neigh = 4
        self.W = 12; self.stride = 3; self.max_lag = 12; self.w_lag = 48; self.cusum_k = 0.6
        self.benign_cal_max = 4; self.benign_test_max = 4
        self.preproc = 'causal'        # 'v4' (two-sided interpolation) or 'causal' (forward fill)
        self.select = 'train'          # 'v4' (full-period variance), 'train', 'random', 'lowvar', 'midvar', 'all'
        self.p_cong_attack = 0.0       # prob. that a TEST attack episode happens during honest congestion
        self.p_cong_attack_cal = 0.0   # same for calibration
        self.coord = 0                 # number of neighbours attacked together with the target (test only)
        self.twin = 'ridge'            # 'ridge' (v4) or 'ridge_rich' (K=8 neighbours, 3 lags)
        self.cong_mph = 40.0           # congestion threshold for the operational impact metric
        self.gb = {}                   # extra HistGradientBoosting parameters (sensitivity analysis)
        self.net = 'simple'            # 'simple' (v5) or 'real' (jitter, variable latency, burst loss)
        self.__dict__.update(kw)


def load(cfg):
    df = read_h5(cfg.data)
    df = df.replace(0, np.nan)
    if cfg.preproc == 'v4':
        df = df.interpolate(limit_direction='both')
    else:
        df = df.ffill().bfill()   # causal: last valid value (bfill only for leading gap)
    T = len(df); n_tr = int(0.5 * T)
    if cfg.select == 'v4':
        cols = df.var().sort_values(ascending=False).index[:cfg.n_sensors]
    elif cfg.select == 'all':
        cols = df.columns
    else:
        v = df.iloc[:n_tr].var().sort_values(ascending=False)
        if cfg.select == 'train':
            cols = v.index[:cfg.n_sensors]
        elif cfg.select == 'lowvar':
            cols = v.index[-cfg.n_sensors:]
        elif cfg.select == 'midvar':
            m = len(v) // 2; cols = v.index[m - cfg.n_sensors // 2: m - cfg.n_sensors // 2 + cfg.n_sensors]
        elif cfg.select == 'random':
            cols = np.random.default_rng(cfg.seed + 1000).choice(df.columns, cfg.n_sensors, replace=False)
    return df[cols].values.astype(float)


def smooth_cols(A, k=3):
    return pd.DataFrame(A).rolling(k, center=True, min_periods=1).mean().values


def lagged(A, l):
    """A shifted forward by l rows (row t holds A[t-l]); first l rows repeat A[0]."""
    if l == 0: return A
    return np.vstack([np.repeat(A[:1], l, 0), A[:-l]])


def win_sum2(A, W):
    c = np.concatenate([np.zeros((1, A.shape[1])), np.cumsum(A, 0)], 0)   # c[t] = sum_{s<t}
    S = np.full(A.shape, np.nan)
    S[W:] = c[W:len(A)] - c[:len(A) - W]
    return S


class Experiment:
    def __init__(self, cfg):
        self.cfg = cfg; c = cfg
        t0 = time.time()
        X = load(c); self.Xraw = X
        self.T, self.N = X.shape; T = self.T
        self.n_tr = int(0.5 * T); self.n_cal = int(0.65 * T)
        mu, sd = X[:self.n_tr].mean(0), X[:self.n_tr].std(0) + 1e-6
        self.mu, self.sd = mu, sd
        self.Z = (X - mu) / sd
        Cm = np.corrcoef(self.Z[:self.n_tr].T); np.fill_diagonal(Cm, -np.inf)
        kk = 8 if c.twin in ('ridge_rich', 'graph_mlp') else c.k_neigh
        self.NB = np.argsort(-Cm, axis=1)[:, :kk]
        self.nlags = 3 if c.twin in ('ridge_rich', 'graph_mlp') else 2
        if c.twin == 'external':
            self.ext = EXTERNAL_TWIN(self)
        elif c.twin == 'graph_mlp':
            # 2-hop diffusion: correlation-weighted mean of neighbours-of-neighbours, excluding i and its direct neighbours
            Wc = np.where(np.isfinite(Cm), np.clip(Cm, 0, None), 0.0)
            self.H2 = []
            for i in range(self.N):
                s2 = set(np.concatenate([self.NB[j] for j in self.NB[i]])) - set(self.NB[i]) - {i}
                s2 = np.array(sorted(s2)); w = Wc[i, s2] + 1e-6; self.H2.append((s2, w / w.sum()))
            from sklearn.neural_network import MLPRegressor
            self.twins = [MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=0)
                          .fit(self.design(self.Z[:self.n_tr], i)[self.nlags:], self.Z[self.nlags:self.n_tr, i]) for i in range(self.N)]
        else:
            self.twins = [Ridge(alpha=1.0).fit(self.design(self.Z[:self.n_tr], i)[self.nlags:], self.Z[self.nlags:self.n_tr, i])
                          for i in range(self.N)]
        P = self.predict(self.Z)
        self.twin_rmse = float(np.sqrt(np.mean((P[self.n_tr:] - self.Z[self.n_tr:]) ** 2)))
        self.noise_sd = np.std(self.Z[:self.n_tr] - smooth_cols(self.Z[:self.n_tr]), axis=0)
        self.timing = {'load_fit_s': time.time() - t0}

    def design(self, Zr, i):
        nb = Zr[:, self.NB[i]]
        if self.cfg.twin == 'graph_mlp':
            s2, w = self.H2[i]; nb = np.hstack([nb, (Zr[:, s2] @ w)[:, None]])
        return np.hstack([lagged(nb, l) for l in range(self.nlags)])

    def predict(self, R):
        if self.cfg.twin == 'external': return self.ext.predict(R)
        return np.column_stack([self.twins[i].predict(self.design(R, i)) for i in range(self.N)])

    # ------------------------------------------------------------------ simulation
    def simulate(self, start, stop, seed, test):
        if self.cfg.net == 'real': return self.simulate_real(start, stop, seed, test)
        c = self.cfg; r = np.random.default_rng(seed); Zs = self.Z; N = self.N
        R = Zs.copy(); lab = np.zeros(Zs.shape, int); rep = np.zeros(Zs.shape); kk = np.zeros(Zs.shape, int)
        cong = np.zeros(Zs.shape, bool)
        p_cong = c.p_cong_attack if test else c.p_cong_attack_cal
        episodes = []
        for i in range(N):
            t = start + r.integers(0, 100)
            while t < stop - 110:
                kind = r.choice([1, 1, 2, 3, 4]); e = min(t + r.integers(36, 97), stop)
                L = 0
                if kind == 1:
                    L = r.integers(1, (c.benign_test_max if test else c.benign_cal_max) + 1)
                elif r.random() < p_cong:        # attack during honest congestion: data are L late AND reported late
                    L = r.integers(1, (c.benign_test_max if test else c.benign_cal_max) + 1)
                base = Zs[t - L:e - L, i] if L else Zs[t:e, i]
                if kind == 1:
                    seg = base.copy()
                elif kind == 2:
                    k = r.integers(1, 13) if test else r.integers(2, 7)
                    seg = Zs[t - L - k:e - L - k, i].copy(); kk[t:e, i] = k
                elif kind == 3:
                    d = r.integers(1, 8)
                    if t - d * DAY - L < 0: d = 1
                    noisy = test or r.random() < 0.5
                    seg = Zs[t - d * DAY - L:e - d * DAY - L, i] + (r.normal(0, self.noise_sd[i], e - t) if noisy else 0)
                else:
                    b = (r.uniform(0.5, 0.9) if test else r.uniform(0.9, 1.5)) * r.choice([-1, 1])
                    seg = base + np.linspace(0, b, e - t)
                if L:   # packet loss under congestion (hold last value)
                    for u in range(1, e - t):
                        if r.random() < 0.05: seg[u] = seg[u - 1]
                    rep[t:e, i] = L; cong[t:e, i] = True
                R[t:e, i] = seg; lab[t:e, i] = kind
                episodes.append((i, t, e, kind))
                t = e + r.integers(60, 240)
        if test and c.coord > 0:   # coordinated attacks: copy each attack episode onto the target's top neighbours
            rc = np.random.default_rng(seed + 77)
            for (i, t, e, kind) in episodes:
                if kind < 2: continue
                for j in self.NB[i][:c.coord]:
                    if lab[t:e, j].max() > 0: continue      # do not overwrite another episode
                    if kind == 2:
                        k = kk[t:e, i].max(); R[t:e, j] = Zs[t - k:e - k, j]; kk[t:e, j] = k
                    elif kind == 3:
                        d = rc.integers(1, 8); R[t:e, j] = Zs[t - d * DAY:e - d * DAY, j] + rc.normal(0, self.noise_sd[j], e - t)
                    else:
                        b = (rc.uniform(0.5, 0.9)) * rc.choice([-1, 1]); R[t:e, j] = Zs[t:e, j] + np.linspace(0, b, e - t)
                    lab[t:e, j] = kind
        return R, lab, rep, kk, cong

    def simulate_real(self, start, stop, seed, test):
        """Sensor emits S (normal or manipulated); the network then delivers R[u] = S[u - L(u)] with burst loss.
        L(u): background jitter (Markov chain on {0,1,2}) everywhere; during congestion episodes a base latency
        plus a random-walk jitter. Loss: Gilbert-Elliott (bad state more likely during congestion); a lost
        sample is replaced by the last received value. Reported latency = L(u) (honest metadata).
        Forged delay uses a time-varying shift k(u). A fraction p_cong of attacks coincides with congestion."""
        c = self.cfg; r = np.random.default_rng(seed); Zs = self.Z; N = self.N; T = self.T
        S = Zs.copy(); lab = np.zeros(Zs.shape, int); kk = np.zeros(Zs.shape, int)
        cong = np.zeros(Zs.shape, bool); base = np.zeros(Zs.shape, int)
        p_cong = c.p_cong_attack if test else c.p_cong_attack_cal
        bmax = c.benign_test_max if test else c.benign_cal_max
        for i in range(N):
            t = start + r.integers(0, 100)
            while t < stop - 110:
                kind = r.choice([1, 1, 2, 3, 4]); e = min(t + r.integers(36, 97), stop)
                if kind == 1 or r.random() < p_cong:
                    cong[t:e, i] = True; base[t:e, i] = r.integers(1, bmax + 1)
                if kind == 2:
                    k = r.integers(1, 13) if test else r.integers(2, 7); ks = np.empty(e - t, int)
                    for u in range(e - t):
                        if r.random() < 0.1: k = int(np.clip(k + r.choice([-1, 1]), 1, 12))
                        ks[u] = k
                    S[t:e, i] = Zs[np.arange(t, e) - ks, i]; kk[t:e, i] = ks
                elif kind == 3:
                    d = r.integers(1, 8)
                    if t - d * DAY < 0: d = 1
                    S[t:e, i] = Zs[t - d * DAY:e - d * DAY, i] + r.normal(0, self.noise_sd[i], e - t) * (1 if (test or r.random() < 0.5) else 0)
                elif kind == 4:
                    b = (r.uniform(0.5, 0.9) if test else r.uniform(0.9, 1.5)) * r.choice([-1, 1])
                    S[t:e, i] = Zs[t:e, i] + np.linspace(0, b, e - t)
                lab[t:e, i] = kind
                t = e + r.integers(60, 240)
        R = Zs.copy(); REP = np.zeros(Zs.shape)
        P_bg = np.array([[0.95, 0.05, 0.0], [0.15, 0.80, 0.05], [0.0, 0.30, 0.70]])
        for i in range(N):
            bg = 0; jit = 0; bad = False; last = S[start - 1, i]
            U = r.random((stop - start, 4))
            for n, u in enumerate(range(start, stop)):
                cu = U[n, 0]; bg = 0 if cu < P_bg[bg, 0] else (1 if cu < P_bg[bg, 0] + P_bg[bg, 1] else 2)
                if cong[u, i]:
                    if U[n, 1] < 0.3: jit = int(np.clip(jit + (1 if U[n, 1] < 0.15 else -1), -1, 3))
                    L = max(1, base[u, i] + jit)
                else:
                    jit = 0; L = bg
                p_gb = 0.03 if cong[u, i] else 0.003
                bad = (U[n, 2] >= 0.25) if bad else (U[n, 2] < p_gb)
                lost = bad and U[n, 3] < 0.7
                v = last if lost else S[u - L, i]
                R[u, i] = v; last = v; REP[u, i] = L
        return R, lab, REP, kk, cong

    def build(self):
        c = self.cfg; T = self.T; s = c.seed
        R1, L1, P1, K1, C1 = self.simulate(self.n_tr, self.n_cal, s + 1, False)
        R2, L2, P2, K2, C2 = self.simulate(self.n_cal, T, s + 2, True)
        R = self.Z.copy(); R[self.n_tr:self.n_cal] = R1[self.n_tr:self.n_cal]; R[self.n_cal:] = R2[self.n_cal:]
        LAB = np.zeros((T, self.N), int); LAB[self.n_tr:self.n_cal] = L1[self.n_tr:self.n_cal]; LAB[self.n_cal:] = L2[self.n_cal:]
        REP = np.zeros((T, self.N)); REP[self.n_tr:self.n_cal] = P1[self.n_tr:self.n_cal]; REP[self.n_cal:] = P2[self.n_cal:]
        KD = np.zeros((T, self.N), int); KD[self.n_tr:self.n_cal] = K1[self.n_tr:self.n_cal]; KD[self.n_cal:] = K2[self.n_cal:]
        CG = np.zeros((T, self.N), bool); CG[self.n_tr:self.n_cal] = C1[self.n_tr:self.n_cal]; CG[self.n_cal:] = C2[self.n_cal:]
        self.R, self.LAB, self.REP, self.KD, self.CG = R, LAB, REP, KD, CG
        t0 = time.time()
        self.feats()
        self.timing['features_s'] = time.time() - t0

    # ------------------------------------------------------------------ features (vectorised v4 definitions)
    def feats(self):
        c = self.cfg; R = self.R; N, T = self.N, self.T; W, WL, ML = c.W, c.w_lag, c.max_lag
        P = self.predict(R); res = R - P
        Rs, Ps = smooth_cols(R), smooth_cols(P)
        wfull = np.abs(np.diff(Ps, axis=0, prepend=Ps[:1]))
        errs = np.stack([win_sum2(wfull * (Rs - lagged(Ps, l)) ** 2, WL) for l in range(ML + 1)], 0)   # (L,T,N)
        errs_u = np.stack([win_sum2((Rs - lagged(Ps, l)) ** 2, WL) for l in range(ML + 1)], 0)         # unweighted (xcorr baseline)
        absr = np.abs(res)
        r_mean = win_sum2(absr, W) / W
        r_sq = win_sum2(res ** 2, W) / W; r_m = win_sum2(res, W) / W
        r_std = np.sqrt(np.maximum(r_sq - r_m ** 2, 0))
        r_max = pd.DataFrame(absr).rolling(W).max().shift(1).values
        hm = np.min(np.stack([win_sum2(np.abs(R - lagged(R, d * DAY)), W) / W for d in range(1, 8)]), 0)
        rep_lat = win_sum2(self.REP, WL) / WL
        # hold in v4: mean(diff(R[t-W:t])==0) over W-1 diffs, i.e. diffs at s=t-W+1..t-1
        hold = np.full((T, N), np.nan); dd = np.vstack([np.zeros((1, N)), (np.diff(R, axis=0) == 0).astype(float)])
        cs = np.concatenate([np.zeros((1, N)), np.cumsum(dd, 0)], 0)
        hold[W:] = (cs[W:T] - cs[1:T - W + 1]) / (W - 1)
        Xdev = np.abs(R - self.Z); mph_r = R * self.sd + self.mu; mph_z = self.Z * self.sd + self.mu
        cflip = ((mph_r < c.cong_mph) != (mph_z < c.cong_mph)).astype(float)
        imp_mean = win_sum2(Xdev, W) / W
        imp_max = pd.DataFrame(Xdev).rolling(W).max().shift(1).values
        imp_flip = win_sum2(cflip, W) / W
        tmin = WL + ML + 7 * DAY
        ts = np.arange(tmin, T, c.stride)
        lab = self.LAB; KD = self.KD
        rows = []
        for i in range(N):
            e = errs[:, ts, i]; lh = np.argmin(e, 0); gain = 1 - e[lh, np.arange(len(ts))] / (e[0] + 1e-9)
            eu = errs_u[:, ts, i]; lu = np.argmin(eu, 0)
            ylab = np.array([np.bincount(lab[t - W:t, i], minlength=5).argmax() for t in ts])
            kmax = np.array([KD[t - W:t, i].max() for t in ts])
            cg = np.array([self.CG[t - W:t, i].mean() > 0.5 for t in ts])
            rows.append(pd.DataFrame(dict(i=i, t=ts, y=ylab, k=kmax, cong=cg,
                r_mean=r_mean[ts, i], r_max=r_max[ts, i], r_std=r_std[ts, i], lag_hat=lh, gain=gain,
                activity=wfull_sum(wfull, ts, i, WL), hist_match=hm[ts, i], rep_lat=rep_lat[ts, i], hold=hold[ts, i],
                lag_xc=lu, impact=imp_mean[ts, i], impact_max=imp_max[ts, i], impact_cum=imp_mean[ts, i] * W,
                impact_flip=imp_flip[ts, i])))
        F = pd.concat(rows, ignore_index=True)
        cal = (F.t >= self.n_tr) & (F.t < self.n_cal); te = F.t >= self.n_cal
        F_cal, F_te = F[cal].copy(), F[te].copy()
        act_med = F_cal.groupby('i').activity.median()
        for F_ in (F_cal, F_te):
            F_['act_rel'] = F_.activity.values / (act_med.loc[F_.i].values + 1e-9)
            F_['active'] = F_.act_rel >= 1.0
        base = F_cal[F_cal.active].groupby('i')[['lag_hat']].median().join(F_cal.groupby('i')[['gain', 'hist_match']].median())
        base_xc = F_cal.groupby('i')[['lag_xc']].median()
        for F_ in (F_cal, F_te):
            b = base.loc[F_.i].values
            F_['lag_dev'] = np.where(F_.active, F_.lag_hat.values - b[:, 0], 0.0)
            F_['gap_dev'] = np.where(F_.active, F_.lag_dev - F_.rep_lat, 0.0)
            F_['gain_dev'] = F_.gain.values - b[:, 1]
            F_['hist_rel'] = F_.hist_match.values / (b[:, 2] + 1e-9)
            F_['xc_dev'] = F_.lag_xc.values - base_xc.loc[F_.i].values[:, 0]
            F_['xc_gap'] = F_.xc_dev - F_.rep_lat
            F_.sort_values(['i', 't'], inplace=True)
            gap_act = F_.gap_dev.where(F_.active)
            F_['gap_avg'] = gap_act.groupby(F_.i).transform(lambda s: s.rolling(16, min_periods=3).median()).fillna(0)
            F_['xc_avg'] = F_.xc_gap.groupby(F_.i).transform(lambda s: s.rolling(16, min_periods=3).median()).fillna(0)
            cs_ = []
            for _, g in F_.groupby('i', sort=False):
                cc = 0.0
                for v, a in zip(g.gap_dev.values, g.active.values):
                    if a: cc = min(30.0, max(0.0, cc + (1.0 if v >= 2 else -c.cusum_k)))
                    cs_.append(cc)
            F_['cusum'] = cs_
            F_.reset_index(drop=True, inplace=True)
        self.F_cal, self.F_te = F_cal, F_te


def wfull_sum(wfull, ts, i, WL):
    c = np.concatenate([[0.0], np.cumsum(wfull[:, i])])
    return c[ts] - c[ts - WL]


VALUE = ['r_mean', 'r_max', 'r_std']
TIMING = VALUE + ['lag_dev', 'gap_dev', 'gap_avg', 'cusum', 'gain_dev', 'act_rel', 'hist_rel', 'rep_lat', 'hold']
FSETS = {
    'A1 value residuals': VALUE,
    'A2 reported latency': ['rep_lat'],
    'A3 data-level lag': ['lag_dev', 'gain_dev', 'act_rel'],
    'A4 value + reported latency': VALUE + ['rep_lat'],
    'A5 value + lag gap': VALUE + ['gap_dev', 'gap_avg', 'cusum'],
    'A6 full without reported latency': [f for f in TIMING if f != 'rep_lat'],
    'A7 full (D3)': TIMING,
    'XC value + xcorr lag gap': VALUE + ['xc_dev', 'xc_gap', 'xc_avg', 'rep_lat'],
    'A8 data only (no metadata, no hold)': VALUE + ['lag_dev', 'gain_dev', 'act_rel', 'hist_rel'],
    'A9 data only + hold': VALUE + ['lag_dev', 'gain_dev', 'act_rel', 'hist_rel', 'hold'],
}


def evaluate(ex, with_ablation=True):
    c = ex.cfg; F_cal, F_te = ex.F_cal, ex.F_te
    cut = F_cal.t.quantile(2 / 3); fit_m = (F_cal.t <= cut).values; val_m = ~fit_m
    yv = F_cal.y.values[val_m]; y = F_te.y.values
    scores, tt = {}, {}
    scores['D0 residual threshold'] = (F_cal.r_max.values[val_m], F_te.r_max.values)
    t0 = time.time()
    iso = IsolationForest(random_state=c.seed).fit(F_cal.loc[fit_m & np.isin(F_cal.y, [0, 1]), VALUE])
    scores['D1 IForest (value)'] = (-iso.score_samples(F_cal.loc[val_m, VALUE]), -iso.score_samples(F_te[VALUE]))
    sets = dict(FSETS) if with_ablation else {k: FSETS[k] for k in ('A1 value residuals', 'A6 full without reported latency', 'A7 full (D3)', 'A8 data only (no metadata, no hold)')}
    models = {}
    for name, cols in sets.items():
        t1 = time.time()
        m = HistGradientBoostingClassifier(random_state=c.seed, **c.gb).fit(F_cal.loc[fit_m, cols], (F_cal.y[fit_m] >= 2).astype(int))
        tt[name] = time.time() - t1
        scores[name] = (m.predict_proba(F_cal.loc[val_m, cols])[:, 1], m.predict_proba(F_te[cols])[:, 1]); models[name] = m

    def fusion(F_, ref):
        def z(col, tr=lambda x: x):
            rr, x = tr(ref[col]), tr(F_[col]); return (x - rr.median()) / (rr.quantile(.75) - rr.quantile(.25) + 1e-6)
        M = np.column_stack([z('r_max'), z('gap_avg'), z('cusum'), z('hist_rel', lambda x: -np.log(np.maximum(x, 0.1)))])
        return np.clip(M, 0, None).sum(axis=1)
    ref = F_cal[fit_m]
    scores['D4 unsupervised fusion'] = (fusion(F_cal[val_m], ref), fusion(F_te, ref))
    scores['XCthr xcorr gap threshold'] = (F_cal.xc_avg.values[val_m], F_te.xc_avg.values)
    # inference latency of the proposed model
    m7 = models['A7 full (D3)']; xb = F_te[TIMING].iloc[:5000]
    t0 = time.perf_counter(); m7.predict_proba(xb); inf_us = (time.perf_counter() - t0) / len(xb) * 1e6
    ex.timing.update(train_s_D3=tt.get('A7 full (D3)'), infer_us_per_window_D3=inf_us,
                     feature_us_per_window=ex.timing['features_s'] / (len(F_cal) + len(F_te)) * 1e6,
                     n_windows_test=len(F_te), max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    import zlib
    for k_ in list(scores):   # tiny jitter breaks ties of discrete scores; seeded per detector so that adding a detector changes no other
        rj = np.random.default_rng([c.seed + 5, zlib.crc32(k_.encode())])
        sv_, st_ = scores[k_]; sc_ = max(np.std(np.r_[sv_, st_]), 1e-12) * 1e-9
        scores[k_] = (sv_ + rj.uniform(0, sc_, len(sv_)), st_ + rj.uniform(0, sc_, len(st_)))
    rows = []
    for name, (sv, st) in scores.items():
        att = y >= 2
        base = dict(detector=name, AUC=roc_auc_score(att, st), pAUC05=roc_auc_score(att, st, max_fpr=0.05),
                    AP=average_precision_score(att, st), prevalence=att.mean())
        for tgt in TARGETS:
            th = np.quantile(sv[np.isin(yv, [0, 1])], 1 - tgt); a = st > th
            row = dict(base, target=tgt, thr=th,
                       n_normal=int((y == 0).sum()), alarms_normal=int(a[y == 0].sum()),
                       n_benign=int((y == 1).sum()), alarms_benign=int(a[y == 1].sum()),
                       FAR_normal=a[y == 0].mean(), FAR_benign=a[y == 1].mean(), FAR_nonattack=a[y <= 1].mean())
            for k in (2, 3, 4):
                row[f'recall_{NAMES[k]}'] = a[y == k].mean(); row[f'n_{NAMES[k]}'] = int((y == k).sum())
            tp = (a & att).sum(); fp = (a & ~att).sum(); fn = (~a & att).sum()
            row['precision'] = tp / max(tp + fp, 1); row['recall_all'] = tp / max(tp + fn, 1)
            row['F1'] = 2 * tp / max(2 * tp + fp + fn, 1)
            if F_te.cong.any():
                for k in (2, 3, 4):
                    mk = (y == k) & F_te.cong.values
                    row[f'recall_{NAMES[k]}_cong'] = a[mk].mean() if mk.any() else np.nan
                    mk = (y == k) & ~F_te.cong.values
                    row[f'recall_{NAMES[k]}_nocong'] = a[mk].mean() if mk.any() else np.nan
            rows.append(row)
    ex.scores = scores
    return pd.DataFrame(rows)


def per_window_alarms(ex, name, tgt=0.01):
    F_cal = ex.F_cal; cut = F_cal.t.quantile(2 / 3); val_m = (F_cal.t > cut).values
    sv, st = ex.scores[name]; yv = F_cal.y.values[val_m]
    th = np.quantile(sv[np.isin(yv, [0, 1])], 1 - tgt)
    return st > th


def detection_latency(ex, alarm, horizon=96):
    """Episode-level: minutes from attack start to first alarm on that sensor (within 8 h)."""
    F = ex.F_te.assign(a=alarm); out = []
    for i in range(ex.N):
        lab = ex.LAB[ex.n_cal:, i]
        starts = np.flatnonzero((lab >= 2) & (np.r_[0, lab[:-1]] != lab)) + ex.n_cal
        g = F[F.i == i]; ga = g[g.a]
        for st in starts:
            k = ex.LAB[st, i]
            hit = ga[(ga.t > st) & (ga.t <= st + horizon)]
            out.append(dict(i=i, start=st, attack=NAMES[k], delay_min=(hit.t.min() - st) * 5 if len(hit) else np.nan))
    return pd.DataFrame(out)


def impact_table(ex, names, tgt=0.01, bins=(-np.inf, 0.25, 0.5, 1.0, np.inf), col='impact'):
    y = ex.F_te.y.values; labs = ['<0.25', '0.25-0.5', '0.5-1', '>=1']
    rows = []
    for k in (2, 3, 4):
        m = y == k; band = pd.cut(ex.F_te[col].values[m], bins, labels=labs)
        for b in labs:
            mb = (band == b)
            r = dict(attack=NAMES[k], band=b, n=int(mb.sum()), share=mb.mean())
            for nm in names:
                a = per_window_alarms(ex, nm, tgt)[m]
                r[nm] = a[mb].mean() if mb.any() else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def episode_alarms(ex, alarm, kinds=(1,)):
    """Episode-level view: one row per test episode of the given kinds (default benign lag) with whether
    any window ending inside the episode (or up to W steps after it) raised an alarm."""
    F = ex.F_te.assign(a=alarm); W = ex.cfg.W; out = []
    for i in range(ex.N):
        lab = ex.LAB[ex.n_cal:, i]
        chg = np.flatnonzero(np.r_[1, np.diff(lab)] != 0)
        g = F[F.i == i]; tt = g.t.values; aa = g.a.values
        for j, st in enumerate(chg):
            en = chg[j + 1] if j + 1 < len(chg) else len(lab)
            k = lab[st]
            if k not in kinds: continue
            s0, e0 = st + ex.n_cal, en + ex.n_cal
            m = (tt > s0) & (tt <= e0 + W)
            if m.sum() == 0: continue
            out.append(dict(i=i, start=s0, kind=int(k), n_win=int(m.sum()), alarm=bool(aa[m].any())))
    return pd.DataFrame(out)


def eval_external(ex, sv, st, name):
    """Metrics for an externally computed window score (sv: held-out calibration windows, st: test windows)."""
    F_cal = ex.F_cal; val_m = (F_cal.t > F_cal.t.quantile(2 / 3)).values
    yv = F_cal.y.values[val_m]; y = ex.F_te.y.values; att = y >= 2; rows = []
    for tgt in TARGETS:
        th = np.quantile(sv[np.isin(yv, [0, 1])], 1 - tgt); a = st > th
        tp = (a & att).sum(); fp = (a & ~att).sum(); fn = (~a & att).sum()
        r = dict(detector=name, target=tgt, AUC=roc_auc_score(att, st), pAUC05=roc_auc_score(att, st, max_fpr=0.05),
                 AP=average_precision_score(att, st), FAR_normal=a[y == 0].mean(), FAR_benign=a[y == 1].mean(),
                 alarms_benign=int(a[y == 1].sum()), n_benign=int((y == 1).sum()),
                 precision=tp / max(tp + fp, 1), F1=2 * tp / max(2 * tp + fp + fn, 1))
        for k in (2, 3, 4): r[f'recall_{NAMES[k]}'] = a[y == k].mean()
        rows.append(r)
    return pd.DataFrame(rows)
