"""PyTorch models for the v6 revision, to run on Google Colab (GPU) together with dtsync.py.

* GWNTwin  - Graph WaveNet-style masked graph twin: gated temporal convolution over the last 12 steps,
             diffusion graph convolution on a fixed correlation graph plus a learned adaptive adjacency
             (Wu et al., IJCAI 2019). To keep the twin's key property (a sensor cannot explain itself),
             the target node's own inputs are masked during training and prediction.
* TranAD   - transformer with two decoders and focus score, two-phase training (Tuli et al., VLDB 2022);
             follows the structure of the authors' reference implementation.
* GDN      - graph deviation network: sensor embeddings, learned top-k graph, graph attention, forecasting,
             normalised deviation score (Deng & Hooi, AAAI 2021).
These are faithful but compact re-implementations, not the authors' code; this is stated in the paper.
"""
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def _seed(s):
    torch.manual_seed(s); np.random.seed(s)


# ---------------------------------------------------------------- Graph WaveNet-style masked twin
class GWNTwinNet(nn.Module):
    def __init__(self, N, A, L=12, C=32, emb=10):
        super().__init__()
        self.N, self.L = N, L
        P = A / (A.sum(1, keepdims=True) + 1e-9)                   # forward transition matrix
        self.register_buffer('P1', torch.tensor(P, dtype=torch.float32))
        self.register_buffer('P2', torch.tensor(P @ P, dtype=torch.float32))
        self.E1 = nn.Parameter(torch.randn(N, emb) * 0.1); self.E2 = nn.Parameter(torch.randn(emb, N) * 0.1)
        self.inp = nn.Conv2d(2, C, (1, 1))                          # channels: value, mask flag
        self.tf = nn.Conv2d(C, C, (1, 3), dilation=(1, 1)); self.tg = nn.Conv2d(C, C, (1, 3), dilation=(1, 1))
        self.tf2 = nn.Conv2d(C, C, (1, 3), dilation=(1, 2)); self.tg2 = nn.Conv2d(C, C, (1, 3), dilation=(1, 2))
        self.gc = nn.Linear(C * 4, C); self.gc2 = nn.Linear(C * 4, C)
        self.out = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Linear(C, 1))

    def gconv(self, x, lin):                                        # x: (B, N, C)
        Aad = F.softmax(F.relu(self.E1 @ self.E2), 1)
        h = [x, torch.einsum('nm,bmc->bnc', self.P1, x), torch.einsum('nm,bmc->bnc', self.P2, x),
             torch.einsum('nm,bmc->bnc', Aad, x)]
        return lin(torch.cat(h, -1))

    def forward(self, x, mask):
        # x: (B, N, L) values, mask: (B, N) 1 where the node's own inputs are hidden (target nodes)
        xm = x * (1 - mask[..., None])
        h = torch.stack([xm, mask[..., None].expand_as(xm)], 1)    # (B, 2, N, L)
        h = self.inp(h)
        h = torch.tanh(self.tf(h)) * torch.sigmoid(self.tg(h))      # (B, C, N, L-2)
        h = torch.tanh(self.tf2(h)) * torch.sigmoid(self.tg2(h))    # (B, C, N, L-6)
        h = h[..., -1].transpose(1, 2)                              # (B, N, C): last time step
        h = F.relu(self.gconv(h, self.gc)); h = F.relu(self.gconv(h, self.gc2))
        return self.out(h).squeeze(-1)                              # (B, N): estimate of x(t) (last input step)


class GWNTwin:
    """Twin for dtsync (cfg.twin='external'). Predicts x_i(t) from all sensors at t-L+1..t with node i masked."""
    def __init__(self, ex, L=12, epochs=15, batch=128, seed=0, verbose=True):
        _seed(seed); self.L = L; Z = ex.Z[:ex.n_tr].astype(np.float32); N = ex.N
        C = np.corrcoef(Z.T); np.fill_diagonal(C, 0); A = np.zeros_like(C)
        for i in range(N):
            nb = np.argsort(-C[i])[:8]; A[i, nb] = np.clip(C[i, nb], 0, None)
        self.net = GWNTwinNet(N, A, L).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        Zt = torch.tensor(Z, device=DEV); T = len(Z); idx_all = np.arange(L - 1, T)
        rng = np.random.default_rng(seed); t0 = time.time()
        for ep in range(epochs):
            rng.shuffle(idx_all); tot = 0.0
            for s in range(0, len(idx_all), batch):
                ix = torch.tensor(idx_all[s:s + batch], device=DEV)
                x = torch.stack([Zt[ix - L + 1 + j] for j in range(L)], -1)     # (B, N, L)
                mask = (torch.rand(x.shape[0], N, device=DEV) < 0.15).float()  # mask ~15% of nodes, loss on them
                mask[torch.arange(x.shape[0]), torch.randint(0, N, (x.shape[0],), device=DEV)] = 1.0
                pred = self.net(x, mask)
                loss = (((pred - x[..., -1]) ** 2) * mask).sum() / mask.sum()
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * x.shape[0]
            if verbose: print(f'  GWN twin epoch {ep + 1}: masked MSE {tot / len(idx_all):.4f} ({time.time() - t0:.0f}s)', flush=True)
        self.net.eval()

    @torch.no_grad()
    def predict(self, R, batch=256):
        L = self.L; T, N = R.shape; Rt = torch.tensor(R.astype(np.float32), device=DEV)
        out = np.zeros((T, N), np.float32)
        for s in range(L - 1, T, batch):
            ix = torch.arange(s, min(s + batch, T), device=DEV)
            x = torch.stack([Rt[ix - L + 1 + j] for j in range(L)], -1)        # (B, N, L)
            for i in range(N):                                                  # node i masked, predict node i
                m = torch.zeros(x.shape[0], N, device=DEV); m[:, i] = 1
                out[s:s + len(ix), i] = self.net(x, m)[:, i].cpu().numpy()
        out[:L - 1] = R[:L - 1]
        return out


# ---------------------------------------------------------------- TranAD
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__(); self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model); position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model).float() * (-math.log(10000.0) / d_model))
        pe += torch.sin(position * div_term); pe += torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0).transpose(0, 1))

    def forward(self, x, pos=0):
        return self.dropout(x + self.pe[pos:pos + x.size(0), :])


class TranADNet(nn.Module):
    def __init__(self, feats, n_window):
        super().__init__(); self.n_feats = feats; d = 2 * feats
        self.pos_encoder = PositionalEncoding(d, 0.1, n_window)
        self.transformer_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, feats, 16, 0.1), 1)
        self.transformer_decoder1 = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, feats, 16, 0.1), 1)
        self.transformer_decoder2 = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, feats, 16, 0.1), 1)
        self.fcn = nn.Sequential(nn.Linear(d, feats), nn.Sigmoid())

    def encode(self, src, c, tgt):
        src = torch.cat((src, c), dim=2) * math.sqrt(self.n_feats)
        memory = self.transformer_encoder(self.pos_encoder(src))
        return tgt.repeat(1, 1, 2), memory

    def forward(self, src, tgt):
        c = torch.zeros_like(src)
        x1 = self.fcn(self.transformer_decoder1(*self.encode(src, c, tgt)))
        c = (x1 - src) ** 2
        x2 = self.fcn(self.transformer_decoder2(*self.encode(src, c, tgt)))
        return x1, x2


class TranAD:
    """Input windows X: (n, W, F) min-max scaled; score = 0.5 * (err1 + err2) on the last element."""
    def __init__(self, W, Fdim, seed=0):
        _seed(seed); self.net = TranADNet(Fdim, W).to(DEV); self.lo = None

    def _sc(self, X):
        return np.clip((X - self.lo) / (self.hi - self.lo + 1e-9), 0, 1).astype(np.float32)

    def fit(self, X, epochs=10, batch=128, lr=1e-3):
        self.lo, self.hi = X.min((0, 1)), X.max((0, 1)); X = torch.tensor(self._sc(X), device=DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.StepLR(opt, 5, 0.9); n = len(X)
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n, device=DEV); tot = 0.0
            for s in range(0, n, batch):
                w = X[perm[s:s + batch]].permute(1, 0, 2)           # (W, B, F)
                elem = w[-1:, :, :]
                z1, z2 = self.net(w, elem)
                loss = (1 / ep) * F.mse_loss(z1, elem) + (1 - 1 / ep) * F.mse_loss(z2, elem)
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * w.shape[1]
            sched.step()
            print(f'  TranAD epoch {ep}: loss {tot / n:.5f}', flush=True)
        self.net.eval(); return self

    @torch.no_grad()
    def score(self, X, batch=2048):
        X = torch.tensor(self._sc(X), device=DEV); out = []
        for s in range(0, len(X), batch):
            w = X[s:s + batch].permute(1, 0, 2); elem = w[-1:, :, :]
            z1, z2 = self.net(w, elem)
            out.append((0.5 * ((z1 - elem) ** 2) + 0.5 * ((z2 - elem) ** 2)).mean(-1).squeeze(0).cpu().numpy())
        return np.concatenate(out)


# ---------------------------------------------------------------- GDN
class GDNNet(nn.Module):
    def __init__(self, N, W, d=64, topk=5):
        super().__init__(); self.N, self.topk = N, topk
        self.emb = nn.Embedding(N, d); nn.init.kaiming_uniform_(self.emb.weight, a=math.sqrt(5))
        self.lin = nn.Linear(W, d, bias=False)
        self.att_i = nn.Parameter(torch.randn(2 * d) * 0.1); self.att_j = nn.Parameter(torch.randn(2 * d) * 0.1)
        self.bn = nn.BatchNorm1d(d); self.out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def graph(self):
        e = self.emb.weight; en = e / (e.norm(dim=1, keepdim=True) + 1e-9)
        sim = en @ en.T; sim.fill_diagonal_(-1e9)
        return torch.topk(sim, self.topk, dim=1).indices                   # (N, k) learned neighbours

    def forward(self, x):                                                   # x: (B, N, W) -> (B, N)
        B = x.shape[0]; v = self.emb.weight; nb = self.graph()
        z = self.lin(x)                                                     # (B, N, d)
        idx = torch.cat([torch.arange(self.N, device=x.device)[:, None], nb], 1)   # self + neighbours
        zj = z[:, idx]                                                      # (B, N, k+1, d)
        gi = torch.cat([z, v.expand(B, -1, -1)], -1)                        # (B, N, 2d)
        gj = torch.cat([zj, v[idx].expand(B, -1, -1, -1)], -1)             # (B, N, k+1, 2d)
        a = F.leaky_relu((gi * self.att_i).sum(-1, keepdim=True) + (gj * self.att_j).sum(-1), 0.2)
        a = torch.softmax(a, -1)                                            # (B, N, k+1)
        h = (a[..., None] * zj).sum(2)                                      # (B, N, d)
        h = F.relu(self.bn(h.reshape(-1, h.shape[-1]))).reshape(B, self.N, -1)
        return self.out(h * v).squeeze(-1)


class GDN:
    """Forecast x(t) of every sensor from all sensors at t-W..t-1. Node error normalised by median/IQR."""
    def __init__(self, N, W=12, seed=0):
        _seed(seed); self.W = W; self.net = GDNNet(N, W).to(DEV)

    def _win(self, Rt, ix):
        return torch.stack([Rt[ix - self.W + j] for j in range(self.W)], -1)   # (B, N, W)

    def fit(self, Ztr, epochs=15, batch=128, lr=1e-3):
        Rt = torch.tensor(Ztr.astype(np.float32), device=DEV); idx = np.arange(self.W, len(Ztr))
        opt = torch.optim.Adam(self.net.parameters(), lr, weight_decay=0)
        for ep in range(epochs):
            np.random.shuffle(idx); tot = 0.0; self.net.train()
            for s in range(0, len(idx), batch):
                ix = torch.tensor(idx[s:s + batch], device=DEV)
                loss = F.mse_loss(self.net(self._win(Rt, ix)), Rt[ix])
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ix)
            print(f'  GDN epoch {ep + 1}: MSE {tot / len(idx):.4f}', flush=True)
        self.net.eval(); return self

    @torch.no_grad()
    def errors(self, R, batch=1024):
        Rt = torch.tensor(R.astype(np.float32), device=DEV); E = np.zeros(R.shape, np.float32)
        for s in range(self.W, len(R), batch):
            ix = torch.arange(s, min(s + batch, len(R)), device=DEV)
            E[s:s + len(ix)] = (self.net(self._win(Rt, ix)) - Rt[ix]).abs().cpu().numpy()
        return E
