"""USAD (Audibert et al., KDD 2020) implemented in NumPy for CPU-only environments.

Architecture as in the reference implementation: one encoder E and two decoders D1, D2
(fully connected; ReLU hidden layers, sigmoid output; inputs min-max scaled to [0, 1]).
Two-phase adversarial training with epoch-dependent weights 1/n:
    L1 = 1/n ||W - D1(E(W))||^2 + (1 - 1/n) ||W - D2(E(D1(E(W))))||^2      (updates E, D1)
    L2 = 1/n ||W - D2(E(W))||^2 - (1 - 1/n) ||W - D2(E(D1(E(W))))||^2      (updates E, D2)
Anomaly score: alpha ||W - D1(E(W))||^2 + beta ||W - D2(E(D1(E(W))))||^2.

The authors' PyTorch reference implementation calls loss1.backward(), optimizer1.step(), optimizer1.zero_grad(),
then loss2.backward(), optimizer2.step(), optimizer2.zero_grad(). Because each optimiser zeroes only its own
parameters, D2 is updated with grad(L1) + grad(L2) (the adversarial terms cancel for D2) and D1 with
grad(L1) plus grad(L2) left over from the previous batch. We reproduce these effective updates
(faithful=True); faithful=False gives the textbook two-player version, which diverged in our data.
"""
import numpy as np


class MLP:
    def __init__(self, sizes, out_act, rng):
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.out_act = out_act

    def params(self):
        return self.W + self.b

    def forward(self, x):
        cache = []; h = x
        for j, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b; cache.append((h, z))
            last = j == len(self.W) - 1
            if not last or self.out_act == 'relu':
                h = np.maximum(z, 0)
            elif self.out_act == 'sigmoid':
                h = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            else:
                h = z
        cache.append(h)
        return h, cache

    def backward(self, cache, dout):
        out = cache[-1]; gW = [None] * len(self.W); gb = [None] * len(self.b); d = dout
        for j in reversed(range(len(self.W))):
            h, z = cache[j]
            last = j == len(self.W) - 1
            if last and self.out_act == 'sigmoid':
                d = d * out * (1 - out)
            elif not last or self.out_act == 'relu':
                d = d * (z > 0)
            gW[j] = h.T @ d; gb[j] = d.sum(0)
            d = d @ self.W[j].T
        return d, gW + gb


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p = params; self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps; self.t = 0
        self.m = [np.zeros_like(x) for x in params]; self.v = [np.zeros_like(x) for x in params]

    def step(self, grads):
        self.t += 1
        for k, (p, g) in enumerate(zip(self.p, grads)):
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


class USAD:
    def __init__(self, n_in, latent=None, hidden=None, seed=0):
        rng = np.random.default_rng(seed)
        latent = latent or max(4, n_in // 4); hidden = hidden or max(latent, n_in // 2)
        self.E = MLP([n_in, hidden, latent], 'relu', rng)
        self.D1 = MLP([latent, hidden, n_in], 'sigmoid', rng)
        self.D2 = MLP([latent, hidden, n_in], 'sigmoid', rng)
        self.lo = None

    def _scale(self, X):
        return np.clip((X - self.lo) / (self.hi - self.lo + 1e-9), 0, 1)

    def fit(self, X, epochs=30, batch=512, lr=1e-3, seed=0, faithful=True):
        self.lo, self.hi = X.min(0), X.max(0); X = self._scale(X); n, d = X.shape
        rng = np.random.default_rng(seed)
        opt1 = Adam(self.E.params() + self.D1.params(), lr)
        opt2 = Adam(self.E.params() + self.D2.params(), lr)
        nE = len(self.E.params())
        self.history = []; carry_D1 = None
        for ep in range(1, epochs + 1):
            w1c = 1.0 / ep; w2c = 1 - 1.0 / ep; idx = rng.permutation(n); tot1 = tot2 = 0.0
            for s in range(0, n, batch):
                x = X[idx[s:s + batch]]; m = len(x); sc = 2.0 / (m * d)
                # ---- phase 1: update E, D1 with L1
                z, cz = self.E.forward(x); r1, c1 = self.D1.forward(z)
                z2, cz2 = self.E.forward(r1); r3, c3 = self.D2.forward(z2)
                L1 = w1c * np.mean((x - r1) ** 2) + w2c * np.mean((x - r3) ** 2)
                d_r3 = w2c * sc * (r3 - x)
                dz2, gD2_L1 = self.D2.backward(c3, d_r3)
                dr1_b, gE_b = self.E.backward(cz2, dz2)
                dr1 = w1c * sc * (r1 - x) + dr1_b
                dz, gD1 = self.D1.backward(c1, dr1)
                _, gE_a = self.E.backward(cz, dz)
                if faithful and carry_D1 is not None: gD1 = _add(gD1, carry_D1)
                opt1.step(_add(gE_a, gE_b) + gD1)
                # ---- phase 2: update E, D2 with L2
                z, cz = self.E.forward(x); r2, c2 = self.D2.forward(z)
                r1, c1 = self.D1.forward(z); z2, cz2 = self.E.forward(r1); r3, c3 = self.D2.forward(z2)
                L2 = w1c * np.mean((x - r2) ** 2) - w2c * np.mean((x - r3) ** 2)
                dz_a, gD2_a = self.D2.backward(c2, w1c * sc * (r2 - x))
                dz2, gD2_b = self.D2.backward(c3, -w2c * sc * (r3 - x))
                dr1, gE_b = self.E.backward(cz2, dz2)
                dz_b, gD1_L2 = self.D1.backward(c1, dr1)       # gradient flows through D1 to E; D1 not updated here
                _, gE_a = self.E.backward(cz, dz_a + dz_b)
                gD2 = _add(gD2_a, gD2_b)
                if faithful: gD2 = _add(gD2, gD2_L1); carry_D1 = gD1_L2
                opt2.step(_add(gE_a, gE_b) + gD2)
                tot1 += L1 * m; tot2 += L2 * m
            self.history.append((tot1 / n, tot2 / n))
        return self

    def score(self, X, alpha=0.5, beta=0.5):
        X = self._scale(X); z, _ = self.E.forward(X); r1, _ = self.D1.forward(z)
        z2, _ = self.E.forward(r1); r3, _ = self.D2.forward(z2)
        return alpha * np.mean((X - r1) ** 2, 1) + beta * np.mean((X - r3) ** 2, 1)


if __name__ == '__main__':   # gradient check on a tiny model
    rng = np.random.default_rng(0); m = MLP([5, 4, 3], 'sigmoid', rng); x = rng.normal(size=(7, 5)); t = rng.random((7, 3))
    out, c = m.forward(x); _, g = m.backward(c, 2 * (out - t))
    eps = 1e-6; P = m.params(); errs = []
    for k in range(len(P)):
        it = np.nditer(P[k], flags=['multi_index'])
        for _ in range(3):
            ix = it.multi_index; old = P[k][ix]
            P[k][ix] = old + eps; lp = np.sum((m.forward(x)[0] - t) ** 2)
            P[k][ix] = old - eps; lm = np.sum((m.forward(x)[0] - t) ** 2); P[k][ix] = old
            errs.append(abs((lp - lm) / (2 * eps) - g[k][ix])); it.iternext()
    print('max grad error', max(errs))
