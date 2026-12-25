"""Models and limits on small cases with a known answer. Usage: test_models.py"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(here)]
import numpy as np
from scipy.optimize import minimize
from newtype.models import Fortnights, Linear, Trees, called, equal, join, limit, ridge, spread
rng = np.random.default_rng(1); ok = {}
def test_limit():
    for _ in range(300):
        n = int(rng.integers(5, 60)); z = rng.integers(0, 6, n).astype(float); w = rng.integers(1, 4, n).astype(float); s = rng.uniform(.01, .9); l = limit(z, s, w); assert abs((called(z, l) * w).sum() / w.sum() - s) < 1e-9
        # by hand: one unit of weight after the other from the top, ties shared
        left, call = s * w.sum(), np.zeros(n)
        for v in sorted(set(z), reverse=True): i = z == v; part = min(1, left / w[i].sum()); call[i] = part; left -= part * w[i].sum()
        assert np.allclose(call, called(z, l))
def test_ridge():
    for case in range(12):
        n = 60; X = rng.integers(0, 9, (n, 4)).astype(np.uint8); y = rng.random(n) < 1 / (1 + np.exp(-(X[:, 0] * .5 - X[:, 1] * .2 - 1))); u = rng.uniform(.2, 1, n); F, H = (X[y], u[y]), (X[~y], u[~y]); scale = spread(H[0], H[1]); target = None if case % 2 else rng.uniform(0, 1, 4); lam = 10.0 ** rng.integers(-1, 3)
        Z = (np.vstack([F[0], H[0]]) - scale[0]) / scale[1]; g = np.r_[F[1], H[1] * F[1].sum() / H[1].sum()]; t = np.r_[np.ones(len(F[1])), np.zeros(len(H[1]))]
        def loss(b): e = b[0] + Z @ b[2:] + (b[1] * (Z @ target) if target is not None else 0); return (g * (np.logaddexp(0, e) - t * e)).sum() + .5 * lam * (b[2:] ** 2).sum() + 5e-5 * b[0] ** 2
        r = minimize(loss, np.zeros(6), method="BFGS", options={"gtol": 1e-8, "maxiter": 5000}); want = r.x[2:] + (r.x[1] * target if target is not None else 0); got = ridge(F, H, scale, lam, target).b; assert np.allclose(got, want, atol=3e-3), (case, got, want)
    # a huge penalty leaves the order of the target
    b = ridge(F, H, scale, 1e9, np.array([1., 2, 3, 4])).b; assert np.allclose(b / b[0], [1, 2, 3, 4], atol=1e-3)
class Small(Fortnights):
    """fortnights made by hand"""
    def __init__(s, n, k=3, p=.5): s.rows = rng.integers(0, 15, n).astype(np.int8); s.stored = np.array([rng.integers(0, r + 1) for r in s.rows], np.int8); s.X = np.maximum(rng.integers(0, 5, (int(s.stored.sum()), k)), 0).astype(np.uint8); s.X[~s.X.any(1), 0] = 1; s.ptr = np.r_[0, np.cumsum(s.stored, dtype=np.int64)]
def test_scores_and_table():
    for _ in range(40):
        n = 25; s = Small(n); m = Linear((np.zeros(3), np.ones(3)), rng.normal(size=3)); z = s.scores(m, 0, n)
        for i in range(n):
            v = [float(x @ m.b) for x in s.X[s.ptr[i]:s.ptr[i + 1]].astype(float)] + [0.0] * int(s.rows[i] > s.stored[i]); assert (not v and z[i] == -np.inf) or abs(z[i] - max(v)) < 1e-8
        w = np.sort(rng.permutation(n)[:12]); X, u = s.table(w); d = {}
        for i in w:
            for x in s.X[s.ptr[i]:s.ptr[i + 1]]: d[tuple(x)] = d.get(tuple(x), 0) + 1 / s.rows[i]
            if s.rows[i]: d[0, 0, 0] = d.get((0, 0, 0), 0) + (s.rows[i] - s.stored[i]) / s.rows[i]
        g = {}
        for x, v in zip(X, u): g[tuple(int(a) for a in x)] = g.get(tuple(int(a) for a in x), 0) + v
        assert all(abs(g.get(tuple(int(a) for a in k), 0) - v) < 1e-9 for k, v in d.items()) and abs(u.sum() - (s.rows[w] > 0).sum()) < 1e-9
def test_trees():
    X = rng.integers(0, 9, (4000, 3)).astype(np.uint8); y = (X[:, 1] > 5) & (rng.random(4000) < .9); z = np.zeros((1, 3), np.uint8); F, H = (np.vstack([X[y], z]), np.r_[np.ones(y.sum()), 0]), (np.vstack([X[~y], z]), np.r_[np.ones((~y).sum()), 50.]); m = Trees(F, H, 4, 60, 1.); assert m.score(np.array([[0, 8, 0]], np.uint8))[0] > m.score(np.array([[8, 2, 8]], np.uint8))[0] + 2
if __name__ == "__main__":
    for f in (test_limit, test_ridge, test_scores_and_table, test_trees): f(); print("PASS", f.__name__)
