"""Three kinds of models that rank disks by twelve small numbers (six error counters and their rises within a week): equal weights, ridge logistic regression with a target, boosted trees; and limits at a promised share of false calls.
A fortnight has the score of its worst day. Failing fortnights count one each, healthy ones together as much as the failing ones."""
import numpy as np

def given(days, start):
    """of the 14 days of each fortnight, how many does the record have at all?"""
    return (np.searchsorted(days, start + 14) - np.searchsorted(days, start)).astype(np.int8)
class Fortnights:
    """What windows.py has stored. Fortnights of one type lie together, first the healthy, then the failing ones."""
    def __init__(s, file):
        z = np.load(file); s.types = z["types"].tolist(); s.type, s.fail, s.start, s.flag, s.weight, s.rows, s.stored, s.X, s.pos, s.days = (z[k] for k in ("type", "fail", "start", "flag", "weight", "rows", "stored", "X", "pos", "days")); s.ptr = np.r_[0, np.cumsum(s.stored, dtype=np.int64)]; s.last = int(s.days.max()); s.end = s.start + 13; s.given = given(s.days, s.start)      # end: last day of the fortnight
    def healthy(s, by=None):
        """by: known on this day (ended 30 days before, no flag up to that day). Without by: no flag from its first day to 30 days after its end, for counting false calls."""
        h = (s.fail == 0) & (s.rows > 0)
        return h & (s.end <= by - 30) & ((s.flag == 0) | (s.flag > by)) if by else h & (s.end + 30 <= s.last) & ((s.flag == 0) | (s.flag > s.end + 30))
    def table(s, w):
        """Rows of the fortnights w with weights that add up to one for each fortnight; equal rows are joined. The last row is zero throughout."""
        n = s.stored[w].astype(np.int64); i = np.repeat(s.ptr[w] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum()) if len(w) else np.zeros(0, np.int64); u = np.repeat(1.0 / np.maximum(s.rows[w], 1), n); zero = ((s.rows[w] - s.stored[w]) / np.maximum(s.rows[w], 1)).sum(); X = s.X[i]
        if len(X): v, at = np.unique(X.view(np.dtype((np.void, X.shape[1]))).ravel(), return_inverse=True); X = v.view(np.uint8).reshape(-1, X.shape[1]); u = np.bincount(at.ravel(), u)
        return np.vstack([X, np.zeros((1, s.X.shape[1]), np.uint8)]), np.r_[u, zero]
    def scores(s, model, a, b):
        """Score of each fortnight a to b - 1: its worst day; without any row: minus infinity."""
        p, q = s.ptr[a], s.ptr[b]; z = np.full(b - a, -np.inf); full = s.stored[a:b] > 0
        if q > p: z[full] = np.maximum.reduceat(model.score(s.X[p:q]), (s.ptr[a:b] - p)[full])
        some = s.rows[a:b] > s.stored[a:b]; z[some] = np.maximum(z[some], model.score(np.zeros((1, s.X.shape[1]), np.uint8))[0]); return np.round(z, 9)

def join(parts):
    """several tables of rows in one"""
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
def spread(X, u): m = np.average(X, axis=0, weights=u); return m, np.maximum(np.sqrt(np.average((X - m) ** 2, axis=0, weights=u)), .05)

class Linear:
    def __init__(s, scale, b): s.scale, s.b = scale, np.asarray(b, float)
    def score(s, X): return ((X - s.scale[0]) / s.scale[1]) @ s.b
def equal(scale): return Linear(scale, np.ones(len(scale[1])))
def ridge(F, H, scale, penalty, target=None, rounds=60):
    """Logistic regression on failing rows F and healthy rows H (rows, weights). Without a target the weights are drawn to zero, with one to a multiple of the target, whose size is free. penalty: in failing fortnights."""
    X = (np.vstack([F[0], H[0]]) - scale[0]) / scale[1]; y = np.r_[np.ones(len(F[1])), np.zeros(len(H[1]))]; g = np.r_[F[1], H[1] * F[1].sum() / H[1].sum()]; k = X.shape[1]; free = [np.ones(len(X))] + ([X @ target] if target is not None else [])
    size = [1.0] + ([max(np.sqrt(np.average(free[1] ** 2, weights=g)), 1e-9)] if target is not None else []); A = np.column_stack([f / z for f, z in zip(free, size)] + [X]); m = len(free); R = np.diag(np.r_[np.full(m, 1e-4), np.full(k, float(penalty))]); b = np.zeros(A.shape[1])
    def loss(b): t = A @ b; return (g * (np.logaddexp(0, t) - y * t)).sum() + .5 * b @ R @ b
    now = loss(b)
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -35, 35))); v = A.T @ (g * (y - p)) - R @ b; h = (A * (g * p * (1 - p))[:, None]).T @ A + R; step = np.linalg.solve(h + 1e-9 * np.eye(len(b)), v); q = 1.0
        while (new := loss(b + q * step)) > now + 1e-12 and q > 1e-6: q /= 2
        b = b + q * step; done = now - new < 1e-9 * (1 + abs(now)); now = new
        if done: break
    return Linear(scale, b[m:] + (target * b[1] / size[1] if target is not None else 0))
class Trees:
    """Boosted trees on the rows as they are; the row that is zero throughout stands 200 times with a two hundredth of its weight, so that leaves are not refused for having too few rows."""
    def __init__(s, F, H, leaves, rounds, l2, least=20, rate=.08):
        from sklearn.ensemble import HistGradientBoostingClassifier
        zero = lambda T: (np.vstack([T[0][:-1], np.zeros((200, T[0].shape[1]), np.uint8)]), np.r_[T[1][:-1], np.full(200, T[1][-1] / 200)]); F, H = zero(F), zero(H); X = np.vstack([F[0], H[0]]).astype(np.float32); y = np.r_[np.ones(len(F[1])), np.zeros(len(H[1]))]; g = np.r_[F[1], H[1] * F[1].sum() / H[1].sum()]
        s.m = HistGradientBoostingClassifier(max_iter=rounds, learning_rate=rate, max_leaf_nodes=leaves, min_samples_leaf=least, l2_regularization=l2, early_stopping=False, random_state=0).fit(X[g > 0], y[g > 0], sample_weight=g[g > 0] * len(g) / g.sum())
    def score(s, X): return s.m.decision_function(X.astype(np.float32))

def limit(z, share, w=None):
    """The limit at which the promised share is called: everything above v, and a part p of what stands exactly at v (ties are broken at random; we compute with the part)."""
    w = np.ones(len(z)) if w is None else np.asarray(w, float); o = np.argsort(-z, kind="stable"); c = np.cumsum(w[o]); want = share * c[-1]; v = z[o][min(np.searchsorted(c, want, side="right"), len(z) - 1)]; above, at = w[z > v].sum(), w[z == v].sum(); return float(v), float(np.clip((want - above) / at, 0, 1))
def called(z, lim): return (z > lim[0]) + lim[1] * (z == lim[0]) * np.isfinite(z)
