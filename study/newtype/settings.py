"""The 20 settings of each side (tried on the settings months). N: models that use no failure of the type. O: models that may use its first failures."""
import numpy as np
from .models import Trees, equal, join, ridge
N = [("equal weights",)] + [("ridge", p, 0) for p in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100)] + [("ridge", p, 1) for p in (1e-3, 1e-1, 10)] + [("trees", l, r, p, 0) for l, r in ((4, 100), (8, 100), (15, 150), (31, 200)) for p in (1, 100)] + [("trees", 15, 150, 1, 1)]
O = [("own", "ridge to zero", p) for p in (.1, 1, 10, 100)] + [("own", "ridge to equal", p) for p in (1, 10, 100)] + [("own", "ridge to borrowed", p) for p in (1, 10, 100)] + [("own", "trees", 4, 50, 10, 10), ("own", "trees", 15, 150, 1, 20)] + \
    [("both", "ridge to zero", .01, m) for m in (1, 10, "all")] + [("both", "ridge to equal", 100, 10), ("both", "ridge to borrowed", 100, 10)] + [("both", "trees", 15, 150, 1, m) for m in (1, 10, "all")]
def times(T, c): return T[0], T[1] * c
def fit_n(s, F, H, scale, lenders=None):
    """F, H: failing and healthy rows of all other types (rows, weights). lenders: the same for each type apart, if every type is to count the same."""
    if s[0] == "equal weights": return equal(scale)
    if s[-1] == 1: F, H = (join([times(p[k], 1 / p[k][1].sum()) for p in lenders if p[0][1].sum() >= 5]) for k in (0, 1)); F = times(F, len(lenders) * 100 / F[1].sum())
    return ridge(F, H, scale, s[1] * F[1].sum()) if s[0] == "ridge" else Trees(F, H, s[1], s[2], s[3])
def fit_o(s, f, h, F, H, scale, borrowed):
    """f, h: failing rows of the type's own failures and its healthy rows; F, H: those of all other types; borrowed: weights of a borrowed ridge model."""
    if s[0] == "both":
        m = F[1].sum() / f[1].sum() if s[-1] == "all" else s[-1]; g = times(f, m); f, h = join([g, F]), join([times(h, g[1].sum() / F[1].sum() * H[1].sum() / h[1].sum()), H])
    if s[1] == "trees": return Trees(f, h, s[2], s[3], s[4], s[5]) if s[0] == "own" else Trees(f, h, s[2], s[3], s[4])
    return ridge(f, h, scale, s[2] * (f[1].sum() if (s[0], s[1]) == ("both", "ridge to zero") else 1), {"zero": None, "equal": np.ones(f[0].shape[1]), "borrowed": borrowed}[s[1].split()[-1]])
