"""The two sides that the trial on the settings months has chosen, written again from their description in plans/PLAN.md.
N: logistic regression on the failures and healthy disks of all other types, penalty of 100 for each failing fortnight.
O: boosted trees (150 rounds, 15 leaves, rate 0.08, penalty 1, at least 20 rows in a leaf) on the data of all other types and of the type itself; its own first failures count ten times, its healthy disks by the same share."""
import numpy as np
def settings(m):
    def N(t, mean, sd, lF, lH): a, g = m.table(lF); b, h = m.table(lH); return m.worst(m.ridge(a, g, b, h, mean, sd, 100 * g.sum()), sd)
    def O(t, mean, sd, lF, lH, first, own):
        from sklearn.ensemble import HistGradientBoostingClassifier
        a, g = m.table(lF); b, h = m.table(lH); c, k = m.table(first); d, o = m.table(own); k = 10 * k; o = o * (k.sum() / g.sum()) * (h.sum() / o.sum())
        def rows(first, last): (x1, w1), (x2, w2) = first, last; return np.vstack([x1, x2[:-1], np.zeros((200, 12))]), np.r_[w1, w2[:-1], np.full(200, w2[-1] / 200)]          # the last, empty row stands 200 times
        (fx, fw), (hx, hw) = rows((c, k), (a, g)), rows((d, o), (b, h)); hw = hw * fw.sum() / hw.sum(); x, y, v = np.vstack([fx, hx]).astype(np.float32), np.r_[np.ones(len(fw)), np.zeros(len(hw))], np.r_[fw, hw]; keep = v > 0
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=0).fit(x[keep], y[keep], sample_weight=v[keep] * len(v) / v.sum())
        return m.worst_of(lambda z: model.decision_function(z.astype(np.float32)), m.F["type"] == t)
    return N, O
