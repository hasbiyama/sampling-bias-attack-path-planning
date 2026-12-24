"""Paired joint-vs-deception comparison at scaling sizes over multiple seeds.

Usage: python run_scale_seeds.py [nseeds]
Computes a paired t-test per size and applies Holm correction within the family.
"""
import sys, json, numpy as np
from scipy import stats
from segdec import core as C


def main(sizes=(100, 300, 1000, 3000, 10000), nseeds=30):
    out = {}; pvals = []; order = []
    for n in sizes:
        jj = []; jd = []
        for s in range(1, nseeds + 1):
            I = C.gen(n, s, cap=12)
            ps = C.paths(I, C.TYPES, 120, s + 1000)
            prm = C.P()
            S, D, J = C.greedy(I, ps, prm, C.TYPES, 40, "joint", sl=150)
            _, _, Jd = C.greedy(I, ps, prm, C.TYPES, 40, "dec", sl=150)
            jj.append(J); jd.append(Jd)
        jj = np.array(jj); jd = np.array(jd)
        diff = jj - jd
        ci = 1.96 * diff.std(ddof=1) / np.sqrt(nseeds)
        t, p = stats.ttest_rel(jj, jd)
        pvals.append(p); order.append(n)
        print("n=%d: joint %.3f | dec %.3f | paired diff %.3f (95%% CI +-%.3f) | p=%.5f" % (
            n, jj.mean(), jd.mean(), diff.mean(), ci, p), flush=True)
        out[n] = {"joint": float(jj.mean()), "dec": float(jd.mean()),
                  "diff": float(diff.mean()), "ci": float(ci), "p": float(p)}
    adj = C.holm(pvals)
    for n, a in zip(order, adj):
        out[n]["p_holm"] = float(a)
        print("n=%d p_holm=%.5f" % (n, a))
    json.dump(out, open("results/scale_seeds.json", "w"))
    return out


if __name__ == "__main__":
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    main(nseeds=ns)
