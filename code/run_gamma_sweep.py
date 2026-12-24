"""Gamma sweep: joint vs deception-only at B=40, n=300, over multiple seeds.

Usage: python run_gamma_sweep.py [nseeds]
Computes a paired t-test per gamma and applies Holm correction within the family.
"""
import sys, json, numpy as np
from scipy import stats
from segdec import core as C


def main(gammas=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0), n=300, B=40, nseeds=15):
    out = {}; pvals = []; order = []
    for gamma in gammas:
        jj = []; jd = []; bs = []
        for s in range(1, nseeds + 1):
            I = C.gen(n, s, cap=12)
            ps = C.paths(I, C.TYPES, 120, s + 1000)
            prm = C.P(gamma=gamma)
            S, D, J = C.greedy(I, ps, prm, C.TYPES, B, "joint", sl=150)
            _, _, Jd = C.greedy(I, ps, prm, C.TYPES, B, "dec", sl=150)
            jj.append(J); jd.append(Jd); bs.append(float(I.ec[S].sum()))
        jj = np.array(jj); jd = np.array(jd); diff = jj - jd
        ci = 1.96 * diff.std(ddof=1) / np.sqrt(nseeds)
        t, p = stats.ttest_rel(jj, jd)
        pvals.append(p); order.append(gamma)
        print("gamma=%.1f: joint %.3f | dec %.3f | diff %.3f (95%% CI +-%.3f) | B_seg %.2f | p=%.5f" % (
            gamma, jj.mean(), jd.mean(), diff.mean(), ci, np.mean(bs), p), flush=True)
        out[gamma] = {"joint": float(jj.mean()), "dec": float(jd.mean()),
                      "diff": float(diff.mean()), "ci": float(ci),
                      "B_seg": float(np.mean(bs)), "p": float(p)}
    adj = C.holm(pvals)
    for g, a in zip(order, adj):
        out[g]["p_holm"] = float(a)
        print("gamma=%.1f p_holm=%.5f" % (g, a))
    json.dump(out, open("results/gamma_sweep.json", "w"))
    return out


if __name__ == "__main__":
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    main(nseeds=ns)
