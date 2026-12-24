"""Budget sweep: segmentation-only vs deception-only vs joint greedy under the
same budget and conditions, at M=120 (unbiased).

Usage: python run_budgets.py N [start] [fallback]
Runs the main study at B=24,48 for N seeds each and prints a comparison table.
fallback=0 runs with the reachability fallback off (parity check). The B=12 column
comes from main_500seeds.json (run_more.py).
"""
import sys, json
from concurrent.futures import ProcessPoolExecutor
from functools import partial


def work(seed_B, M=120, fallback=True):
    seed, B = seed_B
    from segdec import core as C
    return C.main_seed(seed, n=60, B=B, M=M, fallback=fallback)


def main(n=500, start=1, budgets=(24, 48), workers=8, M=120, fallback=True):
    from segdec import core as C
    out = {}
    for B in budgets:
        seeds = [(s, B) for s in range(start, start + n)]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(partial(work, M=M, fallback=fallback), seeds):
                rows.append(r)
        s = C.stats_from_rows(rows)["summary"]
        print("B=%2d: none %.3f | seg %.3f | dec %.3f | greedy %.3f | honeypot %.3f"
              % (B, s["none"]["mean"], s["seg"]["mean"], s["dec"]["mean"],
                 s["greedy"]["mean"], s["honeypot"]["mean"]), flush=True)
        suffix = "" if fallback else "_nofallback"
        json.dump(rows, open("results/main_%dseeds_B%d%s.json" % (n, B, suffix), "w"))
        out[B] = rows
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    fallback = bool(int(sys.argv[3])) if len(sys.argv) > 3 else True
    main(n=n, start=start, fallback=fallback)
