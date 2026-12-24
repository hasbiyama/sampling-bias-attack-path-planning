"""Parallel driver for the main study over a range of seeds.

Usage:
    python run_more.py N [start] [M] [fallback]
        M          : sampled paths per type (default 120)
        fallback   : 1 = reachability fallback on (default), 0 = off (optimistic)
"""
import sys, os, json, time
from concurrent.futures import ProcessPoolExecutor
from functools import partial


def work(seed, M, fallback):
    from segdec import core as C
    return C.main_seed(seed, M=M, fallback=fallback)


def main(n=100, start=1, workers=8, M=120, fallback=True):
    seeds = list(range(start, start + n))
    fn = partial(work, M=M, fallback=fallback)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(fn, seeds)):
            rows.append(r)
            if (i + 1) % 10 == 0:
                print("done %d/%d elapsed %.1fs" % (i + 1, n, time.time() - t0), flush=True)
    os.makedirs("results", exist_ok=True)
    out = "results/main_%dseeds.json" % n
    if M != 120:
        out = "results/main_%dseeds_M%d.json" % (n, M)
    if not fallback:
        out = out.replace(".json", "_nofallback.json")
    json.dump(rows, open(out, "w"), indent=1)
    from segdec import core as C
    print(json.dumps(C.stats_from_rows(rows), indent=1))
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    fallback = bool(int(sys.argv[4])) if len(sys.argv) > 4 else True
    main(n, start, M=M, fallback=fallback)
