# segdec/calibrate_mobility.py
# Derive attacker mobility (fan-out = distinct destinations per source) and a
# logon-type summary from the LANL auth.txt.gz. Streams the gzip, so it never
# loads the file into memory. NOTE: fan-out is a hop-one breadth count, not a
# chain-length (patience) prior.
#
# auth.txt.gz columns (comma-separated, 9 fields):
#   0 time, 1 src_user@domain, 2 dst_user@domain, 3 src_computer,
#   4 dst_computer, 5 auth_type, 6 logon_type, 7 auth_orientation, 8 success
#
# We estimate:
#   * fan-out = number of DISTINCT destination computers a source computer
#               reaches over LogOn events (a lateral-movement proxy).
#   * skill   = share of interactive logon types (Interactive, RemoteInteractive,
#               CachedInteractive, Unlock) among LogOn events.
import gzip
import collections
import sys


INTERACTIVE = ("Interactive", "RemoteInteractive", "CachedInteractive", "Unlock")


def report(path, max_lines=None):
    reach = collections.defaultdict(set)   # src_computer -> set of dst_computer
    logon = collections.Counter()          # logon_type -> count
    interactive = 0
    n = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 9:
                continue
            reach[p[3]].add(p[4])
            lt = p[6]
            logon[lt] += 1
            if p[7] == "LogOn" and lt in INTERACTIVE:
                interactive += 1
            n += 1
            if max_lines is not None and n >= max_lines:
                break

    import numpy as np
    depths = np.array(sorted(len(v) for v in reach.values()))
    if depths.size == 0:
        print("no data")
        return
    print("events sampled:", n)
    print("source computers:", len(depths))
    print("fan-out (distinct dst per src): "
          "p50=%d p90=%d p95=%d max=%d" % (
              int(np.percentile(depths, 50)), int(np.percentile(depths, 90)),
              int(np.percentile(depths, 95)), int(depths.max())))
    p50, p90, p95 = (float(np.percentile(depths, 50)), float(np.percentile(depths, 90)),
                     float(np.percentile(depths, 95)))
    print("suggested fan-out (low, med, high attacker):",
          (round(p50), round(p90), round(p95)))
    print("interactive logon share: %.3f" % (interactive / max(1, n)))
    print("logon types:", dict(logon.most_common(8)))


if __name__ == "__main__":
    report(sys.argv[1], max_lines=int(sys.argv[2]) if len(sys.argv) > 2 else None)
