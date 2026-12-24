"""Export the 500-seed results as tidy CSV files."""
import json, csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "results", "main_500seeds.json")))
methods = list(rows[0]["methods"].keys())

with open(os.path.join(HERE, "results", "main_500seeds.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "method", "J", "B_seg", "B_dec", "seconds"])
    for r in rows:
        for m in methods:
            d = r["methods"][m]
            w.writerow([r["seed"], m, d["J"], d["Bs"], d["Bd"], d["t"]])

J = {m: np.array([r["methods"][m]["J"] for r in rows]) for m in methods}
order = ["none", "random", "centrality", "mincut", "seg", "honeypot", "dec",
         "greedy", "DO"]
with open(os.path.join(HERE, "results", "main_500seeds_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "mean", "std", "ci95_halfwidth", "median"])
    for m in order:
        a = J[m]
        w.writerow([m, a.mean(), a.std(ddof=1),
                    1.96 * a.std(ddof=1) / np.sqrt(len(a)), np.median(a)])

print("wrote main_500seeds.csv and main_500seeds_summary.csv")
