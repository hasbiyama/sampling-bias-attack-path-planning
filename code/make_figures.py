"""Generate the figures used in the paper from the 500-seed results."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figs")
os.makedirs(FIG, exist_ok=True)

rows = json.load(open(os.path.join(HERE, "results", "main_500seeds.json")))
n = len(rows)
methods = ["none", "random", "centrality", "mincut", "seg", "honeypot", "dec", "greedy"]
labels = {
    "none": "no defence", "random": "random allocation",
    "centrality": "degree centrality", "mincut": "min-cut",
    "seg": "segmentation-only", "honeypot": "honeypot game",
    "dec": "deception-only", "greedy": "joint greedy", "DO": "double oracle",
}


def arr(m):
    return np.array([r["methods"][m]["J"] for r in rows])


def ci(a):
    return 1.96 * a.std(ddof=1) / np.sqrt(len(a))


plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
})

# ---------- Figure A: mean objective with 95% CI ----------
men = [arr(m).mean() for m in methods]
err = [ci(arr(m)) for m in methods]
fig, ax = plt.subplots(figsize=(6.2, 3.0))
colors = ["#9c9c9c"] * len(methods)
colors[methods.index("greedy")] = "#2c7fb8"
y = np.arange(len(methods))
ax.barh(y, men, xerr=err, color=colors, capsize=2.5, height=0.65)
ax.set_yticks(y)
ax.set_yticklabels([labels[m] for m in methods])
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("mean objective $J$ (500 seeds, $M{=}120$, 95% CI)")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_means.pdf"))
plt.close(fig)

# ---------- Figure B: distributions and paired differences ----------
show = ["none", "seg", "honeypot", "dec", "greedy"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.8))
data = [arr(m) for m in show]
bp = ax1.boxplot(data, tick_labels=[labels[m] for m in show], patch_artist=True, widths=0.6,
                 medianprops=dict(color="k"), showfliers=False)
for patch, m in zip(bp["boxes"], show):
    patch.set_facecolor("#2c7fb8" if m == "greedy" else "#c9d9e8")
ax1.set_ylabel("objective $J$")
ax1.tick_params(axis="x", rotation=25)
ax1.grid(axis="y", alpha=0.3)

d = arr("greedy") - arr("dec")
ax2.hist(d, bins=24, color="#2c7fb8", edgecolor="white")
ax2.axvline(0, color="k", lw=0.6)
ax2.axvline(d.mean(), color="#e6550d", lw=1.2, label=f"mean {d.mean():+.3f}")
ax2.set_xlabel("$J_{\\mathrm{greedy}} - J_{\\mathrm{dec\\text{-}only}}$")
ax2.set_ylabel("seeds")
ax2.legend(frameon=False, fontsize=8)
ax2.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_dist.pdf"))
plt.close(fig)

# ---------- Figure C: canonical phase diagram over (B, Gamma) ----------
sys.path.insert(0, HERE)
from segdec import core as C

n_paths, m_cost, W, q1, K = 4, 2, 10.0, 0.25, 3
tc = tuple(range(K + 1))
Bs = np.arange(0, 21)
Gs = np.linspace(0.5, 40, 80)
grid = np.zeros((len(Gs), len(Bs)))
for i, g in enumerate(Gs):
    for k, B in enumerate(Bs):
        val, j = C.canon_exact(n_paths, m_cost, int(B), W, g, q1, tc, K)
        grid[i, k] = 0 if j == 0 else (2 if j == n_paths else 1)

fig, ax = plt.subplots(figsize=(6.2, 3.4))
cmap = matplotlib.colors.ListedColormap(["#cfe8f3", "#fdae6b", "#a8dba8"])
ax.pcolormesh(Bs, Gs, grid, cmap=cmap, vmin=0, vmax=2, shading="nearest")
# overlay the threshold curve Gamma*(B)
bb = np.arange(n_paths * m_cost, 21)
xx = np.minimum(bb - (n_paths - 1) * m_cost, K)
gstar = W / ((1 - q1) ** (-xx) - 1)
ax.plot(bb, gstar, "k--", lw=1.2)
ax.set_xlabel("budget $B$")
ax.set_ylabel("intelligence value $\\Gamma$")
ax.set_ylim(Gs[0], Gs[-1])
from matplotlib.patches import Patch
handles = [Patch(facecolor="#cfe8f3", label="deception-only"),
           Patch(facecolor="#fdae6b", label="interior"),
           Patch(facecolor="#a8dba8", label="prevention")]
ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_phase.pdf"))
plt.close(fig)

# ---------- Figure D: greedy wall-clock scaling ----------
sc_path = os.path.join(HERE, "results", "scaling.json")
sc = json.load(open(sc_path)) if os.path.exists(sc_path) else None
if sc is not None:
    ns = [r[0] for r in sc]
    ts = [r[3] for r in sc]
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(ns, ts, "o-", color="#2c7fb8")
    ax.set_xscale("log")
    ax.set_xlabel("number of nodes $n$")
    ax.set_ylabel("greedy wall-clock (s)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_scaling.pdf"))
    plt.close(fig)

# ---------- Figure E: canonical detection-prevention frontier ----------
fr_path = os.path.join(HERE, "results", "frontier.json")
fr = json.load(open(fr_path)) if os.path.exists(fr_path) else None
if fr is not None:
    Bf = [r[0] for r in fr if r[1] == 0.5]
    J05 = np.array([r[3] for r in fr if r[1] == 0.5])
    J20 = np.array([r[3] for r in fr if r[1] == 20.0])
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(Bf, J05, "o-", color="#2c7fb8", ms=3, label="$\\Gamma=0.5$ (exact)")
    ax.plot(Bf, J20, "s--", color="#e6550d", ms=3, label="$\\Gamma=20$ (exact)")
    ax.set_xlabel("budget $B$")
    ax.set_ylabel("$J$")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_frontier.pdf"))
    plt.close(fig)

print("figures written to", FIG)
