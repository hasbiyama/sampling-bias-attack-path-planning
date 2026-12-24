# Code: The Sampling Bias of Attack-Path Planning

Python implementation behind the paper. The package is `segdec`; the top-level
scripts are the drivers that reproduce each table and figure.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install numpy scipy matplotlib networkx sympy
```

## Reproduce

```powershell
python run_more.py 500 1          # M=120 main study -> results/main_500seeds.json
python run_more.py 500 1 30 0     # M=30 optimistic comparison (fallback off)
python run_budgets.py 500 1       # B=24,48 budget sweep -> main_500seeds_B{24,48}.json
python run_budgets.py 500 1 0     # fallback-off parity check
python run_scale_seeds.py 30      # paired joint-vs-deception over 30 seeds per size
python run_gamma_sweep.py 15      # gamma sweep at n=300, B=40
python run.py frontier            # canonical detection-prevention sweep
python run.py scaling             # greedy wall-clock to 10^4 nodes (fan-out cap 12)
python run.py online              # flat Monte Carlo / REINFORCE / wait / alert-greedy
python export_results.py          # tidy CSVs for the released dataset
python make_figures.py            # figures into figs/ (reads scaling.json, frontier.json)
python verify_math.py             # SymPy identity and DRO LP checks
```

## Calibration (optional)

`segdec/calibrate_lanl.py` (degree statistics) and
`segdec/calibrate_mobility.py` (fan-out and logon-type statistics) ingest the
LANL `auth.txt.gz`, which is not bundled and is not required for the main
results. Download from <https://csr.lanl.gov/data/cyber1/>.

## Emulation

`emulation/` holds the Dockerfile, nftables ACL script, Dionaea config, and the
run scripts for the containerised emulation protocol.
