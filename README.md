# Code for: The Sampling Bias of Attack-Path Planning

Source code, experiment drivers, and result files for *The Sampling Bias of
Attack-Path Planning: Deception and Segmentation under Two-Sided Partial
Observability* (Hasbi Ash, Heriot-Watt University).

## Contents

| Path | What it is |
|---|---|
| `code/` | The Python implementation (`segdec` package, drivers, emulation, results). |
| `code/results/` | Raw result files (JSON/CSV) underlying the paper's tables. |
| `figs/` | The figures produced by `make_figures.py`. |

## Reproducing the results

```powershell
cd code
python -m venv .venv
.\.venv\Scripts\activate
pip install numpy scipy matplotlib networkx sympy

python run_more.py 500 1          # M=120 main study -> results/main_500seeds.json
python run_budgets.py 500 1       # B=24,48 budget sweep
python run_scale_seeds.py 30      # paired joint-vs-deception scaling
python run_gamma_sweep.py 15      # gamma sweep at n=300, B=40
python run.py frontier            # canonical detection-prevention sweep
python run.py scaling             # greedy wall-clock to 10^4 nodes
python run.py online              # online stage
python export_results.py          # tidy CSVs
python make_figures.py            # figures into figs/
python verify_math.py             # SymPy identity and DRO LP checks
```

## Emulation

`code/emulation/` holds the Dockerfile and scripts for the containerised
emulation (nftables ACLs plus a source-built Dionaea honeypot).

## Calibration (optional)

The LANL `auth.txt.gz` consumed by `segdec/calibrate_lanl.py` and
`segdec/calibrate_mobility.py` is large (~7 GB) and optional, so it is not
tracked in the repository. Download it from
<https://csr.lanl.gov/data/cyber1/> and place it at `code/data/auth.txt.gz` if
you want to re-run the calibration; the paper's main results do not need it.

## AI use

DeepSeek (via the DeepSeek Harness) and Qwen4-Max were used to check LaTeX
syntax, fix grammar, run experiments, clean up source code, and validate the
bibliography.
