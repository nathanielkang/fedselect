# FedSelect

**When each organization reveals outcomes only for the actions it takes, averaging those labels estimates the wrong population.**

FedSelect estimates population counterfactual risk under decision-selective labeling in federated learning. Each client fits a local selection model, receives a leave-one-client-out outcome bridge from the other clients' coefficients, and sends only doubly robust moment totals and sums of squares. Optional Gaussian noise is applied to that final aggregate only; the coefficient exchange is not noised.

## Decision-selective labeling

Private approval policies censor opposite regions. Revealed-label means miss the population target. Own propensity plus an other-client bridge recovers it.

<p align="center">
  <img src="docs/figures/fig_motivation.png" alt="Three-panel motivation: private policies, revealed-label bias, federated correction" width="96%">
</p>

## Coefficient and moment exchange

Clients keep raw records local. The server returns a leave-one-client-out bridge, then aggregates moment payloads \((T_k, Q_k, n_k)\). Blind regions that another client covers stay in the estimate; only the common unlabeled region needs an interval.

<p align="center">
  <img src="docs/figures/fig_framework.png" alt="FedSelect client–server coefficient exchange and moment exchange" width="96%">
</p>

## Estimation bias

Mean absolute estimation bias across generators. Lower is better. Whiskers are the standard deviation across seeds.

<p align="center">
  <img src="docs/figures/fig_results.png" alt="Mean absolute bias by method on a log scale" width="92%">
</p>

## Quick start

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:    source .venv/bin/activate
pip install -r requirements.txt
```

Put this directory on `PYTHONPATH`:

```bash
# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
# Unix
export PYTHONPATH="$PWD"
```

Smoke:

```bash
python scripts/run_idea1_smoke.py --seed 42 --out-dir results/idea1_smoke
```

Exit code `0` means at least one data-generating process passed the identification-style kill gate. Outputs land under `results/` (gitignored).

Optional private release of the aggregate:

```bash
python scripts/run_idea1_smoke.py --seed 42 --dp-eps 1.0 --out-dir results/idea1_smoke_dp
```

## Main evaluation scripts

| Script | Role |
|--------|------|
| `scripts/run_idea1_smoke.py` | Fast local smoke / kill gate |
| `scripts/run_idea1_v2_baselines.py` | V2 baseline matrix |
| `scripts/run_idea1_e5_matrix.py` | Larger multi-seed stress matrix |
| `scripts/run_idea1_ablation.py` | Ablation grid |
| `scripts/run_loco_ablation.py` | Leave-one-client-out bridge ablation |
| `scripts/extract_table2_v2_gate.py` | Summarize V2 gate metrics from local logs |
| `scripts/run_v2_dp_fig5.py` | Differential-privacy figure helper (local outputs) |

## Layout

```
src/                 estimators and generators
scripts/             smoke, baselines, ablations
docs/figures/        README plates (motivation, framework, results)
figures/             additional plot assets
results/             local outputs (gitignored)
```

## Notes

- Public mirror is **code only** — no manuscript TeX/PDF.
- Re-run scripts locally to reproduce metrics; do not expect precomputed `results/` in this repository.
