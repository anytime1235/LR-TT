# Regression trajectories (9x9 linear regression)

`regression_lrtt_scratch.py` trains LR-TT from scratch on a simulated 9x9 linear regression and
records the trajectory of the core tile C. `ScratchExperimentConfig` holds the settings.
`run_multi_param_experiments()` trains one model per configuration (a `label` plus
`ScratchExperimentConfig` overrides) on the same data and projects the C trajectories of all
configurations of the call onto one PCA basis.

| Entry point | Runs | Paper |
|---|---|---|
| `run_multi_param_experiments()` with the configurations below | r = 1, 2, 4 at tau = 1; r = 1 at tau = 10 and 100 | Fig. 4d,e |
| `python regression_lrtt_scratch.py --asymmetry-sweeps` | asymmetry sweeps of the core tile and of the A/B tiles | Supplementary Fig. 5 |

Requirements: the `aihwkit` of this repository (a CPU build is sufficient), `torch`, `numpy`,
`scipy`, `scikit-learn`, `pandas`, `matplotlib`, `tqdm`, `wandb`. Run from this directory; a
visible GPU is used, otherwise the CPU.

## Running

```python
from regression_lrtt_scratch import run_multi_param_experiments

fig4d = [{'label': f'r={r}, tau=1', 'lrtt_rank': r, 'lrtt_transfer_every': 1} for r in (1, 2, 4)]
fig4e = [{'label': f'r=1, tau={t}', 'lrtt_rank': 1, 'lrtt_transfer_every': t} for t in (10, 100)]
run_multi_param_experiments(fig4d + fig4e, complexity_level='medium', seed=42)   # both panels in one call
```

```bash
python regression_lrtt_scratch.py --asymmetry-sweeps --no-wandb   # Supplementary Fig. 5 [--results-dir DIR]
```

## Outputs

Each call of `run_multi_param_experiments()` (`--asymmetry-sweeps` makes two calls, one per
sweep) writes to the results directory (default `results/lrtt_scratch`; `--results-dir` on the
command line): `raw_data_<complexity>_seed<seed>_<timestamp>.pkl` (per configuration the
step-wise C, transfer flags, losses and norms, the final MSE and R^2 and the configuration),
`combined_{loss,norms,r2}_*.png` and `loss_surface_pca_<timestamp>.svg` (PCA projection of the
C trajectories).
