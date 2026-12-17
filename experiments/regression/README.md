# Core-state trajectories on a 9x9 linear regression

LR-TT is trained from scratch on a simulated multi-output linear regression y = C* x + noise
(9 inputs, 9 outputs), and the core tile C is recorded after every update. The trajectories
C(t) of several configurations are projected onto one PCA basis and compared with a direct-C
SGD reference in FP32 (Fig. 4d,e; Supplementary Fig. 5). A, B, r and tau follow the paper
notation (top-level README, Notation).

| Script | Runs | Paper |
|---|---|---|
| `regression_lrtt_scratch.py --paper fig4` | SoftBounds core tile; r = 1, 2, 4 at tau = 1 and tau = 1, 10, 100 at r = 1 (5 runs; r = 1, tau = 1 is shared by both panels) | Fig. 4d,e |
| `regression_lrtt_scratch.py --paper supp5` | LinearStep core tile, r = 1, tau = 10; AF^C = 0, 1, 2, 5 and AF^{A,B} = 0, 1, 2, 5 (8 runs) | Supplementary Fig. 5a,b |
| `sgd_baseline.py` | direct-C SGD reference (FP32) on the same data | Fig. 4d,e; Supplementary Fig. 5 |
| `plot_trajectories.py --paper fig4` / `--paper supp5` | 3D trajectory panels from the outputs above | Fig. 4d,e; Supplementary Fig. 5 |

`regression_lrtt_scratch.py` holds the model, the training loop and the settings
(`ScratchExperimentConfig`); `paper_param_configs(name)` returns the run configurations of a
figure (`fig4`, `fig4d`, `fig4e`, `supp5`, `supp5a`, `supp5b`, the choices of `--paper`) and
`run_multi_param_experiments()` trains them one after the other on the same data.

Requirements: the `aihwkit` of this repository (a CPU build is sufficient), `torch`, `numpy`,
`scipy`, `scikit-learn`, `pandas`, `matplotlib`, `tqdm`, `wandb` (imported; logging is off
with `--no-wandb`). Run the scripts from this directory; the LR-TT runs use a visible GPU,
otherwise the CPU, and `sgd_baseline.py` runs on the CPU.

## Settings

Common to all runs:

- Problem: target C* with entries drawn from U[-0.8, 0.8] (complexity level `medium`), ternary
  inputs x in {0, 0.5, 1}^9, Gaussian output noise of standard deviation 0.02, 200 training
  samples and 200 held-out samples (validation and test), seed 42.
- Training: batch size 1, MSE loss, gradient-norm clipping at 2.0, at most 2000 epochs, early
  stopping with a patience of 7 epochs on the validation MSE; C_0 = 0.
- LR-TT: learning rate 0.003, transfer rate 0.3 (`lora_alpha`; in the code it is multiplied by
  the learning rate, `scale_transfer_lr`), rank-wise one-hot transfer to C every tau updates
  with pulse trains of length 10, A and B kept after every transfer (w/o reset; B = 0 and A
  Kaiming-initialized at the start), A/B retention with a lifetime of 1000 updates (99.9 % kept
  per update).
- A/B tiles: 6T1C device model (LinearStep fit: step 0.001981, bounds +-1, directional slopes
  gamma_up = -0.1678 and gamma_down = 0.1410, device-to-device and cycle-to-cycle variation).
- Updates by stochastic pulses (`STOCHASTIC_COMPRESSED`, bit length 10); ideal forward and
  backward I/O.

Per figure:

- Fig. 4d,e: SoftBounds core tile (step 0.0008, bounds +-1, device-to-device variation of the
  up/down asymmetry of 1 %). Panel d: r = 1, 2, 4 at tau = 1; panel e: tau = 1, 10, 100 at
  r = 1.
- Supplementary Fig. 5: LinearStep core tile (step 0.0008, bounds +-1) with device-to-device
  variation (10 % of the step, 5 % of the slopes, 1 % of the up/down asymmetry) and
  cycle-to-cycle variation (30 % of the step), r = 1, tau = 10. The asymmetry factor AF is the
  common magnitude |gamma| of the two directional slopes (gamma_up = -AF, gamma_down = +AF).
  Panel a: AF^C = 0, 1, 2, 5 of the core tile, A/B tiles at the 6T1C fit. Panel b:
  AF^{A,B} = 0, 1, 2, 5 of the A/B tiles, core tile at the 6T1C-fit slopes.
- Direct-C SGD reference: C trained directly as a 9x9 FP32 matrix with plain SGD (learning
  rate 0.01) on the same data, with the same per-epoch sample order, clipping and early
  stopping as above; the best state is restored for the test metrics.

In the code and the run labels, r is `lrtt_rank`, tau is `lrtt_transfer_every` (label
`r=<r>, tau=<tau>`), and AF^C and AF^{A,B} are set through `c_gamma_up`/`c_gamma_down` and
`ab_gamma_up`/`ab_gamma_down` (labels `C gamma=<AF>` and `AB gamma=<AF>`).

## Running

```bash
python regression_lrtt_scratch.py --paper fig4  --no-wandb --results-dir results/fig4
python regression_lrtt_scratch.py --paper supp5 --no-wandb --results-dir results/supp5
python sgd_baseline.py --results-dir results/sgd

python plot_trajectories.py --paper fig4 --data results/fig4/raw_data_medium_seed42_*.pkl \
    --sgd results/sgd/raw_data_sgd_medium_seed42.pkl --out results/fig4/fig4de.png
python plot_trajectories.py --paper supp5 --data results/supp5/raw_data_medium_seed42_*.pkl \
    --sgd results/sgd/raw_data_sgd_medium_seed42.pkl --out results/supp5/supp_fig5.png
```

Each `--paper` run writes a new timestamped `raw_data_*.pkl`, so use one results directory per
run (or pass the single pickle to `--data`). `regression_lrtt_scratch.py --epochs N` limits the
number of training epochs (for a quick check, e.g. `--epochs 2`).
`plot_trajectories.py` fits one PCA basis on the step-wise C of all LR-TT runs of the figure
(both panels) together with C*; the SGD trajectory is only projected onto it. Each panel shows
(PC1, PC2, ||C(t) - C*||_F) with markers every 1000 steps (Fig. 4d) or 5000 steps (Fig. 4e,
Supplementary Fig. 5), the start C_0 = 0 and the target C*. Other layouts are set with
`--panel NAME LABELS EVERY [CMAP]` (labels separated by `;`) and `--name [PANEL:]LABEL TEXT`
instead of `--paper`; `--out` accepts `.png`, `.pdf` and `.svg`.

The analog runs use stochastic pulses and sample the device variations, so repeated runs give
statistically equivalent rather than identical trajectories; the SGD reference is
deterministic (it stops at epoch 131 with a validation MSE of about 4e-4).

## Outputs

`regression_lrtt_scratch.py --paper ...` writes to `--results-dir` (default
`results/lrtt_scratch`): `raw_data_<complexity>_seed<seed>_<timestamp>.pkl` (per run label
the step-wise C, transfer flags, losses and norms, the per-epoch train and validation loss,
the final test MSE and R^2 and the configuration), `combined_{loss,norms,r2}_*.png` and
`loss_surface_pca_<timestamp>.svg` (2D PCA projection of the C trajectories over the loss
surface). `sgd_baseline.py` writes `raw_data_sgd_<complexity>_seed<seed>.pkl` in the same
format (label `SGD (direct C)`). `plot_trajectories.py` writes the files given with `--out`
and prints the explained variance of PC1 and PC2.
