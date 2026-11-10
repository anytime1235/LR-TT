# MNIST scratch training with an LR-TT layer

Analog-tile simulations of a 784-256-10 MLP: the first layer is an LR-TT block (auxiliary
tiles A and B on the 6T1C device model, core tile C), followed by ReLU, a floating-point
classifier (`FloatingPointRPUConfig`) and `LogSoftmax` with NLL loss (Methods; Supplementary
Sections 5 and 8). `--mode decay` keeps A and B after every transfer (w/o reset); `--mode hybrid`
resets B to zero after every transfer (w/ reset, Supplementary Section 5). The scripts hold the
settings of the paper runs. A, B and tau follow the paper notation (top-level README,
Notation); tau is `TE` in the scripts (`--tes` of `run_erank_fixed_lr.py`, the second value
of `--cell` of `hp_search_grid.py`).

| Script | Runs | Paper |
|---|---|---|
| `hp_search_grid.py --mode decay` | search of `lr` and `tlr` per (rank, tau) cell | Fig. 4a |
| `hp_search_grid.py --mode hybrid` | the same with reset | Supplementary Figs. 6a, 6d (6d: difference to the decay search) |
| `sweep_ctile_bits_gamma.py` | search of `tlr` per (core-tile weight bits, core asymmetry factor AF^C) cell at rank 8, tau = 10 | Fig. 4b |
| `run_erank_fixed_lr.py --mode decay` | one run per (rank, tau) cell; effective rank of C - C_0 per epoch | Fig. 4c |
| `run_erank_fixed_lr.py --mode hybrid` | the same with reset | Supplementary Figs. 6b, 6c, 6e (6e: difference to the decay runs) |

Requirements: the `aihwkit` of this repository (CUDA build), `torch`, `torchvision`, and
`optuna` for the searches. Run the scripts from this directory; they use `cuda:0` (select the
GPU with `CUDA_VISIBLE_DEVICES`) and take `--data-dir` (default `./data`, MNIST is downloaded
if missing) and `--results-dir` (default `./results`). `erank.py` (entropy effective rank) and
`lrtt_training_utils.py` (`sync_fast_lr`, `reinit_b_gaussian`) are helpers.

## Running

```bash
python run_erank_fixed_lr.py --mode decay --ranks 8 --tes 10   # quick start: one cell of Fig. 4c
python run_erank_fixed_lr.py --mode decay                       # Fig. 4c
python run_erank_fixed_lr.py --mode hybrid                      # Supplementary Fig. 6b,c,e
python hp_search_grid.py --mode decay                           # Fig. 4a
python hp_search_grid.py --mode hybrid                          # Supplementary Fig. 6a,d
python sweep_ctile_bits_gamma.py                                # Fig. 4b
# one cell of the search (about 30 min), and one trial with given values
python hp_search_grid.py --mode decay --cell 8 10
python hp_search_grid.py --mode decay --cell 8 10 --lr 0.3 --tlr 0.00125
```

The quick start (rank 8, transfer interval 10 mini-batches) trains for 30 epochs and records
the test accuracy and the effective rank of the core-tile update after every epoch (about 97 %
test accuracy after 30 epochs; about two minutes on a GPU).

## Outputs

Under `--results-dir`:

- `erank_fixed_lr_{mode}/erank_C.csv`, one row per run and epoch with the columns
  `mode, rank, te, epoch, erank_dC, test_acc, num_transfers`, and `summary.json` (settings and
  the final values of every run);
- `hp_search_{mode}/results_partial.json` (written after every cell; a restarted search skips
  the cells found there), `results_final.json` (per cell `best_acc`, `best_lr`, `best_tlr`,
  `all_trials`) and `fixed_trials.json` (runs with `--lr`/`--tlr`);
- `ctile_bits_gamma_sweep/results_partial.json`, `results_final.json` (per cell `bits`,
  `dw_min`, `gamma`, `best_acc`, `best_tlr`, `all_trials`).
