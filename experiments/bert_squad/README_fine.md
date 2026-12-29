# Fixed-configuration LR-TT runs (BERT-base, SQuAD v1.1)

`fine_bert_squad_lrtt.py` fine-tunes `bert-base-uncased` on SQuAD v1.1 with LR-TT analog
Q/K/V/O projections (the other encoder linear layers are frozen analog tiles, the QA head is
digital) and records tile diagnostics (norms, effective ranks, cosine similarities, per-cell
trajectories). The module constants at the top of the script hold the settings; their defaults
are the QKVO operating point (rank 32, `README_optuna.md`). Each file in `configs/` overrides
some of them for one run.

| Config group | Parameter set; what varies | Paper |
|---|---|---|
| `operating_point/first_last_tiles` | operating point; diagnostics of the first and the last LR-TT layer (layer-0 query, layer-11 attention output) | Extended Data Fig. 2 |
| `operating_point/qkvo_l0_l6_l11` | operating point; per-cell records of Q/K/V/O in layers 0, 6 and 11 | Extended Data Fig. 1f; Supplementary Fig. 7 |
| `rank_sweep_set/*` | best trial at each rank, r = 1 to 64; ideal transfer (`TRANSFER_METHOD` `set`) | Fig. 5d |
| `rank_sweep_onehot/*` | best trial at each rank, r = 1 to 64; one-hot transfer; effective rank of C and of C - C_0 of the first and the last LR-TT layer | Extended Data Fig. 3 |
| `asym_wmax_af0nz0/*` | operating point; r_AF and auxiliary weight bound | Fig. 5b; Supplementary Figs. 8a, 9a |
| `asym_wmax_af1nz0/*` | r_AF = 1 set; r_AF and auxiliary weight bound | Fig. 5b; Supplementary Figs. 8a, 9b |
| `noise_af1nz0/*` | r_AF = 1 set at r_AF = 1; r_noise | Fig. 5b; Supplementary Fig. 8b |
| `noise_af1nz1/*` | r_noise = 1 set at r_AF = 1; r_noise | Supplementary Fig. 8b |
| `noise_af0nz0/*` | operating point at r_AF = 1; r_noise | Supplementary Section 8 |

The parameter sets are those of `README_optuna.md`. In the file names, `af<x>` gives r_AF,
`nz<x>` gives r_noise and `wmax<x>` gives the auxiliary weight bound |w|max rounded to two
significant digits; `p` is the decimal point. The suffixes `af0nz0`, `af1nz0` and `af1nz1` of
the group names give the (r_AF, r_noise) at which the parameter set was tuned: the QKVO
operating point, the r_AF = 1 set and the r_noise = 1 set.

## Running

```bash
cd experiments/bert_squad
python fine_bert_squad_lrtt.py --config configs/operating_point/first_last_tiles.json --print-config
python fine_bert_squad_lrtt.py --config configs/operating_point/first_last_tiles.json --output-dir results/first_last_tiles
GPU=0 ./run_fine_configs.sh rank_sweep_set                     # one group, one run after the other
GPU=0 ./run_fine_configs.sh rank_sweep_set/fine_r32_set.json   # single configs (path relative to configs/)
GPU=0 ./run_fine_configs.sh                                    # every config
```

- `--config FILE.json` overrides constants with a JSON object `{"CONSTANT": value}`; constants
  that are not listed keep their defaults. Without `--config` the script runs the operating point.
- `--print-config` prints the effective constants as JSON and exits before any data or model is
  loaded.
- `--output-dir DIR` sets the output directory (default `results/BERT_SQUAD_LRTT_FINE` next to
  the script).
- `GRAD_ACCUM_STEPS` splits the batch of 48 into micro-batches, each with its own pulsed A/B
  update, so it is part of the run configuration; every config sets it to 1. The search recorded
  a factor of 2 at r = 1 (`README_optuna.md`), but the configs also use 1 at this rank.

`run_fine_configs.sh` runs the configs in the foreground on the GPU given by `GPU` (default 0;
`PYTHON` selects the interpreter) and stops at the first run that exits with an error. One run
takes approximately 2 to 3 hours on a single NVIDIA B200 GPU with diagnostics disabled, and
longer with them enabled. GPU training is not bitwise reproducible. Requirements: the package
(top-level README) and `requirements-paper.txt`; the checkpoint and the dataset are downloaded
from the Hugging Face hub on first use.

## Outputs

In `--output-dir` (`run_fine_configs.sh`: `$OUT_DIR/<group>/`, `OUT_DIR` default
`results/BERT_SQUAD_LRTT_FINE`):

- `WEIGHT_NAME`: the state dict of the best-F1 epoch;
- with `ENABLE_DIAGNOSTIC`: the diagnostic log `squad_diagnostic_log_<stamp>.json` (per-step
  tile records and the epoch history) and the plots `squad_*_<stamp>*.png`; `<stamp>` is
  `DIAG_STAMP` or, by default, `te<TRANSFER_EVERY>_r<LRTT_RANK>_<TRANSFER_METHOD>`;
- with `run_fine_configs.sh`: `runlog_<name>.txt`, the console output with the F1 and EM of
  every epoch.

wandb runs in offline mode and writes `./wandb` in the working directory. The diagnostic logs
use the code names of the factors (`A`: M x r, `B`: r x N; top-level README, Notation).
