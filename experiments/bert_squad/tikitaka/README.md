# Tiki-Taka and direct-SGD baselines (BERT-base, SQuAD v1.1)

`paper_experiment.py` trains the analog baselines, Tiki-Taka with a full-size auxiliary tile
(`--method ttv1`, TT) and direct SGD without an auxiliary tile (`--method single_rpu`, Single
RPU), and the ideal-device I/O-precision probe (`--method ideal`), as one run (`--mode fixed`)
or an Optuna TPE study (`--mode tpe`); `--help` lists every option. Its analog configurations
(`rpu_configs.py`) use upstream aihwkit components only. The launchers hold the settings of the
paper runs; their headers list the launcher-specific variables and the output directories.
Requirements: the CUDA build of this repository and `requirements-paper.txt`; the checkpoint,
the dataset and the SQuAD metric are downloaded from the Hugging Face hub on first use. A
5-epoch run takes about two hours on one GPU, a TPE study several days.

| Launcher | Runs | Paper |
|---|---|---|
| `run_qkv_individual_sensitivity.sh`, `run_sensitivity_sweep*.sh` | I/O-precision probe, one sublayer group at 4-7 bit | Extended Data Fig. 1d |
| `run_subpulse_diagnostics.sh` | `single_rpu` update diagnostics per bit width | Extended Data Fig. 1e |
| `run_directsgd.sh` | TPE, direct SGD | Fig. 5c (left) |
| `run_bitseed.sh` | fixed runs, direct SGD and TT at weight bits 6-10 (TT: core tile) | Fig. 5c (left) |
| `run_allanalog_flr.sh` (`qkvo` or `ffn`) | TPE, TT, QKVO or FFN trained | Figs. 5a, 5c (left) |
| `run_auxbit_6_8.sh`, `run_auxbit_10.sh`, `run_auxbit_12_14.sh` | TPE per auxiliary bit width | Figs. 5a, 5c (right), 5d |
| `run_all_flr.sh` | TPE, TT, all 72 layers trained | Fig. 5a |
| `run_6t1c_af1.sh`, `run_6t1c_full.sh` | TPE, 6T1C auxiliary tile at (r_AF, r_noise) = (1, 0) and (1, 1) | Fig. 5b; Supplementary Fig. 8 |
| `run_af_noise_tuned_sweep.sh <axis> <set>` | fixed runs along r_AF or r_noise | Fig. 5b; Supplementary Fig. 8 |

## Running

```bash
cd experiments/bert_squad/tikitaka
GPU=0 bash run_bitseed.sh                          # foreground, CUDA device 0
GPU=1 BITS=14 bash run_auxbit_12_14.sh             # a subset of the bit widths
bash run_auxbit_12_14.sh --status                  # finished trials per bit width
GPU=0 bash run_af_noise_tuned_sweep.sh af af0nz0   # also: af af1nz0, noise af1nz0, noise af1nz1
python tools/collect_af_noise.py                   # tables of the sweep points
python tools/export_sweep.py <sweep_root> <out_dir> [label]

# one fixed TT run with the af0nz0 set (Figs. 5a, 5c (right), 5d)
python paper_experiment.py --mode fixed --method ttv1 --seed 42 \
    --target-layers all_train_attention --epochs 5 --batch-size 48 \
    --gamma 0.0 --with-reset-prob 0 --units-in-mbatch true --scale-transfer-lr false \
    --device-type constant_step --device-type-slow constant_step \
    --n-bits 10 --n-bits-slow 10 --io-bits 8 --out-noise 0.04 --noise-management abs_max \
    --desired-bl 31 --warmup-ratio 0.039566 --min-lr-rate 0.0 \
    --analog-lr 0.0118616 --fast-lr 1.7069 --transfer-lr 0.0172184 --transfer-every 6 \
    --w-max-fast 2.3834 --classifier-lr 0.0031826 --ln-lr 0.0031826 \
    --output-dir results/ttv1_qkvo_af0nz0
```

- All launchers take `GPU` (default 0), `PYTHON` and `RESULTS_ROOT` (default `results/` in
  this directory).
- Several instances of `run_auxbit_6_8.sh` or `run_auxbit_12_14.sh`, each in its own shell on
  its own GPU, take different bit widths (marker directories `claims/bit<B>`).
- In `fixed` mode, pass `--ln-lr` equal to `--classifier-lr` to reproduce a TPE trial (the TPE
  studies tie the two).
- A parameter set of the table below is run in fixed mode with the command above and its
  `--target-layers`, `--n-bits` and values. For the 6T1C sets, `--device-type constant_step`
  and `--n-bits 10` are replaced by the auxiliary-tile options of `run_6t1c_af1.sh` and
  `run_6t1c_full.sh`: `--device-type linear_step --dw-min 0.001981`, `--ls-gamma-up-ratio` and
  `--ls-gamma-down-ratio` r_AF, `--ls-noise-ratio` r_noise. `run_af_noise_tuned_sweep.sh` runs
  the `af0nz0`, `af1nz0` and `af1nz1` sets on this 6T1C auxiliary-tile model.
- The 8-bit reference run of the I/O-precision probe is the command of a one-epoch probe
  launcher without `--per-layer-bits`.

## Outputs

- Run directory (`--output-dir` of a fixed run; `trial_<NNNN>/` in `--output-dir` for each TPE
  trial): `config.json` (applied settings, I/O per path in `io_resolved`), `training_log.csv` and
  `summary.json` (not written for a pruned trial). The TPE launchers keep the study database in
  `db/<study>.db` (`--db-dir`).
- I/O-precision probe: `RESULTS_ROOT/io_precision_probe/sens_<group>_<bits>b[_1ep]/` and a log of
  the same name.
- Sub-pulse diagnostics: `RESULTS_ROOT/subpulse_diagnostics/single_rpu_stoch_<bits>b/` with
  `update_diagnostics.csv`, `update_diagnostics_summary.json` and `mu_distribution.json`;
  `../diagnostics/plot_mu_ecdf.py` and `plot_subpulse_figures.py` read these directories.
- `tools/collect_af_noise.py [studies_root] [out_dir]` (defaults `results/` and
  `<studies_root>/exports/ttv1_af_noise_sweeps`): `af_noise_sweep.csv`, `epoch_metrics.csv`,
  `best_f1_vs_af.csv`, `best_f1_vs_noise.csv` and the `PROVENANCE_<set>.txt` files;
  `tools/export_sweep.py`: `runs.csv`, `epoch_metrics.csv`, `runs.json`.

## Parameter sets of the paper runs

Best trials of the TPE studies. All TT sets use a 10-bit core tile and
`--analog-lr 0.011861648510064505`; `ln_lr` = `classifier_lr`; `-`: option not passed
(`w_max_fast`: auxiliary range +-1.0; aux. bits: the 6T1C sets use `--dw-min 0.001981`).

| Parameter set (study) | `--target-layers` | aux. bits | `transfer_every` | `fast_lr` | `transfer_lr` | `w_max_fast` | `classifier_lr` | Paper |
|---|---|---|---|---|---|---|---|---|
| TT QKVO (`ttv1_flr_qkvo`) | `all_train_attention` | 10 | 1 | 1.4450 | 0.0085548 | - | 0.0023624 | Fig. 5c (left) |
| TT FFN (`ttv1_flr_ffn`) | `all_train_ffn` | 10 | 2 | 0.28016 | 0.011635 | - | 0.0014595 | Fig. 5a |
| TT ALL (`ttv1_flr_all`) | `all` | 10 | 3 | 0.56038 | 0.015402 | - | 0.0056464 | Fig. 5a |
| auxiliary 6 bit (`ttv1_auxbit06b_refine20`) | `all_train_attention` | 6 | 2 | 0.11054 | 0.18011 | 0.17146 | 0.0022988 | Fig. 5c (right) |
| auxiliary 8 bit (`ttv1_auxbit08b_refine20`) | `all_train_attention` | 8 | 1 | 0.56131 | 0.15753 | 0.10538 | 0.00060229 | Fig. 5c (right) |
| `af0nz0`: auxiliary 10 bit (`ttv1_auxbit10b_anchor87`) | `all_train_attention` | 10 | 6 | 1.7069 | 0.017218 | 2.3834 | 0.0031826 | Fig. 5a-d; Supplementary Fig. 8 |
| auxiliary 12 bit (`ttv1_auxbit12b_flr_qkvo`) | `all_train_attention` | 12 | 3 | 1.8092 | 0.16590 | 0.11712 | 0.0020773 | Fig. 5c (right) |
| auxiliary 14 bit (`ttv1_auxbit14b_flr_qkvo`) | `all_train_attention` | 14 | 6 | 0.38303 | 0.27584 | 0.48438 | 0.0022663 | Fig. 5c (right) |
| `af1nz0`: 6T1C tile, r_AF = 1, r_noise = 0 (`ttv1_6t1c_af1_qkvo`) | `all_train_attention` | - | 1 | 1.8513 | 0.037767 | 3.9437 | 0.0030134 | Fig. 5b; Supplementary Fig. 8 |
| `af1nz1`: 6T1C tile, r_AF = 1, r_noise = 1 (`ttv1_6t1c_full_qkvo`) | `all_train_attention` | - | 1 | 0.31831 | 0.078556 | 1.0021 | 0.0018933 | Fig. 5b; Supplementary Fig. 8 |

Direct SGD (`sgd_10b_allanalog_qkvo`, Fig. 5c (left)): `analog_lr` 0.0099375, `classifier_lr` =
`ln_lr` 0.0023668; `run_bitseed.sh` runs it and the TT QKVO set at weight bits 6-10.
