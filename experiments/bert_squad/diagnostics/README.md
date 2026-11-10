# Backward-gradient and sub-pulse diagnostics (BERT-base, SQuAD v1.1)

| Script | Paper | Default output directory |
|---|---|---|
| `backward_diagnostics.py`, then `plot_qzr_odr_maps.py` | Extended Data Fig. 1a,b | `./results/backward_diagnostics`, `./results/qzr_odr_maps` |
| `measure_gradient_distribution.py` | Extended Data Fig. 1c | `./results/gradient_distribution` |
| `plot_mu_ecdf.py`, `plot_subpulse_figures.py` (runs of `../tikitaka/run_subpulse_diagnostics.sh`) | Extended Data Fig. 1e | `./results/mu_ecdf`, `./results/subpulse_figures` |

The I/O-precision probe of Extended Data Fig. 1d and the sub-pulse runs are launched from `../tikitaka`
(`../tikitaka/README.md`).

Requirements: aihwkit from this repository (CUDA build), `torch`, `transformers`, `datasets`,
`evaluate`, `pandas`, `matplotlib`, `tqdm`; the runs need a GPU.
`measure_gradient_distribution.py` imports `../tikitaka/paper_experiment.py`. The scripts write
to `--out-dir` (`--output` for `plot_mu_ecdf.py`); the plotting scripts read the default output
directories of the runs they plot (`--data-dir`, `--results-dir`); `--help` lists the options of
each script.

## Running

```bash
cd experiments/bert_squad/diagnostics
python backward_diagnostics.py && python plot_qzr_odr_maps.py        # Extended Data Fig. 1a,b
python measure_gradient_distribution.py                               # Extended Data Fig. 1c
bash ../tikitaka/run_subpulse_diagnostics.sh                          # runs for Extended Data Fig. 1e
python plot_mu_ecdf.py && python plot_subpulse_figures.py             # Extended Data Fig. 1e
python backward_diagnostics.py --n-step 5 --batch-size 2 --out-dir ./results/smoke   # short test run
```

## Outputs

- `backward_diagnostics.py`: `qzr_odr_summary.csv` (QZR and ODR per layer and sublayer),
  `qzr_odr_steps.csv` (per step), `absmax_raw.npz` (per-vector absmax values) and
  `qzr_odr_overview.png`; `plot_qzr_odr_maps.py`: `qzr_odr_maps.pdf` and `qzr_odr_maps.png`
  (`qzr_odr_maps_<run_tag>.*` with `--run-tag`).
- `measure_gradient_distribution.py`: `grad_histograms.npz` (per-layer histograms of
  log10|g|), `grad_summary.csv`, `grad_raw_samples.npz` (gradient elements of the first steps)
  and `grad_pdf_log_all.png`.
- `plot_mu_ecdf.py`: `mu_distribution_measured_ecdf.png`; `plot_subpulse_figures.py`:
  `subpulse_overview.png`.
