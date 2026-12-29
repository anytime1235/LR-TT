# Optuna searches for BERT-base on SQuAD v1.1

| Script | Studies | Paper |
|---|---|---|
| `optuna_bert_squad_lrtt.py` | LR-TT: QKVO (operating point, rank sweep, A/B and C bit widths), FFN, ALL, `af1nz0` (r_AF = 1, r_noise = 0), `af1nz1` (r_AF = 1, r_noise = 1) | Fig. 5a-d; Supplementary Figs. 8, 9 |
| `optuna_bert_squad_digital.py` | digital full fine-tuning | Fig. 5a |
| `optuna_bert_squad_digital_lora.py` | digital LoRA (rank 32, alpha 64) | Fig. 5a |

Each script stores the trials of a study in an Optuna journal file, which
`optuna.load_study(study_name=<study>, storage=JournalStorage(JournalFileBackend(<file>)))`
loads. Requirements beyond the package: `optuna`, `optuna-integration` with `botorch`,
`transformers`, `datasets`, `evaluate`, `matplotlib` (all in `requirements-paper.txt`). The
checkpoint and the dataset are downloaded from the Hugging Face hub on first use.

## LR-TT studies

```bash
cd experiments/bert_squad
python optuna_bert_squad_lrtt.py --lora-target qkvo --search-space qkvo-r32 --print-config   # study name, journal, settings, search space
python optuna_bert_squad_lrtt.py --lora-target qkvo --search-space qkvo-r32                  # run trials of the QKVO study (rank 32)
python optuna_bert_squad_lrtt.py --lora-target qkvo --visualize                              # summary and plots of a study
```

The defaults are the common configuration of the paper's BERT-base LR-TT studies (Methods;
Supplementary Table 4); `--print-config` prints the resolved configuration and `--help` lists the
flags. `--n-trials` sets the number of new trials of a run.

The study name is derived from the configuration; runs with `--rank-sweep`, `--rank`,
`--ab-bits` or `--c-dw-min` keep the name of the QKVO study. The journal is
`<results-dir>/optuna_<study>.log` (`--results-dir`, default `./results/optuna_bert_squad_lrtt`);
launching the same configuration again, also from several processes, extends the study. At the
end of a run the script also writes `best_params_<study>.json`, `all_trials.json` and
`visualization.png` to the results directory (`--visualize` writes only the plot).
`--grad-accum-steps` splits the batch of 48 into micro-batches (default 1), each with its own
pulsed A/B update, so a parameter set is run with its recorded factor (`ga` below); the script
raises the factor of a trial when needed and records it with the trial as `grad_accum_steps`.

| Study | Command | Paper |
|---|---|---|
| QKVO | `--lora-target qkvo --search-space qkvo-r32` | Figs. 5a, 5b (left), 5c (left); Supplementary Figs. 8a, 9a |
| QKVO A/B bit widths | `--lora-target qkvo --ab-bits <b>` | Fig. 5c (right) |
| QKVO rank sweep | `--lora-target qkvo --rank-sweep` or `--rank <r>` | Fig. 5d |
| FFN | `--lora-target ffn` | Fig. 5a |
| ALL | `--lora-target all` | Fig. 5a |
| `af1nz0`: 6T1C asymmetry (r_AF = 1, r_noise = 0) | `--ab-device constantstep6t1cgamma --search-space wide` | Fig. 5b; Supplementary Figs. 8, 9b (through the configs of `README_fine.md`) |
| `af1nz1`: 6T1C device model (r_AF = 1, r_noise = 1) | `--ab-device 6t1c` | Fig. 5b (right); Supplementary Fig. 8b |

### Parameter sets of the paper

`lr` = peak learning rate, `tlr` = transfer learning rate, tau = transfer interval
(`transfer_every`), `flr` = learning rate of the A/B updates (`fast_lr`), `dw` = `ab_dw_min`,
`ga` = recorded `grad_accum_steps`. All sets use rank 32 and `c_dw_min` = 0.001953 (10 bit).

| Parameter set | Study | A/B bits | lr | tlr | tau | flr | dw | ga |
|---|---|---|---|---|---|---|---|---|
| QKVO operating point | QKVO | 10 | 1.108e-3 | 7.873e-4 | 8 | 0.6758 | 1.232e-4 | 1 |
| A/B 6-bit point | QKVO A/B bit widths | 6 | 3.280e-3 | 4.100e-4 | 1 | 3.024 | 3.906e-3 | 1 |
| A/B 8-bit point | QKVO A/B bit widths | 8 | 1.256e-3 | 8.581e-4 | 1 | 0.7456 | 3.863e-4 | 2 |
| A/B 12-bit point | QKVO A/B bit widths | 12 | 1.943e-3 | 3.189e-4 | 34 | 0.08609 | 3.731e-4 | 1 |
| A/B 14-bit point | QKVO A/B bit widths | 14 | 3.049e-3 | 9.187e-5 | 3 | 0.07463 | 2.724e-4 | 1 |
| FFN best trial | FFN | 10 | 1.985e-3 | 2.766e-4 | 5 | 0.3600 | 2.708e-4 | 2 |
| ALL best trial | ALL | 10 | 1.300e-3 | 6.487e-4 | 8 | 0.3942 | 1.319e-4 | 2 |
| r_AF = 1 set | `af1nz0` | 10 | 3.812e-3 | 1.808e-4 | 1 | 0.3000 | 1.953e-3 | 1 |
| r_noise = 1 set | `af1nz1` | 10 | 1.636e-3 | 1.825e-4 | 24 | 0.4443 | 4.533e-3 | 1 |

- best trial at each rank r (Fig. 5d): `lr`, `tlr`, tau, `flr` and `dw` as in the configs
  `rank_sweep_onehot/fine_r<r>_onehot.json` and `rank_sweep_set/fine_r<r>_set.json`
  (`README_fine.md`); `ga` = 2 at r = 1 and 1 at the other ranks; r = 32 is the operating point;
- C bit-width points (Fig. 5c (left)): the operating point with `c_dw_min` = 2/2^k, k = 6 to 9; `ga` = 1.

The 10-bit point of both bit-width sweeps is the operating point.

To run a parameter set, create or load its study, enqueue the set, and start the script with
the flags of its study except `--search-space` and `--rank-sweep`, the `ga` of the table as
`--grad-accum-steps` and `--n-trials 1`; a set that differs from the defaults in the rank, the
A/B bits or `c_dw_min` also needs `--rank`, `--ab-bits` or `--c-dw-min`. For example, the C
6-bit point:

```python
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

study = optuna.create_study(   # study name and journal path from --print-config
    study_name='<study>', direction='maximize', load_if_exists=True,
    storage=JournalStorage(JournalFileBackend('<journal>')))
study.enqueue_trial({'learning_rate': 1.108e-3, 'transfer_lr': 7.873e-4, 'transfer_every': 8,
                     'rank_exp': 5, 'fast_lr': 0.6758, 'ab_dw_min': 1.232e-4, 'c_dw_min': 0.03125})
```

```bash
python optuna_bert_squad_lrtt.py --lora-target qkvo --c-dw-min 0.03125 --grad-accum-steps 1 --n-trials 1
```

## Digital baselines

`optuna_bert_squad_digital.py` (full fine-tuning) and `optuna_bert_squad_digital_lora.py`
(LoRA; `--rank` and `--alpha`, default 32 and 64) search the learning rate for
`--lora-target {qkvo,ffn,all}`; `--n-trials` sets the number of trials. The other settings are
fixed in the scripts. The journals go to `./results/optuna_bert_squad_digital/<study>.log` and
`./results/optuna_bert_squad_digital_lora/<study>.log` below the current directory. A learning
rate of the table is run by enqueuing `{'learning_rate': <value>}` in a study as above (journal
`<study>.log` in the journal directory of the script) and starting the script with
`--study-name <study>`, the same `--lora-target` and `--n-trials 1`.

| `--lora-target` | Full fine-tuning learning rate (Fig. 5a) | LoRA learning rate (Fig. 5a) |
|---|---|---|
| `qkvo` | 1.509e-4 | 3.047e-4 |
| `ffn` | 8.501e-5 | 4.196e-4 |
| `all` | 5.094e-5 | 4.196e-4 |
