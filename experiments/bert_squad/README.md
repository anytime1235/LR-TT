# BERT-base on SQuAD v1.1

Fine-tuning experiments of Fig. 5, Extended Data Figs. 1-3 and Supplementary Figs. 7-9. Each part has its own README:

| Part | Content | Paper | README |
|---|---|---|---|
| `optuna_bert_squad_lrtt.py`, `optuna_bert_squad_digital.py`, `optuna_bert_squad_digital_lora.py` | Optuna searches of LR-TT and of the digital full fine-tuning and LoRA baselines; parameter sets of the paper runs | Fig. 5a-d; Supplementary Figs. 8, 9 | `README_optuna.md` |
| `fine_bert_squad_lrtt.py`, `configs/`, `run_fine_configs.sh` | fixed-configuration LR-TT runs with tile diagnostics | Figs. 5b, 5d; Extended Data Figs. 1f, 2, 3; Supplementary Figs. 7-9 | `README_fine.md` |
| `tikitaka/` | Tiki-Taka and direct-SGD baselines, I/O-precision probe, sub-pulse update runs | Fig. 5a-d; Extended Data Figs. 1d, 1e; Supplementary Fig. 8 | `tikitaka/README.md` |
| `diagnostics/` | backward-gradient diagnostics and the plots of the sub-pulse runs | Extended Data Figs. 1a-c, 1e | `diagnostics/README.md` |
