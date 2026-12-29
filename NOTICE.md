# Notice

This repository is a modified version of the IBM Analog Hardware Acceleration
Kit (aihwkit), version 1.0.0, git commit `e1037c2a` of
<https://github.com/IBM/aihwkit> (Copyright 2020, 2021, 2022, 2023, 2024 IBM,
MIT License). The simulator infrastructure -- analog tiles, device models, the
C++/CUDA RPU engine and the PyTorch bindings -- is IBM's work and is
redistributed here unchanged except for the files listed in
`CHANGES_FROM_AIHWKIT.md`.

The Low-Rank Tiki-Taka (LR-TT) training algorithm, its Python implementation,
the small C++/CUDA changes that support fixed-scaling pulsed updates, and,
except for the parts named below, all experiment, figure and analysis scripts
were written by Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim (Seoul
National University). These additions and modifications are Copyright (c) 2025,
2026 by the authors and are released under the same MIT License; the full
license text, including IBM's original copyright notice, is in `LICENSE`.

The SQuAD preprocessing and answer post-processing in `experiments/bert_squad/`
are adapted from the Hugging Face question-answering examples (Copyright The
HuggingFace Team, Apache License 2.0). The linear learning-rate schedule with
warm-up is adapted from Hugging Face Transformers (Copyright 2018 The Google AI
Language Team Authors and The HuggingFace Inc. team, Apache License 2.0). A copy
of this license is in `experiments/bert_squad/LICENSE-APACHE-2.0`.

Source files taken from aihwkit keep their original IBM copyright header;
modified source files carry an additional "Modifications" line, and new source
files carry the authors' header. The LR-TT modules that started from aihwkit
code (`lrtt_config.py`, `lrtt_python.py`, `lrtt_controller.py`,
`lrtt_tile.py`, `lrtt_kernels.py` and `lrtt_grad_accum_patch.py`) keep the IBM
header with the Modifications line.

This project is not affiliated with or endorsed by IBM.
