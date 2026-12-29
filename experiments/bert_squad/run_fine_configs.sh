#!/usr/bin/env bash
# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.
#
# Run fine_bert_squad_lrtt.py for a set of configs, one after the other, in the foreground
# on one GPU.
#
#   GPU=0 ./run_fine_configs.sh                                  # every config under configs/
#   GPU=1 ./run_fine_configs.sh operating_point noise_af1nz0     # one or more config groups
#   ./run_fine_configs.sh rank_sweep_set/fine_r32_set.json       # single configs (relative to configs/)
#
# Config groups (README_fine.md describes them and lists the corresponding figures):
#   operating_point     operating point; diagnostics of the first and last LR-TT layer, per-cell records
#   rank_sweep_set      best trial at each rank; ideal transfer
#   rank_sweep_onehot   best trial at each rank; effective rank of C and of C - C_0
#   asym_wmax_af0nz0    operating point; sweep of r_AF and auxiliary weight bound
#   asym_wmax_af1nz0    r_AF = 1 set; sweep of r_AF and auxiliary weight bound
#   noise_af1nz0        r_AF = 1 set at r_AF = 1; r_noise sweep
#   noise_af1nz1        r_noise = 1 set at r_AF = 1; r_noise sweep
#   noise_af0nz0        operating point at r_AF = 1; r_noise sweep
#
# The outputs of a run go to $OUT_DIR/<group>/ (default: results/BERT_SQUAD_LRTT_FINE next
# to this script), its console output to $OUT_DIR/<group>/runlog_<name>.txt. PYTHON selects
# the interpreter (default: python). The script stops at the first run that exits with an
# error.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
GPU=${GPU:-0}
OUT_DIR=${OUT_DIR:-$HERE/results/BERT_SQUAD_LRTT_FINE}
PYTHON=${PYTHON:-python}

configs=()
if [ $# -eq 0 ]; then
    mapfile -t configs < <(find "$HERE/configs" -name '*.json' | sort)
else
    for arg in "$@"; do
        if [ -d "$HERE/configs/$arg" ]; then
            mapfile -t -O "${#configs[@]}" configs < <(find "$HERE/configs/$arg" -name '*.json' | sort)
        elif [ -f "$HERE/configs/$arg" ]; then
            configs+=("$HERE/configs/$arg")
        elif [ -f "$arg" ]; then
            configs+=("$arg")
        else
            echo "unknown config or group: $arg" >&2
            exit 1
        fi
    done
fi

echo "${#configs[@]} config(s) on GPU $GPU"
for cfg in "${configs[@]}"; do
    group=$(basename "$(dirname "$cfg")")
    name=$(basename "$cfg" .json)
    mkdir -p "$OUT_DIR/$group"
    log="$OUT_DIR/$group/runlog_$name.txt"
    echo "=== $cfg -> $log"
    CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" "$HERE/fine_bert_squad_lrtt.py" --config "$cfg" \
        --output-dir "$OUT_DIR/$group" 2>&1 | tee "$log"
done
