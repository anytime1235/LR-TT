#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Direct-C SGD reference for the 9x9 regression task (Fig. 4d,e, Supplementary Fig. 5).

The 9x9 matrix C is trained directly in FP32 with plain SGD, starting from C0 = 0, on the
same target, training/validation data and per-epoch sample order as the LR-TT runs of
regression_lrtt_scratch.py (batch size 1, MSE loss, gradient-norm clipping at 2.0).
Early stopping: patience of 7 epochs on the validation loss, checked after every epoch; the
best state is restored for the final test metrics.

The output pickle has the format of the raw_data pickles of run_multi_param_experiments()
(label 'SGD (direct C)') and can be passed to plot_trajectories.py with --sgd.

Usage:
    python sgd_baseline.py [--results-dir DIR] [--lr 0.01] [--seed 42]
"""

import argparse
import copy
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from regression_lrtt_scratch import (
    ScratchExperimentConfig,
    generate_target_dataset,
)

LABEL = 'SGD (direct C)'

# Problem and training settings shared with the LR-TT runs
SETTINGS = {
    'input_dim': 9,
    'output_dim': 9,
    'D_prime_train_size': 200,
    'D_prime_test_size': 200,
    'noise_std': 0.02,
    'input_type': 'ternary',
    'custom_input_file': None,
    'lrtt_batch_size': 1,
    'lrtt_epochs': 2000,
    'lrtt_patience': 7,
    'lrtt_grad_clip': 2.0,
}


def make_config() -> ScratchExperimentConfig:
    """Data configuration with the settings above set explicitly."""
    config = ScratchExperimentConfig()
    for key, value in SETTINGS.items():
        setattr(config, key, value)
    return config


def mse_on(model: nn.Module, X: torch.Tensor, Y: torch.Tensor) -> float:
    with torch.no_grad():
        return F.mse_loss(model(X), Y).item()


def record(step, epoch, batch_idx, batch_loss, C):
    """One training_history entry (same keys as the LR-TT raw data)."""
    return {
        'step': step,
        'epoch': epoch,
        'batch_idx': batch_idx,
        'batch_loss': batch_loss,
        'is_transfer': False,
        'C_matrix': C.copy(),
        'A_norm': 0.0,
        'B_norm': 0.0,
        'C_norm': float(np.linalg.norm(C)),
        'delta_W_norm': 0.0,
    }


def train_sgd(lr: float = 0.01, seed: int = 42, complexity_level: str = 'medium') -> dict:
    """Train C directly with SGD; returns the raw_data entry of the run."""
    config = make_config()
    train_ds = generate_target_dataset(complexity_level, config, train=True, seed=seed)
    val_ds = generate_target_dataset(complexity_level, config, train=False, seed=seed)
    X_val, Y_val = val_ds.tensors

    model = nn.Linear(config.input_dim, config.output_dim, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)

    # Same random state before the first epoch as the LR-TT runs (sets the sample order)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_loader = DataLoader(train_ds, batch_size=config.lrtt_batch_size, shuffle=True)

    C = model.weight.detach().numpy()
    training_history = [record(0, 0, -1, float('nan'), C)]
    epoch_history = []
    best_val, best_state, patience = float('inf'), None, 0
    step = 1

    for epoch in range(config.lrtt_epochs):
        model.train()
        train_loss = 0.0
        for batch_idx, (X_batch, Y_batch) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = F.mse_loss(model(X_batch), Y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.lrtt_grad_clip)
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
            training_history.append(
                record(step, epoch, batch_idx, loss.item(), model.weight.detach().numpy()))
            step += 1

        train_loss /= len(train_loader.dataset)
        val_loss = mse_on(model, X_val, Y_val)
        epoch_history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: Train={train_loss:.6f}, Val={val_loss:.6f}")

        if val_loss < best_val:
            best_val, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if patience >= config.lrtt_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    model.load_state_dict(best_state)
    test_ds = generate_target_dataset(complexity_level, config, train=False, seed=seed)
    X_test, Y_test = test_ds.tensors
    with torch.no_grad():
        Y_pred = model(X_test)
        mse = F.mse_loss(Y_pred, Y_test).item()
        ss_res = ((Y_test - Y_pred) ** 2).sum().item()
        ss_tot = ((Y_test - Y_test.mean()) ** 2).sum().item()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    print(f"Steps: {step - 1}, best val loss: {best_val:.6f}, test MSE: {mse:.6f}, R^2: {r2:.4f}")

    run_config = dict(SETTINGS, optimizer='SGD', lr=lr, seed=seed,
                      complexity_level=complexity_level, c_init_value=0.0)
    return {
        'training_history': training_history,
        'epoch_history': epoch_history,
        'final_mse': mse,
        'final_r2': r2,
        'config': run_config,
    }


def main():
    parser = argparse.ArgumentParser(description='Direct-C SGD reference for the regression task')
    parser.add_argument('--results-dir', type=str, default='results/lrtt_scratch',
                        help='Output directory (default: results/lrtt_scratch)')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate (default: 0.01)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--complexity', type=str, default='medium',
                        choices=['simple', 'medium', 'complex'],
                        help='Target complexity level (default: medium)')
    args = parser.parse_args()

    result = train_sgd(lr=args.lr, seed=args.seed, complexity_level=args.complexity)
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, f'raw_data_sgd_{args.complexity}_seed{args.seed}.pkl')
    with open(path, 'wb') as f:
        pickle.dump({LABEL: result}, f)
    print(f"Saved: {path}")


if __name__ == '__main__':
    main()
