#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""3D core-state trajectories of the regression runs (Fig. 4d,e, Supplementary Fig. 5).

Reads raw_data pickles of run_multi_param_experiments() (LR-TT runs) and, optionally, the
pickle of sgd_baseline.py. One PCA basis is fitted on all step-wise C matrices of the LR-TT
runs shown in the figure together with the target C*; the SGD trajectory is only projected
onto it. Each panel shows the trajectories in (PC1, PC2, ||C(t) - C*||_F), with markers every
given number of steps, the start C0 = 0 and the target C*.

Usage:
    python plot_trajectories.py --paper fig4 --data RUNS.pkl --sgd SGD.pkl --out fig4de.png
    python plot_trajectories.py --paper supp5 --data RUNS.pkl --sgd SGD.pkl --out supp5.png

--paper selects the panel layout of a paper figure for the run labels of
regression_lrtt_scratch.paper_param_configs(). Custom layouts use instead
--panel NAME LABELS EVERY [CMAP] (repeatable): the panel letter, the run labels separated
by ';', the marker interval in steps and optionally a matplotlib colormap; and
--name [PANEL:]LABEL TEXT for the legend text of a run label (default: the label itself).
"""

import argparse
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

from regression_lrtt_scratch import ScratchExperimentConfig, generate_target_matrix

SGD_LABEL = 'SGD (direct C)'
DEFAULT_CMAPS = ['GnBu', 'RdPu', 'cividis', 'viridis']
MAX_LINE_POINTS = 4000  # points per drawn line (markers use the full trajectory)

# Panel layouts of the paper figures (labels of paper_param_configs())
PAPER_PANELS = {
    'fig4': [
        {'name': 'd', 'every': 1000, 'cmap': 'GnBu',
         'labels': ['r=1, tau=1', 'r=2, tau=1', 'r=4, tau=1'],
         'names': {'r=1, tau=1': 'Rank = 1', 'r=2, tau=1': 'Rank = 2',
                   'r=4, tau=1': 'Rank = 4'}},
        {'name': 'e', 'every': 5000, 'cmap': 'RdPu',
         'labels': ['r=1, tau=1', 'r=1, tau=10', 'r=1, tau=100'],
         'names': {'r=1, tau=1': r'$\tau$ = 1', 'r=1, tau=10': r'$\tau$ = 10',
                   'r=1, tau=100': r'$\tau$ = 100'}},
    ],
    'supp5': [
        {'name': 'a', 'every': 5000, 'cmap': 'cividis',
         'labels': [f'C gamma={g}' for g in (0, 1, 2, 5)],
         'names': {f'C gamma={g}': f'$AF^{{C}}$ = {g}' for g in (0, 1, 2, 5)}},
        {'name': 'b', 'every': 5000, 'cmap': 'viridis',
         'labels': [f'AB gamma={g}' for g in (0, 1, 2, 5)],
         'names': {f'AB gamma={g}': f'$AF^{{A,B}}$ = {g}' for g in (0, 1, 2, 5)}},
    ],
}


def load_trajectories(paths, labels=None):
    """{label: (steps, C_flat)} for the requested labels of the given raw_data pickles."""
    out = {}
    for path in paths:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        for label, run in data.items():
            if labels is not None and label not in labels:
                continue
            if label in out:
                raise ValueError(f"Run label '{label}' appears in more than one pickle")
            hist = run['training_history']
            steps = np.array([h['step'] for h in hist])
            C = np.stack([np.asarray(h['C_matrix'], dtype=np.float64).ravel() for h in hist])
            out[label] = (steps, C)
        del data
    if labels is not None:
        missing = [l for l in labels if l not in out]
        if missing:
            raise KeyError(f"Run labels not found: {missing}")
    return out


def subsample(n, max_points):
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).astype(int))


def draw_trajectory(ax, steps, xyz, color, every, lw):
    idx = subsample(len(steps), MAX_LINE_POINTS)
    ax.plot(xyz[idx, 0], xyz[idx, 1], xyz[idx, 2], '-', color=color, lw=lw, alpha=0.95)
    if every:
        mk = np.where((steps > 0) & (steps % every == 0))[0]
        ax.scatter(xyz[mk, 0], xyz[mk, 1], xyz[mk, 2], color=color, s=22,
                   depthshade=False, zorder=5)


def fmt_steps(n):
    return f'{n // 1000}k' if n >= 1000 and n % 1000 == 0 else str(n)


def main():
    parser = argparse.ArgumentParser(description='3D PCA trajectories of the core state C')
    parser.add_argument('--data', nargs='+', required=True, help='raw_data pickles (LR-TT runs)')
    parser.add_argument('--sgd', type=str, default=None, help='pickle of sgd_baseline.py')
    parser.add_argument('--paper', type=str, default=None, choices=sorted(PAPER_PANELS),
                        help='panel layout of a paper figure')
    parser.add_argument('--panel', nargs='+', action='append', default=[],
                        metavar='NAME LABELS EVERY [CMAP]',
                        help="panel letter, run labels separated by ';', marker interval in "
                             'steps, optional colormap (repeat for several panels)')
    parser.add_argument('--name', nargs=2, action='append', default=[],
                        metavar=('[PANEL:]LABEL', 'TEXT'),
                        help='legend text of a run label (in all panels, or in one panel)')
    parser.add_argument('--complexity', type=str, default='medium', help='target complexity level')
    parser.add_argument('--seed', type=int, default=42, help='seed of the target matrix')
    parser.add_argument('--elev', type=float, default=40.0, help='view elevation (deg)')
    parser.add_argument('--azim', type=float, default=45.0, help='view azimuth (deg)')
    parser.add_argument('--out', nargs='+', required=True, help='output file(s): .png, .pdf, .svg')
    args = parser.parse_args()

    if (args.paper is None) == (not args.panel):
        parser.error('give either --paper or --panel')
    panels = [dict(p) for p in PAPER_PANELS[args.paper]] if args.paper else []
    for i, spec in enumerate(args.panel):
        if len(spec) not in (3, 4):
            parser.error('--panel takes NAME LABELS EVERY [CMAP]')
        cmap = spec[3] if len(spec) == 4 else DEFAULT_CMAPS[i % len(DEFAULT_CMAPS)]
        panels.append({'name': spec[0], 'labels': [l for l in spec[1].split(';') if l],
                       'every': int(spec[2]), 'cmap': cmap, 'names': {}})
    names = dict(args.name)

    def legend_text(panel, label):
        for key in (f"{panel['name']}:{label}", label):
            if key in names:
                return names[key]
        return panel['names'].get(label, label)

    all_labels = list(dict.fromkeys(l for p in panels for l in p['labels']))

    runs = load_trajectories(args.data, set(all_labels))
    sgd = load_trajectories([args.sgd], {SGD_LABEL})[SGD_LABEL] if args.sgd else None

    config = ScratchExperimentConfig()
    target = generate_target_matrix(args.complexity, config, args.seed).numpy().astype(np.float64).ravel()

    # One PCA basis: all LR-TT trajectories of the figure plus the target
    pca = PCA(n_components=2)
    pca.fit(np.vstack([runs[l][1] for l in all_labels] + [target[None, :]]))
    ev = pca.explained_variance_ratio_ * 100
    print(f'PC1 {ev[0]:.1f}% ({ev[0]:.4f}), PC2 {ev[1]:.1f}% ({ev[1]:.4f})')

    def to_xyz(C):
        xy = pca.transform(C)
        z = np.linalg.norm(C - target, axis=1)
        return np.column_stack([xy, z])

    t_xy = pca.transform(target[None, :])[0]
    s_xy = pca.transform(np.zeros((1, target.size)))[0]
    s_z = np.linalg.norm(target)

    fig = plt.figure(figsize=(7.0 * len(panels), 8.0))
    for k, p in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1, projection='3d')
        cmap = plt.get_cmap(p['cmap'])
        n = len(p['labels'])
        handles = []
        for j, label in enumerate(p['labels']):
            color = cmap(0.3 + 0.65 * j / max(n - 1, 1))
            steps, C = runs[label]
            draw_trajectory(ax, steps, to_xyz(C), color, p['every'], lw=1.8)
            handles.append(Line2D([], [], color=color, lw=2.5, label=legend_text(p, label)))
        if sgd is not None:
            steps, C = sgd
            draw_trajectory(ax, steps, to_xyz(C), 'black', p['every'], lw=1.4)
            handles.append(Line2D([], [], color='black', lw=2.5, label='Direct-C SGD (FP32)'))
        ax.scatter(*t_xy, 0.0, marker='*', s=220, color='#e66101', edgecolors='#5a2500',
                   depthshade=False, zorder=10)
        ax.scatter(*s_xy, s_z, marker='o', s=90, facecolors='none', edgecolors='#555555',
                   linewidths=1.5, depthshade=False, zorder=10)
        handles += [
            Line2D([], [], ls='', marker='*', ms=12, color='#e66101', mec='#5a2500',
                   label='Target $C^*$'),
            Line2D([], [], ls='', marker='o', ms=8, mfc='none', mec='#555555',
                   label='Start ($C_0 = 0$)'),
            Line2D([], [], ls='', marker='o', ms=5, color='gray',
                   label=f"At step: every {fmt_steps(p['every'])}"),
        ]
        ax.set_xlabel(f'PC 1 ({ev[0]:.1f}%)')
        ax.set_ylabel(f'PC 2 ({ev[1]:.1f}%)')
        ax.set_zlabel(r'$\|C(t) - C^*\|_F$', labelpad=8)
        ax.set_zlim(bottom=0.0)
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.set_title(f"({p['name']})", loc='left', fontsize=16)
        ax.set_box_aspect(None, zoom=0.88)
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2,
                  fontsize=10, frameon=True)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.2, wspace=0.08)
    for path in args.out:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches='tight')
        print(f'Saved: {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
