# -*- coding: utf-8 -*-
# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.
"""Start weights of the analog tiles at whole steps of their devices."""

from torch import no_grad

from aihwkit.simulator.configs.devices import FloatingPointDevice, IdealDevice
from aihwkit.simulator.tiles.periphery import TileWithPeriphery


@no_grad()
def round_start_weights(model):
    """Round the pretrained weights stored in the analog tiles to the nearest multiples of dw_min.

    Covers the C tiles of LR-TT layers, the last device of Tiki-Taka compounds,
    tiles with a single device, and frozen analog tiles. The output scales, A and
    B, and digital layers remain unchanged, as do tiles with a floating-point or
    ideal device. A cell whose rounded weight would lie outside the weight bounds
    of its device stays at the bound.

    Returns:
        Number of tiles with rounded weights.
    """
    rounded = 0
    for name, tile in model.named_modules():
        if not isinstance(tile, TileWithPeriphery) or {"tile_a", "tile_b"} & set(name.split(".")):
            continue
        device = tile.rpu_config.device
        device = getattr(device, "unit_cell_devices", [device])[-1]  # compound: the core is last
        device = getattr(device, "device", device)  # mixed precision
        if isinstance(device, (FloatingPointDevice, IdealDevice)):
            continue
        weight = tile.get_weights(apply_weight_scaling=False)[0]
        tile.set_weights((weight / device.dw_min).round() * device.dw_min,
                         apply_weight_scaling=False)
        rounded += 1
    return rounded
