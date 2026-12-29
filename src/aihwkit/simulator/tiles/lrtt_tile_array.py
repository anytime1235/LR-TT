# -*- coding: utf-8 -*-

# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""LR-TT layers that are mapped onto several tiles.

``LRTTTileArray`` is the tile module of an LR-TT layer that exceeds the tile size
of its mapping (``mapping.max_input_size``, ``mapping.max_output_size``). The
matrices A ([d_size, rank]), B ([rank, x_size]), and C ([d_size, x_size]) of the
layer are each an ``LRTTTileGrid``, a grid of analog tiles that the LRTTController
reads and updates as a single matrix: A is divided along its rows, B along its
columns, and C along both. If the rank exceeds the tile size, A and B are also
divided along the rank.
"""

from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import torch
from torch import Tensor, cat, split
from torch.nn import Module

from aihwkit.optim.context import AnalogContext
from aihwkit.simulator.configs.configs import SingleRPUConfig
from aihwkit.simulator.parameters.mapping import MappingParameter
from aihwkit.simulator.tiles.array import TileModuleArray
from aihwkit.simulator.tiles.floating_point import FloatingPointTile
from aihwkit.simulator.tiles.lrtt_tile import LRTTSimulatorTile


def _no_update(x_input: Tensor, d_input: Tensor, *args: Any, **kwargs: Any) -> None:
    """``update`` of the tiles of a grid, which are only updated through the grid."""
    # pylint: disable=unused-argument


class _StoredWeights:
    """Weights stored in the tiles of a grid (without output scales) as one matrix."""

    def __init__(self, grid: "LRTTTileGrid") -> None:
        self._grid = grid

    def get_weights(self) -> Tensor:
        """Get the stored weights."""
        return cat([cat([tile.tile.get_weights() for tile in column], 0)
                    for column in self._grid.array], 1)

    def set_weights(self, weight: Tensor) -> None:
        """Set the stored weights."""
        for tile, rows, cols in self._grid.blocks():
            tile.tile.set_weights(weight[rows, cols].contiguous())

    def reset_columns(self, start_column_idx: int = 0, num_columns: int = 1,
                      reset_prob: float = 1.0) -> None:
        """Reset columns of the matrix."""
        self._grid.reset_columns(start_column_idx, num_columns, reset_prob)


class LRTTTileGrid(TileModuleArray):
    """One matrix (A, B or C) of an LR-TT layer on a grid of analog tiles.

    The tiles are created and read as in ``TileModuleArray``, each with its own I/O
    and output scales. The grid is updated like a single tile: its ``AnalogContext``
    receives the input and error of the entire matrix, and ``update()`` passes each
    tile its corresponding part.

    Args:
        out_size: number of rows of the matrix
        in_size: number of columns of the matrix
        rpu_config: configuration of the tiles, with the tile size limits in its mapping
        bias: whether to add a digital bias to the output
    """

    def __init__(self, out_size: int, in_size: int, rpu_config: SingleRPUConfig,
                 bias: bool = False) -> None:
        super().__init__(out_size, in_size, rpu_config, bias)

        self.in_trans = False
        self.out_trans = False

        # Whether update() multiplies the error with the learned output scales of the
        # tiles. The error stored for a single tile contains these scales already; that
        # of a grid is taken at its output and does not.
        self.learned_scales_in_update = False

        for tile in self.tiles():
            tile._orig_update = tile.update
            tile.update = _no_update
        self.analog_ctx = AnalogContext(self)

    def tiles(self) -> Iterator[Module]:
        """The tiles of the grid, column by column."""
        for column in self.array:
            yield from column

    def blocks(self) -> Iterator[Tuple[Module, slice, slice]]:
        """(tile, rows, columns) for all tiles, in the order of ``tiles()``."""
        col = 0
        for in_size, column in zip(self.in_sizes, self.array):
            row = 0
            for out_size, tile in zip(self.out_sizes, column):
                yield tile, slice(row, row + out_size), slice(col, col + in_size)
                row += out_size
            col += in_size

    @property
    def tile(self) -> _StoredWeights:
        """Access to the stored weights (as ``AnalogTile.tile``)."""
        return _StoredWeights(self)

    @property
    def rpu_config(self) -> SingleRPUConfig:
        """Configuration of the tiles."""
        return self.array[0][0].rpu_config

    @property
    def device(self) -> torch.device:
        """Device of the tiles."""
        return self.array[0][0].device

    @property
    def is_cuda(self) -> bool:
        """Whether the tiles are on CUDA."""
        return self.array[0][0].is_cuda

    def get_dtype(self) -> torch.dtype:
        """Get the data type of the tiles."""
        return self.array[0][0].get_dtype()

    def get_runtime(self) -> Any:
        """Get the runtime parameters of the tiles."""
        return self.array[0][0].get_runtime()

    def forward(self, x_input: Tensor, tensor_view: Optional[Tuple] = None) -> Tensor:
        """Forward pass; its backward pass stores the input and the error for the update."""
        output = super().forward(x_input, tensor_view)
        if torch.is_grad_enabled() and output.requires_grad:
            output.register_hook(self._store_records(x_input))
        return output

    def _store_records(self, x_input: Tensor) -> Callable[[Tensor], None]:
        """Hook of the output that stores the records of an update in the context of the
        grid, as ``AnalogFunction.backward()`` does for a single tile."""
        analog_ctx = self.analog_ctx
        runtime = self.get_runtime()
        x_input = x_input.detach()
        if runtime.offload_input:
            x_input = x_input.cpu()

        def hook(grad_output: Tensor) -> None:
            analog_ctx.analog_input.append(x_input)
            analog_ctx.analog_grad_output.append(
                grad_output.cpu() if runtime.offload_gradient else grad_output)

        return hook

    def backward(self, d_input: Tensor, ctx: Any = None) -> Tensor:
        """Read of the transposed matrix; the outputs of the tiles in a column are added.

        Used for the reads of the LRTTController. In the backward pass of ``forward()``
        every tile runs its own backward.
        """
        # pylint: disable=unused-argument
        d_pieces = split(d_input, self.out_sizes, dim=-1)
        outputs = []
        for column in self.array:
            output = None
            for d_piece, tile in zip(d_pieces, column):
                tile_output = tile.backward(d_piece)
                output = tile_output if output is None else output.add_(tile_output)
            outputs.append(output)
        return cat(outputs, -1)

    def update(self, x_input: Tensor, d_input: Tensor) -> None:
        """Update every tile with its part of the input and of the error."""
        for tile, rows, cols in self.blocks():
            d_piece = d_input[..., rows]
            if self.learned_scales_in_update:
                alpha = tile.get_learned_out_scales()
                if alpha is not None:
                    d_piece = d_piece * alpha.detach().view(-1).to(d_piece.device)
            tile._orig_update(x_input[..., cols], d_piece)

    def post_update_step(self) -> None:
        """No-op: the optimizer calls ``post_update_step()`` of every tile itself."""

    def get_learning_rate(self) -> float:
        """Get the learning rate of the tiles."""
        return self.array[0][0].get_learning_rate()

    def set_learning_rate(self, learning_rate: Optional[float]) -> None:
        """Set the learning rate of all tiles."""
        for tile in self.tiles():
            tile.set_learning_rate(learning_rate)

    def decay_weights(self, alpha: float = 1.0) -> None:
        """Apply the weight decay of the device to all tiles."""
        for tile in self.tiles():
            tile.decay_weights(alpha)

    def diffuse_weights(self) -> None:
        """Apply the weight diffusion of the device to all tiles."""
        for tile in self.tiles():
            tile.diffuse_weights()

    def reset_columns(self, start_column_idx: int = 0, num_columns: int = 1,
                      reset_prob: float = 1.0) -> None:
        """Reset columns of the matrix (up to the last one if num_columns is negative).

        Floating-point tiles have no device reset; their columns are set to zero.
        """
        stop_column_idx = self.in_size if num_columns < 0 else start_column_idx + num_columns
        for tile, _, cols in self.blocks():
            start = max(start_column_idx, cols.start) - cols.start
            stop = min(stop_column_idx, cols.stop) - cols.start
            if start >= stop:
                continue
            if isinstance(tile, FloatingPointTile):
                weight = tile.tile.get_weights()
                weight[:, start:stop] = 0.0
                tile.tile.set_weights(weight)
            else:
                all_columns = stop - start == cols.stop - cols.start
                tile.tile.reset_columns(start, -1 if all_columns else stop - start, reset_prob)

    def get_brief_info(self) -> str:
        """Get brief grid information."""
        return f"LRTTTileGrid({self.extra_repr()})"

    def extra_repr(self) -> str:
        """Extra representation for printing."""
        return (f"{self.out_size}, {self.in_size}, "
                f"out_sizes={self.out_sizes}, in_sizes={self.in_sizes}")

    def __setstate__(self, state: Dict) -> None:
        """Restore the ``AnalogContext``, which is copied as a plain parameter."""
        super().__setstate__(state)
        if not isinstance(self.analog_ctx, AnalogContext):
            AnalogContext(self, self.analog_ctx)


class LRTTTileArray(LRTTSimulatorTile):
    """LR-TT layer on several tiles: ``LRTTSimulatorTile`` with a tile grid for each of A, B
    and C.

    The sizes of the tiles follow from ``rpu_config.mapping`` as in ``TileModuleArray``.
    The bias is digital and is added to the output of C.

    With learned output scales of C and without forward injection, these scales enter
    with the transfer, whereas in an ``LRTTSimulatorTile`` they enter with the updates
    of A and B.

    Args:
        d_size: Output size (out_features from AnalogLinear)
        x_size: Input size (in_features from AnalogLinear)
        rpu_config: Must contain a PythonLRTTDevice
        bias: Whether the layer has a bias
    """

    def __init__(self, d_size: int, x_size: int, rpu_config: Any, bias: bool = False,
                 **kwargs: Any) -> None:
        super().__init__(d_size, x_size, rpu_config, bias, **kwargs)

        # Learned output scales: with forward injection, A and B are updated with the
        # errors of their grids. Otherwise A receives the errors of C, and the scales
        # of the tiles of C enter with the transfer.
        forward_inject = self.controller.forward_inject_enabled
        self.tile_a.learned_scales_in_update = forward_inject
        self.tile_b.learned_scales_in_update = forward_inject
        self.tile_c.learned_scales_in_update = not forward_inject

    def _create_tile(self, out_size: int, in_size: int, tile_config: SingleRPUConfig,
                     mapping: MappingParameter, bias: bool = False) -> LRTTTileGrid:
        """Create the tile grid of A, B or C with the tile size limits of the layer."""
        tile_config.mapping = replace(tile_config.mapping,
                                      max_input_size=mapping.max_input_size,
                                      max_output_size=mapping.max_output_size)
        return LRTTTileGrid(out_size, in_size, tile_config, bias)

    def _hook_tile_updates(self) -> None:
        """Hook the updates of the three grids as those of single tiles.

        The backward pass also stores records for the tiles of a grid, which are not
        used; they are dropped after the update of the grid.
        """
        super()._hook_tile_updates()

        def drop_tile_records(grid, update):
            def update_wrapper(x_input, d_input, *args, **kwargs):
                update(x_input, d_input, *args, **kwargs)
                for tile in grid.tiles():
                    tile.analog_ctx.reset()
            return update_wrapper

        for grid in (self.tile_a, self.tile_b, self.tile_c):
            grid.update = drop_tile_records(grid, grid.update)

    def get_brief_info(self) -> str:
        """Get brief tile information."""
        return (f"LRTTTileArray({self.d_size}, {self.x_size}, rank={self.rank}, "
                f"out_sizes={self.tile_c.out_sizes}, in_sizes={self.tile_c.in_sizes})")
