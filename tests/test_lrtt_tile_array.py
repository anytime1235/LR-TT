# -*- coding: utf-8 -*-

# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for LR-TT layers on several tiles (LRTTTileArray).

The layer has IN_SIZE inputs and OUT_SIZE outputs, and its tiles have at most TILE_SIZE rows
and columns. With perfect I/O, floating-point updates, devices without variations and no learned
output scales it has to train as the same layer on a single tile.
"""

# pylint: disable=protected-access

from copy import deepcopy

from pytest import approx, mark, raises, skip
from torch import Generator, isfinite, manual_seed, rand, randn, zeros_like
from torch.cuda import is_available as cuda_is_available

from aihwkit.nn import AnalogLinear, AnalogLinearMapped
from aihwkit.optim import AnalogSGD
from aihwkit.exceptions import TileModuleError
from aihwkit.optim.context import AnalogContext
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.configs.lrtt_config import PythonLRTTRPUConfig as IOManagedLRTTRPUConfig
from aihwkit.simulator.configs.lrtt_python import PythonLRTTDevice
from aihwkit.simulator.configs.lrtt_rpu_config import PythonLRTTRPUConfig
from aihwkit.simulator.parameters.enums import PulseType
from aihwkit.simulator.parameters.mapping import MappingParameter
from aihwkit.simulator.tiles.array import TileModuleArray
from aihwkit.simulator.tiles.lrtt_tile import LRTTSimulatorTile
from aihwkit.simulator.tiles.lrtt_tile_array import LRTTTileArray

from .helpers.testcases import SKIP_CUDA_TESTS

IN_SIZE, OUT_SIZE, TILE_SIZE, RANK = 20, 12, 8, 3
IN_SIZES, OUT_SIZES = [7, 7, 6], [6, 6]  # sizes of the tiles of C
BATCH_SIZE, STEPS, TRANSFER_EVERY = 4, 6, 2


def get_config(tile_size=TILE_SIZE, ideal=True, rank=RANK, learn_out_scaling=False, **device_args):
    """LR-TT configuration; ideal: perfect I/O, floating-point updates and no variations."""
    variations = {}
    if ideal:
        variations = {"dw_min_dtod": 0.0, "dw_min_std": 0.0, "up_down_dtod": 0.0,
                      "w_max_dtod": 0.0, "w_min_dtod": 0.0, "reset_std": 0.0}
    settings = {"reinit_mode": "decay", "fast_lr": 0.02, "ab_io_perfect": ideal, **device_args}
    device = PythonLRTTDevice(
        rank=rank,
        transfer_every=TRANSFER_EVERY,
        units_in_mbatch=True,
        scale_transfer_lr=False,
        unit_cell_devices=[ConstantStepDevice(w_max=1.0, w_min=-1.0, **variations)
                           for _ in range(3)],
        mapping_c=MappingParameter(weight_scaling_omega=0.5, weight_scaling_columnwise=True,
                                   learn_out_scaling=learn_out_scaling,
                                   out_scaling_columnwise=True),
        **settings,
    )
    device.transfer_lr = 0.5
    rpu_config = PythonLRTTRPUConfig(device=device)
    rpu_config.forward.is_perfect = rpu_config.backward.is_perfect = ideal
    if ideal:
        rpu_config.update.pulse_type = PulseType.NONE
    rpu_config.mapping.max_input_size = rpu_config.mapping.max_output_size = tile_size
    return rpu_config


def get_layer(rpu_config):
    """Layer with fixed start weights."""
    manual_seed(1)
    layer = AnalogLinear(IN_SIZE, OUT_SIZE, bias=True, rpu_config=rpu_config)
    generator = Generator().manual_seed(2)
    layer.set_weights(0.3 * randn(OUT_SIZE, IN_SIZE, generator=generator),
                      0.1 * randn(OUT_SIZE, generator=generator))
    return layer


def train(layer, steps=STEPS, use_cuda=False):
    """Train a layer; returns the outputs and input gradients of all steps and A, B and C
    after every step."""
    optimizer = AnalogSGD(layer.parameters(), lr=0.1)
    optimizer.regroup_param_groups(layer)
    generator = Generator().manual_seed(3)
    manual_seed(4)
    results = []
    for _ in range(steps):
        x_input = randn(BATCH_SIZE, IN_SIZE, generator=generator)
        weight = randn(BATCH_SIZE, OUT_SIZE, generator=generator)
        if use_cuda:
            x_input, weight = x_input.cuda(), weight.cuda()
        x_input.requires_grad_(True)
        optimizer.zero_grad()
        output = layer(x_input)
        (output * weight).sum().backward()
        optimizer.step()
        results.append([output.detach(), x_input.grad] + get_abc(layer))
    return results


def get_abc(layer):
    """A, B and C of a layer."""
    tile = layer.analog_module
    return [t.get_weights()[0].clone() for t in (tile.tile_a, tile.tile_b, tile.tile_c)]


def assert_same(results, reference, tolerance=1e-5):
    """Compare two results of train()."""
    for step, (values, expected) in enumerate(zip(results, reference)):
        for name, value, other in zip(("output", "gradient", "A", "B", "C"), values, expected):
            largest = (value.cpu() - other.cpu()).abs().max().item()
            assert largest == approx(0.0, abs=tolerance * other.abs().max().item()), (step, name)


def test_structure():
    """One controller and one A and B per layer, on tiles within the size limit."""
    layer = get_layer(get_config())
    tile = layer.analog_module
    assert isinstance(tile, LRTTTileArray)
    assert sum(hasattr(module, "controller") for module in layer.modules()) == 1
    assert (tile.tile_a.out_sizes, tile.tile_a.in_sizes) == (OUT_SIZES, [RANK])
    assert (tile.tile_b.out_sizes, tile.tile_b.in_sizes) == ([RANK], IN_SIZES)
    assert (tile.tile_c.out_sizes, tile.tile_c.in_sizes) == (OUT_SIZES, IN_SIZES)
    assert [tuple(w.shape) for w in get_abc(layer)] == [
        (OUT_SIZE, RANK), (RANK, IN_SIZE), (OUT_SIZE, IN_SIZE)]


@mark.parametrize("config_class", [PythonLRTTRPUConfig, IOManagedLRTTRPUConfig])
def test_mapped_layer(config_class):
    """AnalogLinearMapped also has one A and one B."""
    rpu_config = config_class(device=get_config().device)
    rpu_config.mapping.max_input_size = rpu_config.mapping.max_output_size = TILE_SIZE
    layer = AnalogLinearMapped(IN_SIZE, OUT_SIZE, rpu_config=rpu_config)
    assert isinstance(layer.analog_module, LRTTTileArray)
    assert layer(randn(2, IN_SIZE)).shape == (2, OUT_SIZE)


@mark.parametrize("config_class", [PythonLRTTRPUConfig, IOManagedLRTTRPUConfig])
@mark.parametrize("array_class", [LRTTTileArray, TileModuleArray, None])
def test_no_tile_module_array(array_class, config_class):
    """TileModuleArray does not take an LR-TT layer, whatever the configuration names."""
    rpu_config = config_class(device=get_config().device, tile_array_class=array_class)
    rpu_config.mapping.max_input_size = rpu_config.mapping.max_output_size = TILE_SIZE
    with raises(TileModuleError):
        AnalogLinear(IN_SIZE, OUT_SIZE, rpu_config=rpu_config, tile_module_class=TileModuleArray)
    if array_class is not LRTTTileArray:
        with raises(TileModuleError):
            AnalogLinearMapped(IN_SIZE, OUT_SIZE, rpu_config=rpu_config)


def test_layer_on_one_tile():
    """Layers within the tile size limit, or without a limit, stay on an LRTTSimulatorTile."""
    assert type(get_layer(get_config(tile_size=0)).analog_module) is LRTTSimulatorTile
    small = AnalogLinear(TILE_SIZE, TILE_SIZE, rpu_config=get_config())
    assert type(small.analog_module) is LRTTSimulatorTile


@mark.parametrize("forward_inject", [False, True])
@mark.parametrize("settings", [
    {"transfer_method": "onehot"},
    {"transfer_method": "direct"},
    {"transfer_method": "set"},
    {"transfer_rank_schedule": "round_robin", "transfer_ranks_per_step": 2},
    {"reinit_mode": "standard"},
    {"reinit_mode": "hybrid"},
    {"auto_scale_mode": "separate"},
    {"rank": TILE_SIZE + 2},
], ids=lambda settings: "-".join(str(value) for value in settings.values()))
def test_trains_as_one_tile(settings, forward_inject):
    """The layer trains as on a single tile."""
    settings = {**settings, "forward_inject": forward_inject}
    results = train(get_layer(get_config(**settings)))
    reference = train(get_layer(get_config(tile_size=0, **settings)))
    assert (reference[0][-1] - reference[-1][-1]).abs().max().item() > 1e-3
    assert_same(results, reference)


def test_learned_scales_enter_the_transfer():
    """Without forward injection, the update of C contains the learned output scales."""
    layer = get_layer(get_config(learn_out_scaling=True))
    grid = layer.analog_module.tile_c
    for tile in grid.tiles():
        tile.out_scaling_alpha.data = 0.5 + rand(tile.out_size)
    before = grid.tile.get_weights()
    x_input, d_input = 0.1 * randn(1, IN_SIZE), 0.1 * randn(1, OUT_SIZE)
    grid.set_learning_rate(0.1)
    grid._orig_update(x_input, d_input)
    change = grid.tile.get_weights() - before
    expected = zeros_like(change)
    for tile, rows, cols in grid.blocks():
        scale = tile.out_scaling_alpha.detach() / tile.get_mapping_scales()
        expected[rows, cols] = -0.1 * (d_input[0, rows] * scale).outer(x_input[0, cols])
    assert (change - expected).abs().max().item() < 1e-6


@mark.parametrize("use_cuda", [False, True])
@mark.parametrize("forward_inject", [False, True])
def test_pulsed_training(forward_inject, use_cuda):
    """Pulsed updates and noisy I/O with learned output scales; no records are left behind."""
    if use_cuda and (SKIP_CUDA_TESTS or not cuda_is_available()):
        skip("not compiled with CUDA support")
    layer = get_layer(get_config(ideal=False, learn_out_scaling=True,
                                 forward_inject=forward_inject))
    if use_cuda:
        layer = layer.cuda()
    start = get_abc(layer)[-1]
    results = train(layer, use_cuda=use_cuda)
    assert all(isfinite(value).all() for values in results for value in values)
    assert layer.analog_module.controller.num_transfers == STEPS // TRANSFER_EVERY
    assert (results[-1][-1] - start).abs().max().item() > 0.0
    contexts = [param for param in layer.parameters() if isinstance(param, AnalogContext)]
    assert not any(context.has_gradient() for context in contexts)


def test_copy_and_state_dict():
    """A copy and a layer with the loaded state give the outputs of the original, and the
    layer with the loaded state trains as the original."""
    layer = get_layer(get_config())
    train(layer, steps=TRANSFER_EVERY)
    copied = deepcopy(layer)
    loaded = AnalogLinear(IN_SIZE, OUT_SIZE, bias=True, rpu_config=get_config())
    loaded.load_state_dict(layer.state_dict())
    x_input = randn(BATCH_SIZE, IN_SIZE)
    for other in (copied, loaded):
        assert (other(x_input) - layer(x_input)).abs().max().item() == 0.0
        assert isinstance(other.analog_module.tile_c.analog_ctx, AnalogContext)
    assert_same(train(loaded), train(layer), tolerance=0.0)

