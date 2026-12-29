# -*- coding: utf-8 -*-

# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for the grouping of the stored entries of an LR-TT layer into forward passes.

``aihwkit.optim.lrtt_grad_accum_patch`` replaces ``AnalogOptimizerMixin.step``. When the analog
context of an LR-TT layer holds more than one stored entry (the inputs and errors that backward
stores for the next update), the step splits the entries into forward passes with
``_accumulation_groups``: ``optimizer._uses_per_forward`` entries per pass if that attribute is
set, ``n_micro // optimizer._grad_accum_steps`` if the number of entries ``n_micro`` is a
multiple of ``_grad_accum_steps``, and one entry per pass otherwise. A step can see fewer passes
than ``_grad_accum_steps`` (a ``zero_grad`` inside an accumulation window clears the entries
stored before it) or more.

The tests train an ``AnalogLinear`` layer with an LR-TT device of rank R (ConstantStep A and B
with floating-point updates, an ideal C, perfect I/O and fixed initial weights, so that every
run is deterministic) for STEPS steps. In each step, Q micro-batches of ROWS rows are
back-propagated, ``zero_grad`` is called (if Q > 0), P micro-batches are back-propagated and
``step`` is called; the P micro-batches of a step are the same in every arm. The layer is
called once or twice per forward pass (twice: weight sharing). The transfer fires at step
TRANSFER_STEP.

    arm                    calls  Q  P      _grad_accum_steps  _uses_per_forward
    regular.pN             1      0  N      N                  -
    window.gaG.mM          1      M  G - M  G                  -
    extra.gaG              1      0  G + 1  G                  -
    extra.ga2.p5           1      0  5      2                  -
    shared.pN              2      0  N      N                  -
    shared_uses.pN         2      0  N      N                  2
    shared_window.gaG.mM   2      M  G - M  G                  2

After every step, the weights of A, B and C and every scalar and tensor attribute of the
controller (counters, transfer state, auto-scale EMA, learning rates) are compared bit for bit
with those of the reference arm. The arms run for every combination of ``forward_inject`` (off,
on), ``auto_scale_mode`` (none, shared, separate) and ``transfer_method`` (onehot, set), and
without auto-scaling also for a layer on several tiles (``LRTTTileArray``, tiles of at most
TILE_SIZE rows and columns). Each configuration runs in a subprocess without GPU and with one
OpenMP thread, which imports the patch before it creates an optimizer.
"""

# pylint: disable=protected-access, redefined-outer-name

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import traceback

import torch
from pytest import fixture, main, mark

import aihwkit
from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs.devices import ConstantStepDevice, IdealDevice
from aihwkit.simulator.configs.lrtt_python import PythonLRTTDevice
from aihwkit.simulator.configs.lrtt_rpu_config import PythonLRTTRPUConfig
from aihwkit.simulator.parameters.enums import PulseType
from aihwkit.simulator.parameters.mapping import MappingParameter
from aihwkit.simulator.tiles.lrtt_tile_array import LRTTTileArray

X, D, R, TILE_SIZE = 5, 6, 2, 3
STEPS, ROWS, TRANSFER_STEP = 3, 4, 2
GRAD_ACCUM = (2, 3, 4)
AUTO_SCALE = ("none", "shared", "separate")
TRANSFER = ("onehot", "set")
TAG = "GA_WINDOW "
PACKAGE = os.path.realpath(os.path.dirname(aihwkit.__file__))
STEP_FUNCTION = "aihwkit.optim.lrtt_grad_accum_patch._step_grad_accum"
# name: (forward_inject, auto_scale_mode, transfer_method, several tiles)
CONFIGS = {
    f"{'fi' if fi else 'nfi'}-{auto}-{transfer}{'-tiles' if tiles else ''}": (
        fi, auto, transfer, tiles)
    for tiles in (False, True)
    for fi in (False, True)
    for auto in (("none",) if tiles else AUTO_SCALE)
    for transfer in TRANSFER
}
WINDOWS = [(ga, m) for ga in GRAD_ACCUM for m in range(1, ga)]


def _arm_table():
    """Return the arms (module docstring) as name: (layer calls per forward pass,
    _grad_accum_steps, micro-batches before the zero_grad of a step, micro-batches after it,
    _uses_per_forward or None)."""
    arms = {}
    for passes in range(1, max(GRAD_ACCUM) + 2):
        arms[f"regular.p{passes}"] = (1, passes, 0, passes, None)
    for passes in range(1, max(GRAD_ACCUM) + 1):
        arms[f"shared.p{passes}"] = (2, passes, 0, passes, None)
    for ga in GRAD_ACCUM:
        arms[f"extra.ga{ga}"] = (1, ga, 0, ga + 1, None)
        arms[f"shared_uses.p{ga}"] = (2, ga, 0, ga, 2)
    # 2 * GA + 1 passes: n_micro // GA > 1 and not a multiple of GA
    arms["extra.ga2.p5"] = (1, 2, 0, 5, None)
    for ga, m in WINDOWS:
        arms[f"window.ga{ga}.m{m}"] = (1, ga, m, ga - m, None)
        arms[f"shared_window.ga{ga}.m{m}"] = (2, ga, m, ga - m, 2)
    return arms


ARMS = _arm_table()
REFERENCE_ARMS = [arm for arm in ARMS if arm.startswith(("regular.", "shared."))]
INVALID_USES = (0, -1, True, 2.0, "2")


# Layers, data and arms (run in the subprocesses)
def _digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _constant_step(dw_min):
    return ConstantStepDevice(
        dw_min=dw_min,
        w_max=1.0,
        w_min=-1.0,
        dw_min_dtod=0.0,
        dw_min_std=0.0,
        up_down_dtod=0.0,
        w_max_dtod=0.0,
        w_min_dtod=0.0,
        reset_std=0.0,
    )


def _no_mapping():
    return MappingParameter(
        weight_scaling_omega=0.0,
        weight_scaling_columnwise=False,
        learn_out_scaling=False,
        out_scaling_columnwise=False,
        max_input_size=0,
        max_output_size=0,
    )


def build(config, passes):
    """Return the LR-TT layer of a configuration, whose transfer fires after TRANSFER_STEP steps
    of `passes` micro-batches, and its controller."""
    forward_inject, auto_scale, transfer, tiles = CONFIGS[config]
    torch.manual_seed(0)
    device = PythonLRTTDevice(
        rank=R,
        transfer_every=TRANSFER_STEP * ROWS * passes,
        transfer_lr=0.5,
        scale_transfer_lr=False,
        transfer_method=transfer,
        fast_lr=0.05,
        auto_scale_mode=auto_scale,
        reinit_mode="decay",
        forward_inject=forward_inject,
        ab_io_perfect=True,
        ab_pulse_type="none",
        unit_cell_devices=[
            _constant_step(2.0**-10),
            _constant_step(2.0**-9),
            IdealDevice(reset_std=0.0),
        ],
        mapping_ab=_no_mapping(),
        mapping_c=_no_mapping(),
    )
    rpu_config = PythonLRTTRPUConfig(device=device)
    rpu_config.forward.is_perfect = True
    rpu_config.backward.is_perfect = True
    # Floating-point writes of C in the one-hot transfer ('set' uses NONE_WITH_DEVICE).
    rpu_config.update.pulse_type = PulseType.NONE
    if tiles:
        rpu_config.mapping.max_input_size = rpu_config.mapping.max_output_size = TILE_SIZE
    model = AnalogLinear(X, D, bias=False, rpu_config=rpu_config)
    assert isinstance(model.analog_module, LRTTTileArray) == tiles
    controller = model.analog_module.controller
    generator = torch.Generator().manual_seed(1)
    # tile_a holds A [D, R], tile_b holds B [R, X] and tile_c the visible weight C [D, X].
    for name, shape in (("tile_a", (D, R)), ("tile_b", (R, X)), ("tile_c", (D, X))):
        getattr(controller, name).tile.set_weights(0.3 * torch.randn(*shape, generator=generator))
    return model, controller


_SKIP = object()


def _value(value):
    """Return a JSON value of a controller attribute that compares bit for bit (_SKIP if the
    attribute is not part of the state)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return f"float {value.hex()}"
    if isinstance(value, torch.Tensor):
        return f"tensor {list(value.shape)} {_digest(value)}"
    return _SKIP


def state(controller):
    """Return the weights of A, B and C and every scalar and tensor attribute of the
    controller."""
    out = {
        name: _digest(getattr(controller, name).tile.get_weights())
        for name in ("tile_a", "tile_b", "tile_c")
    }
    for key, value in sorted(vars(controller).items()):
        if key not in out and _value(value) is not _SKIP:
            out[key] = _value(value)
    return out


def micro_batches(step, count, stream):
    """Return `count` micro-batches (x, w, x2, w2) of ROWS rows of a step: stream 0 is
    back-propagated before the step, stream 1 before the zero_grad. The first k micro-batches
    are the same for every count."""
    generator = torch.Generator().manual_seed(100 * stream + step)
    return [
        tuple(torch.randn(ROWS, size, generator=generator) for size in (X, D, X, D))
        for _ in range(count)
    ]


def backward(model, batch, calls):
    """Run the forward and backward pass of one micro-batch with `calls` calls of the layer."""
    x, w, x2, w2 = batch
    loss = (model(x) * w).sum()
    if calls == 2:
        loss = loss + (model(x2) * w2).sum()
    loss.backward()


def optimizer(model, grad_accum, uses):
    """Return an analog optimizer set up as in the training scripts."""
    opt = AnalogSGD(model.parameters(), lr=0.1)
    opt.regroup_param_groups()
    opt._grad_accum_steps = grad_accum
    if uses is not None:
        opt._uses_per_forward = uses
    return opt


def run_arm(config, arm):
    """Return the states of one arm (module docstring): before training and after every
    step."""
    calls, grad_accum, dropped, passes, uses = ARMS[arm]
    model, controller = build(config, passes)
    opt = optimizer(model, grad_accum, uses)
    states = [state(controller)]
    for step in range(STEPS):
        for batch in micro_batches(step, dropped, 1):
            backward(model, batch, calls)
        if dropped:
            opt.zero_grad()
        for batch in micro_batches(step, passes, 0):
            backward(model, batch, calls)
        opt.step()
        opt.zero_grad()
        states.append(state(controller))
    return states


def invalid_uses(config):
    """Return the ValueError of a step of the shared layer (two passes, four entries in each
    context) for every invalid _uses_per_forward, and for 3 (not a divisor of four)."""
    out = {}
    for uses in INVALID_USES + (3,):
        model = build(config, 2)[0]
        opt = optimizer(model, 2, uses)
        for batch in micro_batches(0, 2, 0):
            backward(model, batch, 2)
        try:
            opt.step()
            out[repr(uses)] = "no error"
        except ValueError as error:
            out[repr(uses)] = str(error)
    return out


def _name(function):
    while hasattr(function, "__wrapped__"):
        function = function.__wrapped__
    return f"{getattr(function, '__module__', '?')}.{getattr(function, '__qualname__', '?')}"


def _call(function, *args):
    """Return the result of a part of the worker, or its traceback if it raises."""
    try:
        return function(*args)
    except Exception:  # pylint: disable=broad-except
        return traceback.format_exc()[-3000:]


def run(config):
    """Return everything the tests compare for one configuration (worker)."""
    out = {"package": PACKAGE}
    out["arms"] = {arm: _call(run_arm, config, arm) for arm in ARMS}
    out["invalid_uses"] = _call(invalid_uses, config)
    out["step"] = _name(AnalogSGD.step)
    return out


def worker(config):
    """Print the results of one configuration (entry point of the subprocesses).

    The patch is imported before the first optimizer is created: torch wraps the step method of
    an optimizer class when the first instance of the class is created.
    """
    # pylint: disable=import-outside-toplevel, unused-import
    import aihwkit.optim.lrtt_grad_accum_patch  # noqa: F401

    print(TAG + json.dumps(run(config)))


def _run_config(config):
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
    )
    res = subprocess.run(
        [sys.executable, "-B", os.path.abspath(__file__), "--worker", config],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    lines = [line for line in res.stdout.splitlines() if line.startswith(TAG)]
    assert res.returncode == 0 and lines, (
        config,
        res.returncode,
        res.stdout[-3000:],
        res.stderr[-3000:],
    )
    out = json.loads(lines[-1][len(TAG) :])
    assert out["package"] == PACKAGE, (out["package"], PACKAGE)
    return out


@fixture(scope="module")
def runs():
    """Return the results of every configuration, each from its own subprocess (four at a
    time), which imports the aihwkit package of this process."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(CONFIGS, pool.map(_run_config, CONFIGS)))


def _states(runs, config, arm):
    """Return the states of an arm; an arm that raised fails the test with its traceback."""
    states = runs[config]["arms"][arm]
    assert isinstance(states, list), (config, arm, states)
    return states


@mark.parametrize("config", CONFIGS)
def test_step_function(runs, config):
    """Each subprocess updates through the step of the patch."""
    assert runs[config]["step"] == STEP_FUNCTION


@mark.parametrize("config", CONFIGS)
@mark.parametrize("ga,m", WINDOWS)
def test_window_with_fewer_passes(runs, config, ga, m):
    """m micro-batches, zero_grad, ga - m micro-batches, step: no error, and every state is that
    of the ga - m micro-batches with _grad_accum_steps = ga - m."""
    window = _states(runs, config, f"window.ga{ga}.m{m}")
    assert window == _states(runs, config, f"regular.p{ga - m}")


@mark.parametrize("config", CONFIGS)
@mark.parametrize("ga", GRAD_ACCUM)
def test_more_passes_than_grad_accum(runs, config, ga):
    """ga + 1 micro-batches, step: every entry is used, as with _grad_accum_steps = ga + 1."""
    assert _states(runs, config, f"extra.ga{ga}") == _states(runs, config, f"regular.p{ga + 1}")


@mark.parametrize("config", CONFIGS)
def test_more_than_twice_grad_accum(runs, config):
    """5 micro-batches with _grad_accum_steps = 2: one entry per pass."""
    assert _states(runs, config, "extra.ga2.p5") == _states(runs, config, "regular.p5")


@mark.parametrize("config", CONFIGS)
@mark.parametrize("ga,m", WINDOWS)
def test_shared_layer_window(runs, config, ga, m):
    """A layer called twice per forward pass with _uses_per_forward = 2: m micro-batches,
    zero_grad, ga - m micro-batches and step update as with _grad_accum_steps = ga - m."""
    window = _states(runs, config, f"shared_window.ga{ga}.m{m}")
    assert window == _states(runs, config, f"shared.p{ga - m}")


@mark.parametrize("config", CONFIGS)
@mark.parametrize("ga", GRAD_ACCUM)
def test_shared_layer_uses_per_forward_regular(runs, config, ga):
    """In a regular window, _uses_per_forward = 2 changes nothing for a layer called twice."""
    assert _states(runs, config, f"shared_uses.p{ga}") == _states(runs, config, f"shared.p{ga}")


@mark.parametrize("config", CONFIGS)
def test_transfer_counter(runs, config):
    """In every arm, the transfer counter grows by ROWS times the micro-batches of the step, and
    the transfer at step TRANSFER_STEP resets it."""
    wrong = {}
    for arm, (_, _, _, passes, _) in ARMS.items():
        states = runs[config]["arms"][arm]
        if not isinstance(states, list):
            wrong[arm] = "raised"
            continue
        increment, counter, transfers, expected = ROWS * passes, 0, 0, []
        for step in range(1, STEPS + 1):
            counter += increment
            if step % TRANSFER_STEP == 0:
                counter, transfers = 0, transfers + 1
            expected.append([counter, transfers, increment])
        got = [
            [item["transfer_counter"], item["num_transfers"], item["_last_m_batch"]]
            for item in states[1:]
        ]
        if got != expected:
            wrong[arm] = {"got": got, "expected": expected}
    assert not wrong, wrong


@mark.parametrize("config", CONFIGS)
def test_reference_arms_move(runs, config):
    """Controls of the comparisons: every step of a reference arm moves A and B, and C moves at
    the transfer only."""
    for arm in REFERENCE_ARMS:
        states = _states(runs, config, arm)
        assert len(states) == STEPS + 1, arm
        for step, (before, after) in enumerate(zip(states, states[1:]), start=1):
            assert after["tile_a"] != before["tile_a"], (arm, step)
            assert after["tile_b"] != before["tile_b"], (arm, step)
            transfer = step % TRANSFER_STEP == 0
            assert (after["tile_c"] != before["tile_c"]) == transfer, (arm, step)


@mark.parametrize("config", CONFIGS)
def test_invalid_uses_per_forward(runs, config):
    """A _uses_per_forward that is not an int >= 1, or that does not divide the number of
    entries, raises ValueError."""
    out = runs[config]["invalid_uses"]
    assert isinstance(out, dict), out
    for uses in INVALID_USES:
        message = out[repr(uses)]
        assert "optimizer._uses_per_forward must be None or an int >= 1" in message, (uses, out)
    for part in ("n_micro = 4", "_uses_per_forward = 3", "_grad_accum_steps = 2"):
        assert part in out["3"], out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        sys.exit(main([__file__, "-q"]))
