# -*- coding: utf-8 -*-

# (C) Copyright 2025, 2026 Young Woon Cho, Jaeweon Park, Jongun Won and Sangbum Kim,
# Seoul National University. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for zero_grad of the analog optimizers and the inputs and gradients stored by backward.

Backward stores the input x and the output gradient d of every analog tile in its
``AnalogContext`` (``analog_input``, ``analog_grad_output``); the optimizer step updates the
tiles from them and clears them. ``AnalogOptimizerMixin.zero_grad`` (``AnalogSGD``,
``AnalogAdam`` and the classes made by ``AnalogOptimizer``) calls ``zero_grad`` of the torch
optimizer and then clears the stored inputs and gradients of every ``AnalogContext`` in its
parameter groups, for ``set_to_none`` True and False. Micro-batches back-propagated without a
step (for example the last micro-batches of an epoch whose number of micro-batches is not a
multiple of the gradient accumulation) then enter no later step, for the analog tiles as for the
digital parameters.

Each arm runs STEPS steps of GA micro-batches of ROWS rows (the same data in every arm):

    none       zero_grad, then the forward and backward passes of each step and the step
    none2      'none' again (no layer draws random numbers, so the arms compare bit for bit)
    leftover   GA - 1 micro-batches (at least one) of LEFT_ROWS rows back-propagated without a
               step, then as 'none'
    kept       as 'leftover' without the first zero_grad: the leftover enters the first step
    between    the forward passes of each step, zero_grad, then their backward passes and the
               step

for these layers:

    fp         an analog layer with a FloatingPoint device and a digital layer (AnalogSGD;
               'fp_adam': AnalogAdam)
    tt         a Tiki-Taka layer: TransferCompound of two ConstantStep devices, one column
               transferred every second update vector
    ctt        a chopped Tiki-Taka layer: ChoppedTransferCompound, one column transferred every
               update vector, input choppers switched at regular intervals
    nfi, fi    an LR-TT layer with forward_inject False / True: ConstantStep A and B with
               floating-point updates, an ideal C, no transfer during the run, A, B and C set
               to fixed values

with GA 1, 2 and 3 ('keep': every zero_grad with set_to_none=False; 'one_group': no
regroup_param_groups, so all contexts stay in one parameter group, together with the digital
parameters, if any). All layers have perfect I/O and devices without device-to-device and
cycle-to-cycle variation; the Tiki-Taka layers update and transfer with deterministic pulse
trains. The arms run with the step of aihwkit ('plain') and with the step of
``aihwkit.optim.lrtt_grad_accum_patch`` ('patched', imported before the first optimizer is
created, with ``optimizer._grad_accum_steps = GA``), each in a subprocess without GPU and with
one OpenMP thread.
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
from aihwkit.optim import AnalogAdam, AnalogOptimizer, AnalogSGD
from aihwkit.optim.analog_optimizer import AnalogOptimizerMixin
from aihwkit.optim.context import AnalogContext
from aihwkit.simulator.configs import FloatingPointRPUConfig, UnitCellRPUConfig
from aihwkit.simulator.configs.compounds import ChoppedTransferCompound, TransferCompound
from aihwkit.simulator.configs.devices import ConstantStepDevice, IdealDevice
from aihwkit.simulator.configs.lrtt_python import PythonLRTTDevice
from aihwkit.simulator.configs.lrtt_rpu_config import PythonLRTTRPUConfig
from aihwkit.simulator.parameters.enums import PulseType
from aihwkit.simulator.parameters.mapping import MappingParameter

X, D, R = 5, 6, 2
STEPS, ROWS, LEFT_ROWS = 2, 4, 3
TAG = "ZERO_GRAD "
PACKAGE = os.path.realpath(os.path.dirname(aihwkit.__file__))
MODES = ("plain", "patched")
STEP_FUNCTIONS = {
    "plain": "aihwkit.optim.analog_optimizer.AnalogOptimizerMixin.step",
    "patched": "aihwkit.optim.lrtt_grad_accum_patch._step_grad_accum",
}
ZERO_GRAD = "aihwkit.optim.analog_optimizer.AnalogOptimizerMixin.zero_grad"
# name: (layer, optimizer, gradient accumulation GA, set_to_none of every zero_grad)
SCENARIOS = {
    "fp_ga1": ("fp", "sgd", 1, True),
    "fp_ga2": ("fp", "sgd", 2, True),
    "fp_ga3": ("fp", "sgd", 3, True),
    "fp_one_group_ga2": ("fp", "sgd_one_group", 2, True),
    "fp_adam_ga2": ("fp", "adam", 2, True),
    "fp_keep_ga2": ("fp", "sgd", 2, False),
    "tt_ga1": ("tt", "sgd", 1, True),
    "tt_ga2": ("tt", "sgd", 2, True),
    "tt_ga3": ("tt", "sgd", 3, True),
    "tt_keep_ga2": ("tt", "sgd", 2, False),
    "ctt_ga1": ("ctt", "sgd", 1, True),
    "ctt_ga2": ("ctt", "sgd", 2, True),
    "nfi_ga1": ("nfi", "sgd", 1, True),
    "nfi_ga2": ("nfi", "sgd", 2, True),
    "nfi_ga3": ("nfi", "sgd", 3, True),
    "nfi_keep_ga2": ("nfi", "sgd", 2, False),
    "fi_ga1": ("fi", "sgd", 1, True),
    "fi_ga2": ("fi", "sgd", 2, True),
    "fi_ga3": ("fi", "sgd", 3, True),
    "fi_one_group_ga2": ("fi", "sgd_one_group", 2, True),
}
ARMS = ("none", "none2", "leftover", "kept", "between")
COUNTERS = ("num_a_updates", "num_b_updates", "transfer_counter", "_last_m_batch", "num_transfers")
# The weights that every step of 'none' moves.
ANALOG_KEYS = {
    "fp": ("analog",),
    "tt": ("fast", "slow"),
    "ctt": ("fast", "slow"),
    "nfi": ("tile_a", "tile_b"),
    "fi": ("tile_a", "tile_b"),
}
# The stored [inputs, output gradients] of the contexts of a layer after one backward pass
# (LR-TT: A, B and C; without forward_inject only C is in the graph).
RECORDS = {"fp": [[1, 1]], "tt": [[1, 1]], "nfi": [[0, 0], [0, 0], [1, 1]], "fi": [[1, 1]] * 3}
# (set_to_none of the zero_grad, backward passes before it)
CLEARS = ((True, 1), (False, 2))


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


def _perfect_io(rpu_config):
    rpu_config.forward.is_perfect = True
    rpu_config.backward.is_perfect = True
    return rpu_config


def _fixed(shape, generator):
    return 0.3 * torch.randn(*shape, generator=generator)


def _build_fp():
    model = torch.nn.Sequential(
        AnalogLinear(X, D, bias=False, rpu_config=FloatingPointRPUConfig()), torch.nn.Linear(D, D)
    )

    def fp_state():
        return {
            "analog": _digest(model[0].get_weights()[0]),
            "weight": _digest(model[1].weight),
            "bias": _digest(model[1].bias),
        }

    return model, fp_state


def _build_tiki_taka(chopped):
    kwargs = {
        "unit_cell_devices": [_constant_step(2.0**-6), _constant_step(2.0**-7)],
        "units_in_mbatch": False,
        "fast_lr": 0.5,
    }
    if chopped:
        device = ChoppedTransferCompound(
            transfer_every=1, in_chop_prob=0.5, in_chop_random=False, **kwargs
        )
    else:
        device = TransferCompound(transfer_every=2, **kwargs)
    device.transfer_forward.is_perfect = True
    device.transfer_update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    rpu_config = _perfect_io(UnitCellRPUConfig(device=device))
    rpu_config.update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    model = AnalogLinear(X, D, bias=False, rpu_config=rpu_config)
    model.set_weights(_fixed((D, X), torch.Generator().manual_seed(1)))
    tile = next(model.analog_tiles())

    def tiki_taka_state():
        hidden = tile.get_hidden_parameters()
        out = {
            "weights": _digest(tile.tile.get_weights()),
            "fast": _digest(hidden["hidden_weights_0"]),
            "slow": _digest(hidden["hidden_weights_1"]),
        }
        if chopped:
            out["buffer"] = _digest(hidden["buffered_FP_weight_0"])
        return out

    return model, tiki_taka_state


def _build_lrtt(forward_inject):
    device = PythonLRTTDevice(
        rank=R,
        transfer_every=10**6,
        scale_transfer_lr=False,
        fast_lr=0.05,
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
    rpu_config = _perfect_io(PythonLRTTRPUConfig(device=device))
    model = AnalogLinear(X, D, bias=False, rpu_config=rpu_config)
    controller = model.analog_module.controller
    generator = torch.Generator().manual_seed(1)
    # tile_a holds A [D, R], tile_b holds B [R, X] and tile_c the visible weight C [D, X].
    for name, shape in (("tile_a", (D, R)), ("tile_b", (R, X)), ("tile_c", (D, X))):
        getattr(controller, name).tile.set_weights(_fixed(shape, generator))

    def lrtt_state():
        out = {
            name: _digest(getattr(controller, name).tile.get_weights())
            for name in ("tile_a", "tile_b", "tile_c")
        }
        out.update({key: int(getattr(controller, key)) for key in COUNTERS})
        out["digital"] = [
            _digest(param) for param in model.parameters() if not isinstance(param, AnalogContext)
        ]
        return out

    return model, lrtt_state


def build(layer):
    """Return the model of a layer and a function that returns its state: the sha256 of the
    weights (fp: the analog layer and the digital weight and bias; tt, ctt: the visible weights,
    the fast and the slow device and the buffer; LR-TT: A, B, C and the digital parameters of
    the layer, if any) and the LR-TT counters."""
    torch.manual_seed(0)
    if layer == "fp":
        return _build_fp()
    if layer in ("tt", "ctt"):
        return _build_tiki_taka(layer == "ctt")
    return _build_lrtt(layer == "fi")


def optimizer(model, kind, grad_accum):
    """Return AnalogSGD ('adam': AnalogAdam) over all parameters of the model, set up as in the
    training scripts; every analog context gets a parameter group of its own unless kind is
    'sgd_one_group'."""
    opt = (AnalogAdam if kind == "adam" else AnalogSGD)(model.parameters(), lr=0.1)
    if kind != "sgd_one_group":
        opt.regroup_param_groups()
    opt._grad_accum_steps = grad_accum
    return opt


def _loss(model, x, w):
    return (model(x) * w).sum()


def micro_batches(grad_accum):
    """Return STEPS lists of GA micro-batches (x, w) of ROWS rows."""
    generator = torch.Generator().manual_seed(3)
    return [
        [
            (torch.randn(ROWS, X, generator=generator), torch.randn(ROWS, D, generator=generator))
            for _ in range(grad_accum)
        ]
        for _ in range(STEPS)
    ]


def leftover_batches(count):
    """Return `count` micro-batches (x, w) of LEFT_ROWS rows."""
    generator = torch.Generator().manual_seed(4)
    return [
        (
            torch.randn(LEFT_ROWS, X, generator=generator),
            torch.randn(LEFT_ROWS, D, generator=generator),
        )
        for _ in range(count)
    ]


def run_arm(scenario, arm):
    """Return the states of one arm (module docstring): before training and after every
    step."""
    layer, kind, grad_accum, set_to_none = SCENARIOS[scenario]
    model, state = build(layer)
    opt = optimizer(model, kind, grad_accum)
    states = [state()]
    if arm in ("leftover", "kept"):
        for x, w in leftover_batches(max(1, grad_accum - 1)):
            _loss(model, x, w).backward()
    if arm != "kept":
        opt.zero_grad(set_to_none=set_to_none)
    for batches in micro_batches(grad_accum):
        if arm == "between":
            losses = [_loss(model, x, w) for x, w in batches]
            opt.zero_grad(set_to_none=set_to_none)
            for loss in losses:
                loss.backward()
        else:
            for x, w in batches:
                _loss(model, x, w).backward()
        opt.step()
        opt.zero_grad(set_to_none=set_to_none)
        states.append(state())
    return states


def _records(opt):
    """Return the numbers of stored inputs and output gradients of each analog context of the
    optimizer."""
    return [
        [len(param.analog_input), len(param.analog_grad_output)]
        for group in opt.param_groups
        for param in group["params"]
        if isinstance(param, AnalogContext)
    ]


def _digital_grads(opt):
    return [
        "none" if param.grad is None else ("zero" if not param.grad.any() else "nonzero")
        for group in opt.param_groups
        for param in group["params"]
        if not isinstance(param, AnalogContext)
    ]


def clears(layer):
    """Return the stored entries and gradients of a layer around zero_grad, and whether a
    backward pass before a zero_grad changes the next step."""
    x, w = leftover_batches(1)[0]
    model, state = build(layer)
    opt = optimizer(model, "sgd", 1)
    rows = []
    for set_to_none, passes in CLEARS:
        for _ in range(passes):
            _loss(model, x, w).backward()
        before = _records(opt)
        opt.zero_grad(set_to_none=set_to_none)
        rows.append(
            {
                "set_to_none": set_to_none,
                "before": before,
                "after": _records(opt),
                "digital": _digital_grads(opt),
            }
        )
    start = state()
    _loss(model, x, w).backward()
    opt.zero_grad()
    opt.step()
    rows.append({"dropped_step_unchanged": state() == start})
    return rows


def other_optimizer():
    """Return the stored entries of two optimizers after one backward pass through both of
    their models, zero_grad of the first and then zero_grad of the second."""
    x, w = leftover_batches(1)[0]
    first, second = build("fp")[0], build("fp")[0]
    opt_first, opt_second = optimizer(first, "sgd", 1), optimizer(second, "sgd", 1)
    (_loss(first, x, w) + _loss(second, x, w)).backward()
    opt_first.zero_grad()
    out = {"first": _records(opt_first), "second": _records(opt_second)}
    opt_second.zero_grad()
    out["second_cleared"] = _records(opt_second)
    return out


def _name(function):
    while hasattr(function, "__wrapped__"):
        function = function.__wrapped__
    return f"{getattr(function, '__module__', '?')}.{getattr(function, '__qualname__', '?')}"


def resolution():
    """Return the zero_grad that instances of the analog optimizer classes call."""
    params = [torch.nn.Parameter(torch.zeros(2))]
    opts = {
        "AnalogSGD": AnalogSGD(params, lr=0.1),
        "AnalogAdam": AnalogAdam(params, lr=0.1),
        "AnalogOptimizer": AnalogOptimizer(torch.optim.SGD, params, lr=0.1),
    }
    return {name: _name(type(opt).zero_grad) for name, opt in opts.items()}


def _call(function, *args):
    """Return the result of a part of the worker, or its traceback if it raises."""
    try:
        return function(*args)
    except Exception:  # pylint: disable=broad-except
        return traceback.format_exc()[-3000:]


def run():
    """Return everything the tests compare (worker)."""
    out = {
        "package": PACKAGE,
        "resolution": _call(resolution),
        "clears": {layer: _call(clears, layer) for layer in RECORDS},
        "other": _call(other_optimizer),
        "arms": {
            f"{scenario}.{arm}": _call(run_arm, scenario, arm)
            for scenario in SCENARIOS
            for arm in ARMS
        },
    }
    out["step"] = {"AnalogSGD": _name(AnalogSGD.step), "AnalogAdam": _name(AnalogAdam.step)}
    return out


def worker(mode):
    """Print the results of one step function (entry point of the subprocesses).

    In the 'patched' mode, the patch is imported before the first optimizer is created: torch
    wraps the step method of an optimizer class when the first instance of the class is
    created.
    """
    if mode == "patched":
        # pylint: disable=import-outside-toplevel, unused-import
        import aihwkit.optim.lrtt_grad_accum_patch  # noqa: F401
    print(TAG + json.dumps(run()))


def _run_mode(mode):
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
    )
    res = subprocess.run(
        [sys.executable, "-B", os.path.abspath(__file__), "--worker", mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    lines = [line for line in res.stdout.splitlines() if line.startswith(TAG)]
    assert res.returncode == 0 and lines, (
        mode,
        res.returncode,
        res.stdout[-3000:],
        res.stderr[-3000:],
    )
    out = json.loads(lines[-1][len(TAG) :])
    assert out["package"] == PACKAGE, (out["package"], PACKAGE)
    return out


@fixture(scope="module")
def results():
    """Return the results of both step functions, each from its own subprocess, which imports
    the aihwkit package of this process."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(MODES, pool.map(_run_mode, MODES)))


def _arms(results, mode, scenario, names):
    """Return the states of the named arms of a scenario; an arm that raised fails the test."""
    arms = {arm: results[mode]["arms"][f"{scenario}.{arm}"] for arm in names}
    raised = {arm: value for arm, value in arms.items() if not isinstance(value, list)}
    assert not raised, raised
    return arms


CASES = [(mode, scenario) for mode in MODES for scenario in SCENARIOS]


def test_zero_grad_resolution():
    """AnalogSGD, AnalogAdam and AnalogOptimizer use the zero_grad of AnalogOptimizerMixin."""
    assert "zero_grad" in vars(AnalogOptimizerMixin)
    params = [torch.nn.Parameter(torch.zeros(2))]
    for opt in (
        AnalogSGD(params, lr=0.1),
        AnalogAdam(params, lr=0.1),
        AnalogOptimizer(torch.optim.SGD, params, lr=0.1),
    ):
        assert type(opt).zero_grad is AnalogOptimizerMixin.zero_grad, type(opt)


@mark.parametrize("mode", MODES)
def test_step_function(results, mode):
    """Each subprocess updates through its step function."""
    expected = dict.fromkeys(("AnalogSGD", "AnalogAdam"), STEP_FUNCTIONS[mode])
    assert results[mode]["step"] == expected


@mark.parametrize("mode", MODES)
def test_zero_grad_resolution_with_step_function(results, mode):
    """With and without the patch, instances of the three classes call the mixin's zero_grad."""
    names = ("AnalogSGD", "AnalogAdam", "AnalogOptimizer")
    assert results[mode]["resolution"] == dict.fromkeys(names, ZERO_GRAD)


@mark.parametrize("mode", MODES)
@mark.parametrize("layer", RECORDS)
def test_zero_grad_clears(results, mode, layer):
    """zero_grad empties the stored entries of every context of the optimizer (set_to_none True
    and False) after the digital zero_grad, and a backward pass before it enters no step."""
    rows = results[mode]["clears"][layer]
    assert isinstance(rows, list), rows
    for row, (set_to_none, passes) in zip(rows[:2], CLEARS):
        assert row["set_to_none"] is set_to_none, row
        assert row["before"] == [[passes * n for n in rec] for rec in RECORDS[layer]], row
        assert row["after"] == [[0, 0]] * len(RECORDS[layer]), row
        assert set(row["digital"]) <= {"none" if set_to_none else "zero"}, row
        assert layer != "fp" or len(row["digital"]) == 2, row
    assert rows[2] == {"dropped_step_unchanged": True}, rows[2]


@mark.parametrize("mode", MODES)
def test_zero_grad_leaves_other_optimizer(results, mode):
    """zero_grad leaves the stored entries of the contexts of another optimizer."""
    expected = {"first": [[0, 0]], "second": [[1, 1]], "second_cleared": [[0, 0]]}
    assert results[mode]["other"] == expected, results[mode]["other"]


@mark.parametrize("mode,scenario", CASES)
def test_reference_reproduces_and_moves(results, mode, scenario):
    """Controls: the run without a leftover reproduces bit for bit, and each of its steps moves
    the analog weights."""
    arms = _arms(results, mode, scenario, ("none", "none2"))
    none = arms["none"]
    assert len(none) == STEPS + 1 and arms["none2"] == none, (arms["none2"], none)
    keys = ANALOG_KEYS[SCENARIOS[scenario][0]]
    assert all(
        after[key] != before[key] for before, after in zip(none, none[1:]) for key in keys
    ), none


@mark.parametrize("mode,scenario", CASES)
def test_leftover_without_zero_grad_enters_first_step(results, mode, scenario):
    """Control: without a zero_grad after it, the leftover changes the first step."""
    arms = _arms(results, mode, scenario, ("none", "kept"))
    none, kept = arms["none"], arms["kept"]
    assert kept[0] == none[0] and kept[1] != none[1], (kept, none)


@mark.parametrize("mode,scenario", CASES)
def test_leftover_enters_no_step(results, mode, scenario):
    """After micro-batches back-propagated without a step, zero_grad: every later step equals
    that of the run without the leftover, bit for bit."""
    arms = _arms(results, mode, scenario, ("none", "leftover"))
    assert arms["leftover"] == arms["none"], (arms["leftover"], arms["none"])


@mark.parametrize("mode,scenario", CASES)
def test_backward_after_zero_grad_is_kept(results, mode, scenario):
    """The entries are stored in backward: forward passes before zero_grad whose backward
    passes follow it update in the step as without that zero_grad."""
    arms = _arms(results, mode, scenario, ("none", "between"))
    assert arms["between"] == arms["none"], (arms["between"], arms["none"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        sys.exit(main([__file__, "-q"]))
