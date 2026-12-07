# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent joint-state and resource checks for catalytic phases."""

import math

import numpy as np
import pytest

import cudaq
from cudaq_algorithms import state_from
from cudaq_algorithms.primitives import PhaseGradient, QROM


@pytest.mark.parametrize("width", [
    None, True, False, 0, -1, 53, 3.0, 1.5, "3",
    float("nan"),
    float("inf"),
    np.bool_(True)
])
def test_invalid_width(width):
    with pytest.raises(ValueError, match="integer from 1 to 52"):
        PhaseGradient(width)


def test_integer_width_and_upper_bound():
    resource = PhaseGradient(np.int64(3))
    assert type(resource.width) is int
    assert resource.width == 3 and resource.num_scratch == 4
    angles = PhaseGradient(52).preparation_angles
    assert len(angles) == 52
    assert angles[0] == -math.tau / 2**52
    assert angles[-1] == -math.pi


@pytest.mark.parametrize("adjoint", [None, 0, 1, "yes", np.bool_(True)])
def test_invalid_adjoint(adjoint):
    with pytest.raises(ValueError, match="boolean"):
        PhaseGradient(3).phase_kernel(adjoint=adjoint)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("adjoint", [False, True])
def test_entangled_words_target_and_preserved_gradient(bits, adjoint):
    resource = PhaseGradient(bits)
    prepare = resource.prepare_kernel()
    phase = resource.phase_kernel(adjoint=adjoint)
    scratch_width = resource.num_scratch
    size = 1 << bits
    rng = np.random.default_rng(37 + bits)
    initial = rng.normal(size=2 * size) + 1j * rng.normal(size=2 * size)
    initial /= np.linalg.norm(initial)

    @cudaq.kernel
    def run(state: cudaq.State):
        logical = cudaq.qvector(state)  # target, then word (low bits first)
        gradient = cudaq.qvector(bits)
        scratch = cudaq.qvector(scratch_width)
        prepare(gradient)
        phase(logical[1:bits + 1], logical[0], gradient, scratch)

    expected = np.zeros(1 << (1 + 2 * bits + scratch_width), complex)
    sign = -1 if adjoint else 1
    for word in range(size):
        for target in range(2):
            logical = target | (word << 1)
            for gradient in range(size):
                index = logical | (gradient << (bits + 1))
                expected[index] = initial[logical] * np.exp(
                    2j * np.pi *
                    (sign * word * target - gradient) / size) / np.sqrt(size)
    # Full amplitudes pin inactive/active relative phases, endian order,
    # every word (including 0 and all ones), catalyst and all scratch.
    np.testing.assert_allclose(np.asarray(
        cudaq.get_state(run, state_from(initial))),
                               expected,
                               atol=1e-10,
                               rtol=0)


@pytest.mark.controlled_composition
def test_external_control_preserves_relative_phases():
    bits = 2
    resource = PhaseGradient(bits)
    prepare, undo = resource.prepare_kernel(), resource.unprepare_kernel()
    phase = resource.phase_kernel()
    scratch_width = resource.num_scratch
    initial = np.exp(0.17j * np.arange(16)) / 4

    @cudaq.kernel
    def run(state: cudaq.State):
        logical = cudaq.qvector(state)  # enable, target, then word
        gradient = cudaq.qvector(bits)
        scratch = cudaq.qvector(scratch_width)
        prepare(gradient)
        cudaq.control(phase, logical[0], logical[2:4], logical[1], gradient,
                      scratch)
        undo(gradient)

    expected = np.zeros(1 << (4 + bits + scratch_width), complex)
    for index, amplitude in enumerate(initial):
        enable, target, word = index & 1, (index >> 1) & 1, index >> 2
        expected[index] = amplitude * np.exp(
            2j * np.pi * word * target * enable / (1 << bits))
    np.testing.assert_allclose(np.asarray(
        cudaq.get_state(run, state_from(initial))),
                               expected,
                               atol=1e-10,
                               rtol=0)


def test_repeated_noncancelling_phases_share_one_resource():
    bits = 3
    resource = PhaseGradient(bits)
    prepare, undo = resource.prepare_kernel(), resource.unprepare_kernel()
    forward, inverse = resource.phase_kernel(), resource.phase_kernel(
        adjoint=True)
    scratch_width = resource.num_scratch
    rng = np.random.default_rng(211)
    initial = rng.normal(size=4 << bits) + 1j * rng.normal(size=4 << bits)
    initial /= np.linalg.norm(initial)

    @cudaq.kernel
    def run(state: cudaq.State, roundtrip: bool):
        logical = cudaq.qvector(state)  # two targets, then the word
        gradient = cudaq.qvector(bits)
        scratch = cudaq.qvector(scratch_width)
        prepare(gradient)
        forward(logical[2:bits + 2], logical[0], gradient, scratch)
        inverse(logical[2:bits + 2], logical[1], gradient, scratch)
        forward(logical[2:bits + 2], logical[0], gradient, scratch)
        if roundtrip:
            inverse(logical[2:bits + 2], logical[0], gradient, scratch)
            forward(logical[2:bits + 2], logical[1], gradient, scratch)
            inverse(logical[2:bits + 2], logical[0], gradient, scratch)
        undo(gradient)

    for roundtrip in (False, True):
        expected = np.zeros(1 << (2 + 2 * bits + scratch_width), complex)
        for index, amplitude in enumerate(initial):
            word, target0, target1 = index >> 2, index & 1, (index >> 1) & 1
            angle = 0 if roundtrip else 2 * np.pi * word * (
                2 * target0 - target1) / (1 << bits)
            expected[index] = amplitude * np.exp(1j * angle)
        np.testing.assert_allclose(np.asarray(
            cudaq.get_state(run, state_from(initial), roundtrip)),
                                   expected,
                                   atol=1e-10,
                                   rtol=0)


@pytest.mark.parametrize("variant", ["select", "select_swap"])
def test_qrom_phase_unlookup_preserves_entangled_reference(variant):
    bits = 3
    data = [0, 1, 7]  # zero, positive step, and minus one step modulo 8
    table = QROM(data, address_bits=2, output_bits=bits, variant=variant)
    resource = PhaseGradient(bits)
    lookup, phase = table.kernel, resource.phase_kernel()
    prepare, undo = resource.prepare_kernel(), resource.unprepare_kernel()
    scratch_width = max(table.num_ladder, resource.num_scratch)
    ladder_width, phase_scratch_width = table.num_ladder, resource.num_scratch
    rng = np.random.default_rng(81)
    initial = rng.normal(size=16) + 1j * rng.normal(size=16)
    initial /= np.linalg.norm(initial)

    @cudaq.kernel
    def run(state: cudaq.State):
        logical = cudaq.qvector(state)  # target, two address bits, reference
        word = cudaq.qvector(bits)
        gradient = cudaq.qvector(bits)
        scratch = cudaq.qvector(scratch_width)
        prepare(gradient)
        lookup(logical[1:3], scratch.front(ladder_width), word)
        phase(word, logical[0], gradient, scratch.front(phase_scratch_width))
        lookup(logical[1:3], scratch.front(ladder_width), word)
        undo(gradient)

    expected = np.zeros(1 << (4 + 2 * bits + scratch_width), complex)
    for index, amplitude in enumerate(initial):
        address, target = (index >> 1) & 3, index & 1
        word = data[address] if address < len(data) else 0
        expected[index] = amplitude * np.exp(2j * np.pi * word * target /
                                             (1 << bits))
    np.testing.assert_allclose(np.asarray(
        cudaq.get_state(run, state_from(initial))),
                               expected,
                               atol=1e-10,
                               rtol=0)


@pytest.mark.parametrize("bits", [1, 2, 3, 5])
@pytest.mark.parametrize("adjoint", [False, True])
def test_phase_toffoli_price_matches_compiler(bits, adjoint):
    resource = PhaseGradient(bits)
    phase = resource.phase_kernel(adjoint=adjoint)
    scratch_width = resource.num_scratch

    @cudaq.kernel
    def run():
        target = cudaq.qubit()
        word = cudaq.qvector(bits)
        gradient = cudaq.qvector(bits)
        scratch = cudaq.qvector(scratch_width)
        phase(word, target, gradient, scratch)

    estimate = cudaq.estimate_resources(run)
    assert estimate.count_controls("x", 2) == resource.phase_toffoli_count
    assert estimate.count("r1") == 0
    assert estimate.count("rz") == 0


@pytest.mark.parametrize("adjoint", [False, True])
def test_resource_preparation_has_separate_rotation_cost(adjoint):
    bits = 3
    resource = PhaseGradient(bits)
    prepare = resource.unprepare_kernel(
    ) if adjoint else resource.prepare_kernel()

    @cudaq.kernel
    def run():
        gradient = cudaq.qvector(bits)
        prepare(gradient)

    estimate = cudaq.estimate_resources(run)
    assert estimate.count("h") == bits
    assert estimate.count("r1") == bits
    assert estimate.count_controls("x", 2) == 0
