#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# [Begin Documentation]
"""Load a quantum angle word, reuse a gradient resource, and unlookup.

Run with: python3 phase_gradient.py
The full complex output is checked against an independent diagonal phase.
Only the address and target remain populated; every workspace is restored.
"""

import os

import numpy as np

import cudaq
from cudaq_algorithms.primitives import PhaseGradient, QROM

DATA = [0, 1,
        7]  # angles 0, +pi/4, -pi/4 modulo a full turn; address 3 pads zero
BITS = 3


def main():
    cudaq.set_target(os.environ.get("CUDAQ_DEFAULT_SIMULATOR", "qpp-cpu"))
    resource = PhaseGradient(BITS)
    table = QROM(DATA, address_bits=2, output_bits=BITS, variant="select")
    prepare, undo = resource.prepare_kernel(), resource.unprepare_kernel()
    phase, lookup = resource.phase_kernel(), table.kernel
    ladder_width = table.num_ladder
    scratch_width = max(resource.num_scratch, ladder_width)
    phase_scratch = resource.num_scratch

    @cudaq.kernel
    def circuit():
        target = cudaq.qubit()
        address = cudaq.qvector(2)
        word = cudaq.qvector(BITS)
        gradient = cudaq.qvector(BITS)
        scratch = cudaq.qvector(scratch_width)
        h(target)
        r1(0.17, target)
        h(address[0])
        h(address[1])
        r1(0.31, address[0])
        prepare(gradient)
        lookup(address, scratch.front(ladder_width), word)
        phase(word, target, gradient, scratch.front(phase_scratch))
        # Reuse the SAME resource without another preparation. These two
        # forward phases add; they do not cancel as in an inverse test.
        phase(word, target, gradient, scratch.front(phase_scratch))
        lookup(address, scratch.front(ladder_width), word)
        undo(gradient)

    state = np.asarray(cudaq.get_state(circuit))
    expected = np.zeros_like(state)
    for address in range(4):
        word = DATA[address] if address < len(DATA) else 0
        for target in range(2):
            angle = (0.17 * target + 0.31 * (address & 1) +
                     2 * 2 * np.pi * word * target / (1 << BITS))
            expected[target | (address << 1)] = np.exp(1j * angle) / np.sqrt(8)
    error = float(np.max(np.abs(state - expected)))
    np.testing.assert_allclose(state, expected, atol=1e-10, rtol=0)
    print(f"QROM -> two arithmetic phases -> unlookup: max error {error:.3e}")
    print("Word, gradient and scratch returned to zero.")
    print(f"Resource preparation: {BITS} H + {BITS} dyadic R1 rotations; "
          "unpreparation has the same cost.")
    print(f"Two variable phases: {2*resource.phase_toffoli_count} logical "
          "Toffolis, excluding QROM and resource preparation/synthesis.")


if __name__ == "__main__":
    main()
