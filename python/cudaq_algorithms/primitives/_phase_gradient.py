# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalytic quantum-word phases using coherent modular arithmetic.

The reusable resource is ``|G_b> = 2**(-b/2) sum_j exp(-2*pi*i*j/2**b)|j>``.
Adding a binary word a to this state kicks back ``exp(+2*pi*i*a/2**b)``.
Masking a by the target occupation therefore implements R1 on the target,
using only X/CNOT/Toffoli gates after the resource has been prepared.
"""

import math
from dataclasses import dataclass
from functools import cached_property
from numbers import Integral

import cudaq

from ._arithmetic import add_register, subtract_register


@dataclass(frozen=True)
class PhaseGradient:
    """A reusable phase-gradient resource and its word-controlled phase.

    Parameters
    ----------
    width : int
        Word and resource width b, from 1 through 52 inclusive. All
        registers use little-endian ordering: bit k has weight ``2**k``.

    Notes
    -----
    Prepare a caller-owned b-qubit resource with :meth:`prepare_kernel`.
    The kernel returned by :meth:`phase_kernel` takes
    ``(word, target, gradient, scratch)`` and implements

    ``|a>|t>|G_b>|0> -> exp(2*pi*i*a*t/2**b) |a>|t>|G_b>|0>``.

    The word and target may be superposed or entangled with other systems.
    The resource can be reused without preparing it again. The inverse
    changes the exponent sign; it uses explicit subtraction, not
    ``cudaq.adjoint`` over the CDKM kernels.

    Word and gradient each have b qubits, target is one qubit, and scratch
    has b+1 clean qubits (a masked word followed by a carry). All operands
    must be disjoint. Widths, aliasing and the prepared-resource promise
    are caller preconditions, not device-time checks. An arbitrary initial
    gradient state need not be restored by a phase application.

    Each phase uses ``4*b-2`` logical Toffolis: 2b for masking/unmasking
    plus ``2*b-2`` for the coherent CDKM adder. Resource preparation uses
    b H gates and b dyadic R1 rotations; its inverse has the same counts.
    Lookup and fault-tolerant rotation synthesis are separate costs.
    """

    width: int

    def __post_init__(self):
        if (isinstance(self.width, bool)
                or not isinstance(self.width, Integral)
                or not 1 <= self.width <= 52):
            raise ValueError(
                "phase-gradient width must be an integer from 1 to 52")
        object.__setattr__(self, "width", int(self.width))

    @property
    def num_scratch(self):
        """Number of clean scratch qubits required by a phase, ``width+1``."""
        return self.width + 1

    @property
    def phase_toffoli_count(self):
        """Logical Toffolis per forward/inverse phase, excluding preparation."""
        return 4 * self.width - 2

    @property
    def preparation_angles(self):
        """Resource R1 angles in radians, from least to most significant bit."""
        return tuple(
            math.ldexp(-math.tau, bit - self.width)
            for bit in range(self.width))

    @cached_property
    def _prepare(self):
        width = self.width
        angles = list(self.preparation_angles)

        @cudaq.kernel
        def prepare_gradient(gradient: cudaq.qview):
            for bit in range(width):
                h(gradient[bit])
                r1(angles[bit], gradient[bit])

        return prepare_gradient

    @cached_property
    def _unprepare(self):
        width = self.width
        angles = list(self.preparation_angles)

        @cudaq.kernel
        def unprepare_gradient(gradient: cudaq.qview):
            for step in range(width):
                bit = width - 1 - step
                r1(-angles[bit], gradient[bit])
                h(gradient[bit])

        return unprepare_gradient

    def prepare_kernel(self):
        """Return ``prepare(gradient: qview)`` mapping zero to ``|G_b>``."""
        return self._prepare

    def unprepare_kernel(self):
        """Return the explicit inverse of :meth:`prepare_kernel`."""
        return self._unprepare

    def _phase(self, adjoint):
        width = self.width
        arithmetic = subtract_register if adjoint else add_register

        @cudaq.kernel
        def phase_from_word(word: cudaq.qview, target: cudaq.qubit,
                            gradient: cudaq.qview, scratch: cudaq.qview):
            for bit in range(width):
                x.ctrl(target, word[bit], scratch[bit])
            arithmetic(scratch.front(width), gradient, scratch.back(1))
            for step in range(width):
                bit = width - 1 - step
                x.ctrl(target, word[bit], scratch[bit])

        return phase_from_word

    @cached_property
    def _forward(self):
        return self._phase(False)

    @cached_property
    def _inverse(self):
        return self._phase(True)

    def phase_kernel(self, *, adjoint=False):
        """Return ``phase(word, target, gradient, scratch)``.

        ``adjoint=True`` reverses the phase through modular subtraction.
        Prepare the gradient first and supply ``num_scratch`` clean qubits.
        Both directions preserve the word, gradient and scratch on that
        promised resource sector, including their coherent relative phases.
        """
        if not isinstance(adjoint, bool):
            raise ValueError("adjoint must be a boolean")
        return self._inverse if adjoint else self._forward
