# Phase-gradient arithmetic

Apply a phase specified by a quantum register using reversible arithmetic and
a reusable phase-gradient state.

Operation + object: **apply a variable phase** from a **quantum binary word**.

## Identity and source

Public API: `cudaq_algorithms.primitives.PhaseGradient(width)`, a host factory
for coherent device kernels on caller-owned registers. Source:
`python/cudaq_algorithms/primitives/_phase_gradient.py`; tests:
`tests/python/test_phase_gradient.py`. See the [source map](../source-provenance.md).
No chemistry/Givens object or new dependency is required.

## Contract and workflow

Width b is an integer in 1..52; booleans and floats are rejected. Words and
resource registers are unsigned little-endian, with bit k weighted by `2**k`.
Mint `prepare_kernel()`, `phase_kernel(adjoint=False)` and
`unprepare_kernel()` on the host. The preparation takes `gradient[b]`, initially
zero, to `2**(-b/2) sum_j exp(-2*pi*i*j/2**b)|j>`.

The phase signature is `(word[b], target:qubit, gradient[b], scratch[b+1])`.
It implements `exp(2*pi*i*a*t/2**b)` on word a and target occupation t while
preserving the word, prepared gradient and clean scratch. The word/target may
be superposed or entangled. Reuse that same gradient across applications;
unprepare it at the end if a zero resource register is required.

Every operand must be disjoint and have the declared width. These are caller
preconditions, not runtime qview validation. An arbitrary gradient state is
not promised to be restored. `adjoint=True` selects explicit subtraction;
use this inverse instead of `cudaq.adjoint` over CDKM arithmetic.
This is an R1 phase, not an Rz with a discardable scalar on quantum words.
The all-ones word is minus one phase-grid step modulo a full turn.

Direct composition: QROM into a zero word -> phase -> coherent QROM unlookup.
No separate capability protocol or composite algorithm is introduced. The
factory does not allocate registers, load words, choose angle precision or
measure an observable. Supply those application choices explicitly.

## Precision and resources

The phase is exact on the represented grid in the ideal gate model. Separate
application angle rounding from synthesis/resource-state error. Each forward
or inverse phase uses `4*b-2` logical Toffolis: 2b for masking/unmasking plus
`2*b-2` for the coherent CDKM adder. `phase_toffoli_count` excludes preparation,
lookup and synthesis. `num_scratch=b+1`; `preparation_angles` gives b dyadic
R1 angles. Preparation and unpreparation each cost b H plus b R1 gates.
These are logical counts, not hardware costs or optimized measured-adder prices.

## Verification

Run `PYTHONPATH=python pytest -q tests/python/test_phase_gradient.py` and
`PYTHONPATH=python python docs/sphinx/examples/python/phase_gradient.py`.
Compare complete complex amplitudes against the diagonal exponential, without
fitting a global phase. Cover every word at small widths, entangled targets,
external controls, a reused phase-gradient state, both inverses, QROM padding
and scratch.
Compiler checks pin the per-use Toffoli price and separate preparation gates.
Tests use 1e-10 absolute state tolerance on the FP64 simulator. Record actual
versions/target/commands with execution evidence; routing checks alone do not
establish scientific correctness or model-behavior improvement.
