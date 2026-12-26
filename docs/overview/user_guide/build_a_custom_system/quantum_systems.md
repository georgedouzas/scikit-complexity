# Quantum systems

This page builds a quantum system, such as a chain of spins, and follows its state in time or finds its spectrum. A
quantum system is a set of quantum subsystems whose state is one vector of their joint Hilbert space, the complex
vector space whose unit vectors are the possible states.

## The spectrum of a chain of spins

This section finds the two lowest energies of a chain of four spins, the Heisenberg chain. Every spin one half is a
member of an [`Element`](../core_components/elements.md#element) whose value `hilbert` describes the Hilbert space of
its state `psi`. Neighbouring spins on a ring exchange their spin with the coupling `J`, the Heisenberg exchange
`J (Sx Sx + Sy Sy + Sz Sz)`, which the `rate` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) adds to the
Hamiltonian.
The compiled problem gives the matrix of the generator, and NumPy diagonalises it.

```python fixture:extra_physics_quantum
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import local_operator
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.compile import OperatorCompiler
from skcomplex.systems import System
from skcomplex.types import Observable


class SpinHalf:
    dimension, basis, display = 2, {'up': 0, 'down': 1}, 'z'
    operators = {
        'x': (np.array([[0, 0.5], [0.5, 0]]), True),
        'y': (np.array([[0, -0.5j], [0.5j, 0]]), True),
        'z': (np.diag([0.5, -0.5]), True),
    }

    def _get_compiler(self):
        return OperatorCompiler()


def heisenberg(s):
    first, second = s.source.psi, s.target.psi
    return [DynamicLaw(rate=s.J * sum(local_operator(first, name) * local_operator(second, name) for name in 'xyz'))]


def spin_chain(n_sites, observables=()):
    values = {'psi': ['up', 'down'] * (n_sites // 2), 'hilbert': SpinHalf()}
    spins = Element('chain', values=values, space=LatticeSpace(n_sites))
    exchange = Interaction('exchange', among='chain', along='edges', constants={'J': 1.0}, laws=heisenberg)
    return System(elements=[spins], interactions=[exchange], observables=observables)


problem = spin_chain(4).prepare().simulate(horizon=1.0).problem
generator = problem.get_generator_at(0.0, problem.initial_constants)
np.linalg.eigvalsh(generator.toarray())[:2].round(6).tolist()
```

The two lowest energies are -2.0 and -1.0, in units of the coupling.

The core names the machinery of operators for its mathematics, linear operator dynamics on tensor products. The words
of physics live in the gallery, whose module [`shared/physics/quantum.py`][quantum] holds the qubit, the bosonic mode,
and the analysis `operator_measures`, which gives spectra, ground states, purities, and entanglement. That module is
not installed with the library, so you copy what you need from it. The gallery script of the [Heisenberg
chain][heisenberg] uses it.

Every subsystem holds its state `psi` in a Hilbert space that it describes by four names: `dimension`, `operators`, a
mapping from operator name to its matrix and whether it is Hermitian, `basis`, a mapping from the label of a basis state
to its index, and `display`, the operator whose expectation visuals show. The value `hilbert` above gives these names,
and its method `_get_compiler` names the compiler of quantum systems. A subsystem of your own declares the operators it
needs. Typical subsystems have these operators.

- A spin has the components `x`, `y`, `z` and the ladder operators `plus` and `minus` of spin `j`.
- A qubit has the Pauli matrices.
- A mode has `annihilate`, `create`, and `number`, truncated at a largest number of quanta.
- A particle on the sites of a lattice or a network has its `laplacian` and its `adjacency`.

A group of subsystems, such as an [`Element`](../core_components/elements.md#element) of spins with one member per site
of a space, is the tensor product of the spaces of its members, in member order. The initial state of every subsystem is
a basis label, an index, or a vector. Since the space names the compiler of quantum systems, `prepare` compiles a system
of such elements to the operator form by itself. A cavity that holds a mode truncated at four quanta has five
dimensions. Compiling checks that every operator is a square matrix of the dimension and that every basis index lies
within it, with an error that names the element.

## Operators and laws

This section writes the generator of a system from the operators of its subsystems. The
[`Interaction`](../core_components/interactions.md#interaction) `exchange` above, bound `among` the spins, writes the
exchange once for a bond and sets it as the `rate` of a `DynamicLaw`. Here the chain has six sites and starts in the
alternating state up, down, up, down, up, down, and its observable `sz` records the expectation of `Sz` at every site.

```python continuation fixture:extra_physics_quantum
def local_spin(member):
    return local_operator(member.psi, 'z')


def keep_sites(values):
    return values


sz = Observable('sz', local_spin, group='chain', kind=keep_sites)
trajectory = spin_chain(6, observables=[sz]).prepare().simulate(horizon=np.arange(5) * 0.5)
trajectory.get_values('sz').shape, round(float(np.ptp(trajectory.get_values('energy'))), 8)
```

The record of `sz` has the shape `(5, 6)`, five output times by six sites. The energy varies by 0.0 over the run, so
the unitary evolution conserves it exactly.

Laws name the operators of a subsystem with `local_operator(s.psi, name)`, from
`skcomplex.components.laws.utils`. Operators combine by sums, numbers, and symbolic coefficients of constants
and time. `operator_product` and `dagger` keep the order of products and adjoints. A
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) builds the dynamics, and needs no `target`, since its operators
name their subsystems.

- `DynamicLaw(rate=operator)` adds the operator to the generator, with `ħ = 1`.
- A jump whose `change` is an operator, such as `jumps={'decay': {'frequency': 0.5, 'change': L}}`, adds a Lindblad
  dissipator of the collapse operator `L` at the rate 0.5, a term that lets the system lose energy or coherence to its
  surroundings, which makes the system open.
- Any other field on a state of a Hilbert space, such as a `noise`, is the issue `operator-term`.

An interaction bound `among` a group along the edges is written once for a bond, with `s.source` and `s.target`. It acts
on every pair of neighbours of the space of that group, here the
[`LatticeSpace`](../core_components/spaces.md#latticespace) of six sites. Compiling checks that the generator is
Hermitian, and that the dimension stays within the `max_dimension` of the operator solver.

A whole-system initial state, such as an entangled vector or `'ground'`, is start data of `prepare`, such as
`prepare({'<system label>.state': value})`.

## Solvers, observables, and spectra

This section chooses how the state evolves, records the expectations of operators, and diagonalises the generator
exactly. `prepare` compiles a system of quantum elements to the operator form. Its state is stored as complex pairs
under `<system>.state`, a pure state for a closed system and a density matrix for an open one. Three
solvers of `skcomplex.engine.solvers` hand every frame to QuTiP.

- `UnitarySolver` solves the Schrödinger equation.
- `LindbladSolver`, the default, solves the master equation.
- `JumpTrajectoriesSolver` draws quantum jumps from the random stream of the run.

A dephasing of every spin, a jump of its `z` component, makes the chain open, and the default solver evolves its
density matrix.

```python continuation fixture:extra_physics_quantum
def dephasing(s):
    jumps = {f'dephase_{i}': {'frequency': 1.0, 'change': local_operator(m.psi, 'z')} for i, m in enumerate(s.target)}
    return [DynamicLaw(jumps=jumps)]


noise = Interaction('noise', roles={'target': 'chain'}, laws=dephasing)
closed = spin_chain(4)
dephased = System(elements=closed.elements, interactions=[*closed.interactions, noise]).prepare()
dephased.simulate(horizon=np.arange(3.0)).get_values('purity').round(3).tolist()
```

The purity falls from 1 to 0.585 and then to 0.246, as the spins lose their coherence. A density matrix of a pure state
has the purity 1.

An `Observable` whose expression is an operator records its expectation. One over a group gives one value per member
when its `kind` is a function that keeps the values, as `sz` of the chain does. Every quantum run also records its
`energy`, and its `purity` when it is open. Groups on a lattice stream the space-time image of their local expectations
to Rerun.

The analysis `operator_measures(system, kind=...)` of [`shared/physics/quantum.py`][quantum] analyses quantum systems by
its kind.

- `'spectrum'` and `'ground-state'` diagonalise the generator exactly, optionally in the sector of a conserved
  diagonal operator.
- `'purity'` and `'entanglement'` read trajectories.

`symbolic(system, kind='hamiltonian')` prints the Hamiltonian in operator notation.

[quantum]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/quantum.py
[heisenberg]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_quantum_heisenberg.py
