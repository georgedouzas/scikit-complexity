"""
# Quantum Heisenberg system

One flipped spin in a ring of 12 spins one half spreads as a magnon. The space-time image shows the local
magnetisation of every site, one row per frame with the earliest at the top, with the flip leaving the middle site in a
light cone whose edges move at the largest group velocity of the chain.
"""

# %%
# The example builds `QuantumHeisenbergSystem` with the isotropic exchange `J = Δ = 1`, from one flipped spin at
# site 6. The state is a vector of `2^12 = 4096` complex amplitudes that QuTiP evolves by the Schrödinger equation.
# The observer saves every frame with the default blueprint, whose primary view is the space-time image of `S^z`.

import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import CC, Expression, oo
from sage.sets.real_set import RealSet
from scipy.special import jv

from shared.checks import check_system, expect_error
from shared.physics.quantum import QUBIT, ModeElement, QubitElement, SubsystemElement, mode_space, operator_measures
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import local_operator
from skcomplex.components.spaces import BaseSpace, CellSpace, LatticeSpace
from skcomplex.engine._utils import symbol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile import OperatorCompiler
from skcomplex.engine.solvers import BaseSolver, LindbladSolver, UnitarySolver
from skcomplex.engine.types import HilbertSpaceProtocol
from skcomplex.engine.viz import ExpectationVisual, RerunObserver
from skcomplex.errors import AnalysisError, IncompatibleLawsError, ParamError, ValidationError
from skcomplex.extras import load_extra
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

MIN_SPIN_DIMENSION = 2


INITIAL_STATES = ('neel', 'flip', 'domain_wall', 'ground')


BOUNDARIES = {'periodic': 'periodic', 'open': 'fixed'}


SPIN_HALF: dict[str, Any] = {
    'dimension': 2,
    'operators': {
        'x': (np.array([[0, 0.5], [0.5, 0]], dtype=complex), True),
        'y': (np.array([[0, -0.5j], [0.5j, 0]], dtype=complex), True),
        'z': (np.array([[0.5, 0], [0, -0.5]], dtype=complex), True),
        'plus': (np.array([[0, 1], [0, 0]], dtype=complex), False),
        'minus': (np.array([[0, 0], [1, 0]], dtype=complex), False),
    },
    'basis': {'up': 0, 'down': 1},
    'display': 'z',
}


def _get_spin_space(j: float) -> dict[str, Any]:
    """Return the Hilbert space of a spin of quantum number `j`.

    The quantum number is a positive multiple of one half. The basis runs from `m = j` down to `m = -j`, and the
    operators are the spin components `x`, `y`, `z` and the ladder operators `plus` and `minus`, from QuTiP of the extra
    `quantum`. The space is the dict of the keywords of a spin, to unpack into `SpinElement`. Another quantum number
    raises a `ValidationError`.
    """
    size = 2 * j + 1
    if not float(size).is_integer() or size < MIN_SPIN_DIMENSION:
        error_msg = f'A spin has j = {j!r}, which is not a positive multiple of one half.'
        raise ValidationError(error_msg)
    qutip = load_extra('qutip', 'physics-quantum', 'SpinElement')
    operators = {
        'x': (qutip.jmat(j, 'x').full(), True),
        'y': (qutip.jmat(j, 'y').full(), True),
        'z': (qutip.jmat(j, 'z').full(), True),
        'plus': (qutip.jmat(j, '+').full(), False),
        'minus': (qutip.jmat(j, '-').full(), False),
    }
    return {'dimension': int(size), 'operators': operators, 'basis': {'up': 0, 'down': int(size) - 1}, 'display': 'z'}


class SpinElement(SubsystemElement):
    """Spins of the Hilbert space they take.

    Every spin has the spin components `x`, `y`, `z` and the ladder operators.

    The basis is ordered from `m = j` to `m = -j`, so `'up'` is index 0 and `'down'` is the last index. Laws read the
    operators of the state `psi` of a spin, such as `local_operator(s.get_value('spins.psi'), 'z')`. With `space`,
    there is one spin at every site of the space, as along a chain.

    Args:
        label:
            The label of the spin or of the spins.

        psi:
            The state in the Hilbert space: `'up'`, `'down'`, a basis index, or a vector, or one state per spin.

        dimension:
            The dimension of the Hilbert space, 2 for a spin one half by default.

        operators:
            The matrix of every local operator by name and whether it is Hermitian, such as `{'z': (matrix, True)}`,
            by default the spin components `x`, `y`, `z` and the ladder operators `plus` and `minus` of a spin one
            half.

        basis:
            The index of every basis state by label, such as `{'up': 0, 'down': 1}`, `up` and `down` by default.

        display:
            The operator whose expectation visuals show for a group, or `None` for the probabilities of the basis
            states, `'z'` by default.

        space:
            The lattice of the spins, or `None` for one spin.
    """

    _visual = ('expectations', {})

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = SPIN_HALF['dimension'],
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = SPIN_HALF['operators'],
        basis: Mapping[str, int] | None = SPIN_HALF['basis'],
        display: str | None = SPIN_HALF['display'],
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


class DephasingInteraction(Interaction):
    """Dephasing of every spin of a chain.

    The dissipator has the collapse operator `S^z_i` at the rate `gamma`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the spin chain.

        gamma:
            The dephasing rate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set one dissipator per spin.

        Args:
            context:
                The namespace of the spins of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        jumps = {
            f'dephase_{index}': {'frequency': context.get_value('gamma'), 'change': local_operator(member.psi, 'z')}
            for index, member in enumerate(context.get_value(self.target))
        }
        self.laws_ = [DynamicLaw(jumps=jumps)]


class XXZExchangeInteraction(Interaction):
    """Exchange between neighbouring spins.

    The exchange is `J (S^x_i S^x_j + S^y_i S^y_j + Δ S^z_i S^z_j)` on every pair of neighbours of the space of the
    spins.

    Args:
        label:
            The label of the interaction.

        group:
            The label of the group the laws read at the positions of a cell.

        J:
            The exchange coupling, antiferromagnetic when positive.

        delta:
            The anisotropy `Δ`, 1 for the isotropic chain and 0 for the XX chain.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        J: float = 1.0,
        delta: float = 1.0,
        space: CellSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.J = J
        self.delta = delta

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the exchange Hamiltonian of one pair of neighbours.

        Args:
            context:
                The namespace of the pair, with `source` and `target`, the time `t`, and the constants.
        """
        super()._prepare(context)
        first, second = context.get_value(f'{self.group}.psi', at='source'), context.get_value(
            f'{self.group}.psi',
            at='target',
        )
        exchange = (
            local_operator(first, 'x') * local_operator(second, 'x')
            + local_operator(first, 'y') * local_operator(second, 'y')
            + context.get_value('delta') * local_operator(first, 'z') * local_operator(second, 'z')
        )
        self.laws_ = [DynamicLaw(rate=context.get_value('J') * exchange)]


class ZeemanFieldInteraction(Interaction):
    """Uniform field `-h Σ S^z_i` on the spins of a chain.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the spin chain.

        h:
            The field.
    """

    def __init__(self, label: str, *, target: Role, h: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.h = h

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the Hamiltonian of the field.

        Args:
            context:
                The namespace of the spins of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                rate=-context.get_value('h')
                * sum(local_operator(member.psi, 'z') for member in context.get_value(self.target)),
            ),
        ]


def local_magnetization(member: SimpleNamespace) -> Expression:
    """Return the `z` component of one spin.

    Args:
        member:
            The namespace of one spin.

    Returns:
        operator:
            The local magnetisation.
    """
    return local_operator(member.psi, 'z')


def total_magnetization(s: SimpleNamespace) -> Expression:
    """Return the sum of the `z` components of the spins of the chain.

    Args:
        s:
            The namespace of the system.

    Returns:
        operator:
            The total magnetisation.
    """
    return sum(local_operator(member.psi, 'z') for member in s.chain)


def _get_sites(values: object) -> object:
    """Return the values of every site, without reducing them."""
    return values


class QuantumHeisenbergSystem(BaseSystem):
    """A chain of spins one half with the XXZ Hamiltonian.

    The chain has a field and optional dephasing.

    The Hamiltonian is `J Σ (S^x_i S^x_j + S^y_i S^y_j + Δ S^z_i S^z_j) - h Σ S^z_i` over neighbouring pairs, with `ħ =
    1`. A dephasing rate `gamma > 0` adds the dissipator `S^z_i` on every site, so the state is a density matrix that
    loses its coherence. One flipped spin in a ferromagnetic background spreads as a magnon, whose probability at
    distance `d` is `J_d(J t)²` in the XX chain, a light cone in the space-time image of `S^z`. The total magnetisation
    is conserved. The system has the observables `sz` of every site, `magnetization`, and the energy.

    Args:
        n_sites:
            The number of spins.

        J:
            The exchange coupling, antiferromagnetic when positive.

        delta:
            The anisotropy `Δ`.

        h:
            The field.

        gamma:
            The dephasing rate.

        boundary:
            `'periodic'` for a ring, or `'open'` for a chain with two ends.

        initial:
            `'flip'` for one flipped spin at site `n_sites // 2`, `'neel'` for alternating spins, `'domain_wall'` for
            the left half up and the right half down, or `'ground'` for the ground state, which the tuned run settings
            start from as the start value `{'<label>.state': 'ground'}`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The boundary or the initial state is unknown.

    References:
        - Heisenberg 1928
        - Mihailović et al. 2023
    """

    _topics = ('quantum', 'spins', 'lattice', 'magnetism', 'open system')
    _extras = ('physics-quantum',)

    def __init__(
        self,
        *,
        n_sites: int = 12,
        J: float = 1.0,
        delta: float = 1.0,
        h: float = 0.0,
        gamma: float = 0.0,
        boundary: str = 'periodic',
        initial: str = 'flip',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('sz', local_magnetization, group='chain', kind=_get_sites),
            Observable('magnetization', total_magnetization),
        ),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_sites = n_sites
        self.J = J
        self.delta = delta
        self.h = h
        self.gamma = gamma
        self.boundary = boundary
        self.initial = initial

    @staticmethod
    def _get_initial_labels(n_sites: int, initial: str) -> list[str]:
        """Return the basis label of every spin of a product initial state."""
        if initial == 'neel':
            return ['up' if site % 2 == 0 else 'down' for site in range(n_sites)]
        if initial == 'flip':
            return ['down' if site == n_sites // 2 else 'up' for site in range(n_sites)]
        return ['up' if site < n_sites // 2 else 'down' for site in range(n_sites)]

    def _check(self) -> None:
        """Raise an error for a model constant the system cannot take.

        Raises:
            ValidationError:
                The boundary or the initial state is unknown.
        """
        super()._check()
        owner = self._get_owner()
        if self.boundary not in BOUNDARIES:
            error_msg = f'The boundary of {owner} is {self.boundary!r}. Use one of {", ".join(BOUNDARIES)}.'
            raise ValidationError(error_msg)
        if self.initial not in INITIAL_STATES:
            error_msg = f'The initial of {owner} is {self.initial!r}. Use one of {", ".join(INITIAL_STATES)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the chain of spins with the exchange, the field, and the dephasing."""
        space = LatticeSpace(self.n_sites, boundary=BOUNDARIES[self.boundary])
        labels = self._get_initial_labels(self.n_sites, self.initial)
        chain = SpinElement('chain', psi=labels, space=space)
        interactions: list[BaseInteraction] = [
            XXZExchangeInteraction('exchange', group='chain', J=self.J, delta=self.delta),
            ZeemanFieldInteraction('field', target='chain', h=self.h),
        ]
        if self.gamma > 0:
            interactions.append(DephasingInteraction('dephasing', target='chain', gamma=self.gamma))
        return System(self.label, components=[chain, *interactions])

    def _prepare(self, context: None = None) -> None:
        """Prepare the chain and start it from its ground state when `initial` is `'ground'`.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        if self.initial == 'ground':
            self.initial_state_ = {f'{self.label}.state': 'ground'}


SYSTEM = 'quantum_heisenberg'

system = QuantumHeisenbergSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system.prepare().simulate(horizon=np.arange(161) * 0.05, observers=[observer])

# %%
# Magnon and ground-state energy
# ------------------------------
# In the XX chain, `Δ = 0`, one flipped spin is a free particle that hops with amplitude `J / 2`, so its probability
# at distance `d` is `J_d(J t)²`, with Bessel functions of the first kind. The left panel compares the probability
# `1/2 - <S^z>` at three distances with this law. The right panel shows the ground-state energy per site of
# antiferromagnetic rings from exact diagonalisation in the sector of zero magnetisation. It approaches the Bethe
# ansatz value `1/4 - ln 2` of the infinite chain as the ring grows.

magnon = QuantumHeisenbergSystem(delta=0.0).prepare().simulate(horizon=np.arange(81) * 0.05)


sizes = np.arange(4, 15, 2)
sector = (total_magnetization, 0.0)
energies = [
    operator_measures(QuantumHeisenbergSystem(n_sites=int(n)).prepare().system_, n_states=1, sector=sector).energies[0]
    / n
    for n in sizes
]
fig, (spread, ground) = plt.subplots(1, 2, figsize=(10, 4))
for distance in (0, 1, 3):
    spread.plot(magnon.times, 0.5 - magnon.get_values('sz')[:, 6 + distance], label=f'd = {distance}')
    spread.plot(magnon.times, jv(distance, magnon.times) ** 2, color='black', linestyle=':', linewidth=1)
spread.set_xlabel('time')
spread.set_ylabel('probability of the flip')
spread.set_title('Magnon of the XX ring against J_d(t)²')
spread.legend()
ground.plot(sizes, energies, 'o-', label='exact diagonalisation')
ground.axhline(0.25 - np.log(2), color='black', linestyle='--', label='1/4 - ln 2')
ground.set_xlabel('number of sites')
ground.set_ylabel('ground-state energy per site')
ground.set_title('Antiferromagnetic rings approach the Bethe ansatz')
ground.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The ring of four spins has the ground energy -2, one flipped
# spin of the XX ring spreads as Bessel functions, dephasing destroys coherence, and the ground state is stationary.
# The shared quantum code works too: the qubit and the mode are subsystems that the library's `OperatorCompiler`
# compiles with their generators and dissipators, under `LindbladSolver` by default, and the operator measures give
# spectra in sectors, ground states, purity, and the entanglement of a singlet.


class _SpinsElement(SubsystemElement):
    """Spins one half, one per member."""

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = SPIN_HALF['dimension'],
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = SPIN_HALF['operators'],
        basis: Mapping[str, int] | None = SPIN_HALF['basis'],
        display: str | None = SPIN_HALF['display'],
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


class _DriveInteraction(Interaction):
    """Field along x and decay of a qubit."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context):
        """Set the field and the decay."""
        super()._prepare(context)
        psi = context.get_value(f'{self.target}.psi')
        decay = {'frequency': 0.25, 'change': local_operator(psi, 'minus')}
        self.laws_ = [DynamicLaw(rate=local_operator(psi, 'x'), jumps={'decay': decay})]


class _ClassicalInteraction(Interaction):
    """Classical rate law on a qubit."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context):
        """Set the classical rate law."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=symbol('x'), rate=1)]


def _qubit(*interactions):
    """Return a qubit under some interactions."""
    return System(components=[QubitElement('q'), *list(interactions)])


check_system(QuantumHeisenbergSystem())
halves = np.arange(21) * 0.1

# The Heisenberg chain.
ring = QuantumHeisenbergSystem(n_sites=4, J=1.0, delta=1.0, h=0.0).prepare().system_
assert abs(operator_measures(ring, n_states=1).energies[0] + 2.0) <= 1e-12
run = QuantumHeisenbergSystem(delta=0.0).prepare().simulate(horizon=halves)
sz = run.get_values('sz')
for distance in range(-5, 6):
    assert np.allclose(0.5 - sz[:, 6 + distance], jv(abs(distance), run.times) ** 2, atol=1e-5)
assert np.ptp(run.get_values('magnetization')) < 1e-8
run = QuantumHeisenbergSystem().prepare().simulate(horizon=halves)
assert len(run.times) == 21
assert run.get_values('system.state').shape == (21, 4096)
assert np.iscomplexobj(run.get_values('system.state'))
assert run.get_values('sz').shape == (21, 12)
run = QuantumHeisenbergSystem(n_sites=6, initial='neel', gamma=0.1).prepare().simulate(horizon=np.arange(21) * 0.2)
purity = operator_measures(run, kind='purity').purity
assert np.all(np.diff(purity) <= 1e-10)
assert purity[-1] < 1
assert np.ptp(run.get_values('magnetization')) < 1e-8
run = QuantumHeisenbergSystem(n_sites=4, initial='ground').prepare().simulate(horizon=np.array([0.0, 0.5, 1.0]))
assert np.ptp(run.get_values('magnetization')) < 1e-8
assert abs(run.get_values('magnetization')[0]) <= 1e-8
for values, message in [({'boundary': 'twisted'}, 'boundary'), ({'initial': 'x'}, 'x')]:
    with expect_error(ValidationError, message):
        QuantumHeisenbergSystem(**values).prepare()
wall = QuantumHeisenbergSystem(initial='domain_wall', boundary='open')
problem = OperatorCompiler().prepare(wall.prepare().system_).apply().problem_
first = RerunObserver(blueprint='default').prepare(problem).blueprint_.root_container.contents[0]
assert isinstance(first, rrb.Container | rrb.Spatial2DView)


def _check_light_cone():
    """Check that the chain streams its frames to a recording."""
    with tempfile.TemporaryDirectory() as folder:
        recorder = RerunObserver('light_cone', save_path=Path(folder) / 'run.rrd')
        wall.simulate(observers=[recorder], horizon=np.arange(5) * 0.5)
        assert recorder.logged_frames_ == 5


_check_light_cone()
assert repr(ExpectationVisual()) == 'ExpectationVisual()'
assert _get_spin_space(1)['dimension'] == 3
assert SpinElement('s', **_get_spin_space(1)).dimension == 3
with expect_error(ValidationError, 'multiple of one half'):
    _get_spin_space(0.3)

# The subsystems and the operator compiler.
qubit = QubitElement('q')
assert isinstance(qubit, SubsystemElement)
assert isinstance(qubit._get_compiler(), OperatorCompiler)
assert isinstance(qubit, HilbertSpaceProtocol)
qubit = QubitElement('q', **QUBIT)
assert qubit.get_params()['dimension'] == 2
assert list(qubit._get_hints()) == ['psi']
cavity = System(components=[ModeElement('cavity', psi=1, **mode_space(3))])
assert OperatorCompiler().prepare(cavity).apply().problem_.dimensions == (4,)
problem = OperatorCompiler().prepare(_qubit(_DriveInteraction('drive', target='q'))).apply().problem_
assert np.allclose(problem.get_generator_at(0.0, problem.initial_constants).toarray(), [[0, 1], [1, 0]])
assert len(problem.dissipators) == 1
assert not problem.pure
assert isinstance(_qubit().prepare().solver_, LindbladSolver)
assert isinstance(_qubit().set_params(solver=UnitarySolver()).prepare().solver_, UnitarySolver)
with expect_error(IncompatibleLawsError, 'with `rate`, which OperatorCompiler cannot compile'):
    OperatorCompiler().prepare(_qubit(_ClassicalInteraction('classical', target='q'))).apply()
run = _qubit(_DriveInteraction('drive', target='q')).prepare().simulate(horizon=np.arange(2.0))
assert run.get_values('purity')[-1] < 1

# The operator measures.
four = QuantumHeisenbergSystem(n_sites=4).prepare().system_
assert abs(operator_measures(four, kind='spectrum', n_states=1).energies[0] + 2.0) <= 1e-12
ferro = operator_measures(four, kind='spectrum', n_states=1, constants={'exchange.J': -1.0})
assert math.isclose(ferro.energies[0], -1.0, rel_tol=1e-6)
sector = operator_measures(four, kind='spectrum', n_states=1, sector=(total_magnetization, 2.0))
assert math.isclose(sector.energies[0], 1.0, rel_tol=1e-6)
twelve = QuantumHeisenbergSystem(n_sites=12).prepare().system_
large = operator_measures(twelve, kind='spectrum', n_states=1, sector=(total_magnetization, 0.0))
assert abs(large.energies[0] / 12 - (0.25 - np.log(2))) <= 0.02
classical = System(components=[Element('rabbits', constants={'x': 10.0})])
with expect_error(ParamError):
    operator_measures(four, kind='spectrum', constants={'exchange.K': 1.0})
with expect_error(AnalysisError, 'eigenvalue'):
    operator_measures(four, kind='spectrum', sector=(total_magnetization, 7.0))
with expect_error(AnalysisError, 'Give a pair'):
    operator_measures(four, kind='spectrum', sector=(total_magnetization,))
with expect_error(AnalysisError, 'Give a pair'):
    operator_measures(four, kind='spectrum', sector=(2.0, total_magnetization))
with expect_error(ValidationError, 'no operator element'):
    operator_measures(classical, kind='spectrum')
ground_system = QuantumHeisenbergSystem(n_sites=6, initial='ground').prepare()
ground = operator_measures(ground_system.system_, kind='ground-state')
assert ground.state.shape == (64,)
assert ground_system.initial_state_ == {'system.state': 'ground'}
run = ground_system.simulate(horizon=np.arange(7) * 0.5)
assert np.ptp(run.get_values('energy')) < 1e-8
assert np.ptp(run.get_values('sz'), axis=0).max() < 1e-8
assert math.isclose(run.get_values('energy')[0], ground.energy, rel_tol=1e-6)
singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
pair = System(components=[_SpinsElement('pair', n_members=2)]).prepare()
run = pair.prepare({'system.state': singlet}).simulate(horizon=np.arange(2.0))
assert np.allclose(operator_measures(run, kind='entanglement', subsystems=['pair[0]']).entropy, np.log(2), atol=1e-12)
assert np.allclose(operator_measures(run, kind='entanglement', subsystems=['pair']).entropy, 0, atol=1e-10)
with expect_error(AnalysisError, 'not a subsystem'):
    operator_measures(run, kind='entanglement', subsystems=['other'])
closed = QuantumHeisenbergSystem(n_sites=4).prepare().simulate(horizon=np.array([0.0, 0.5, 1.0]))
assert np.allclose(operator_measures(closed, kind='purity').purity, 1)
opened = QuantumHeisenbergSystem(n_sites=4, gamma=0.5).prepare().simulate(horizon=np.arange(5) * 0.5)
assert np.all(np.diff(operator_measures(opened, kind='purity').purity) <= 1e-10)
assert operator_measures(opened, kind='purity').purity[-1] < 1
rabbits = classical.prepare().simulate(horizon=np.arange(2.0))
with expect_error(AnalysisError, 'not the trajectory'):
    operator_measures(rabbits, kind='purity')
with expect_error(AnalysisError, 'does not read n_states'):
    operator_measures(QuantumHeisenbergSystem(n_sites=2).prepare().system_, kind='purity', n_states=2)
