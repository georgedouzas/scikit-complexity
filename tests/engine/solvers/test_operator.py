"""Test the solvers of the operator form: `UnitarySolver`, `LindbladSolver`, and `JumpTrajectoriesSolver`."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import local_operator
from skcomplex.components.spaces import CellSpace, LatticeSpace
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver, JumpTrajectoriesSolver, LindbladSolver, UnitarySolver
from skcomplex.errors import SolverError, TagError
from skcomplex.systems import Interaction, System
from skcomplex.types import Observable, Role

from ...conftest import _horizon
from ..conftest import SPIN_HALF, QubitElement, SubsystemElement

OMEGA = 2.0
GAMMA = 0.5


pytestmark = pytest.mark.extra('physics-quantum')


class RabiInteraction(Interaction):
    """Drive of a qubit at the Rabi frequency `omega`."""

    def __init__(self, label: str, *, target: Role, omega: float = OMEGA) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive of the qubit."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                rate=context.get_value('omega') / 2 * local_operator(context.get_value(f'{self.target}.psi'), 'x'),
            ),
        ]


class DecayInteraction(Interaction):
    """Decay of a qubit to its ground state at the rate `gamma`."""

    def __init__(self, label: str, *, target: Role, gamma: float = GAMMA) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the decay of the qubit."""
        super()._prepare(context)
        decay = {
            'frequency': context.get_value('gamma'),
            'change': local_operator(context.get_value(f'{self.target}.psi'), 'minus'),
        }
        self.laws_ = [DynamicLaw(jumps={'decay': decay})]


class DephasingInteraction(Interaction):
    """Drive of a qubit that loses its coherence."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive and the dephasing of the qubit."""
        super()._prepare(context)
        psi = context.get_value(f'{self.target}.psi')
        dephase = {'frequency': 0.3, 'change': local_operator(psi, 'z')}
        self.laws_ = [DynamicLaw(rate=local_operator(psi, 'x'), jumps={'dephase': dephase})]


class XXZInteraction(Interaction):
    """Anisotropic exchange along the bonds of a chain."""

    def __init__(
        self,
        label: str,
        *,
        group: str,
        space: CellSpace | None = None,
        delta: float = 1.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.delta = delta

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the exchange of one bond."""
        super()._prepare(context)
        a, b = context.get_value(f'{self.group}.psi', at='source'), context.get_value(f'{self.group}.psi', at='target')
        self.laws_ = [
            DynamicLaw(
                rate=local_operator(a, 'x') * local_operator(b, 'x')
                + local_operator(a, 'y') * local_operator(b, 'y')
                + context.get_value('delta') * local_operator(a, 'z') * local_operator(b, 'z'),
            ),
        ]


def _qubit(interaction: type[Interaction], solver: BaseSolver | str = 'auto') -> System:
    """Return a qubit under one interaction, prepared with a solver."""
    return System(components=[QubitElement('q'), interaction('law', target='q')], solver=solver).prepare()


def qubit_z(s):
    """Return the `z` operator of the qubit."""
    return local_operator(s.q.psi, 'z')


Z = [Observable('z', qubit_z)]


def total_z(s):
    """Return the total magnetisation of the chain."""
    return sum(local_operator(member.psi, 'z') for member in s.chain)


MAGNETIZATION = [Observable('magnetization', total_z)]


def _chain(n_sites, **values):
    """Return a Heisenberg chain of spins one half from a Néel state."""
    labels = ['up', 'down'] * (n_sites // 2)
    return System(
        components=[
            SubsystemElement('chain', psi=labels, **SPIN_HALF, space=LatticeSpace(n_sites)),
            XXZInteraction('xxz', group='chain', **values),
        ],
    )


def test_unitary_evolution_follows_rabi_oscillations():
    """Test that a driven qubit oscillates as cos(omega t) with a constant norm."""
    trajectory = (
        _qubit(RabiInteraction, UnitarySolver())
        .set_params(observables=Z)
        .prepare()
        .simulate(horizon=np.arange(0.0, np.pi / OMEGA + 0.05 / 2, 0.05))
    )
    assert np.allclose(trajectory.get_values('z'), np.cos(OMEGA * trajectory.times), atol=1e-6)
    assert np.allclose(np.linalg.norm(trajectory.get_values('system.state'), axis=1), 1, atol=1e-8)


def test_unitary_evolution_conserves_magnetization_and_energy():
    """Test that an isotropic chain of 10 spins conserves its magnetisation and energy."""
    system = _chain(10).set_params(solver=UnitarySolver(atol=1e-14, rtol=1e-13)).prepare()
    trajectory = system.set_params(observables=MAGNETIZATION).prepare().simulate(horizon=np.arange(11.0))
    assert np.ptp(trajectory.get_values('magnetization')) < 1e-8
    assert np.ptp(trajectory.get_values('energy')) < 1e-8


def test_unitary_evolution_rejects_open_systems():
    """Test that unitary evolution refuses dissipators."""
    with pytest.raises(SolverError, match='dissipators'):
        _qubit(DecayInteraction, UnitarySolver()).simulate(horizon=1.0)


def test_lindblad_evolution_follows_spontaneous_decay():
    """Test that the excited population decays as exp(-gamma t) with trace 1."""
    trajectory = _qubit(DecayInteraction).set_params(observables=Z).prepare().simulate(horizon=_horizon(4, 0.5))
    assert np.allclose((1 + trajectory.get_values('z')) / 2, np.exp(-GAMMA * trajectory.times), atol=1e-6)
    traces = np.trace(trajectory.get_values('system.state'), axis1=1, axis2=2)
    assert np.allclose(traces, 1, atol=1e-10)


def test_lindblad_evolution_lowers_purity():
    """Test that dephasing lowers the purity from 1 frame after frame."""
    purity = _qubit(DephasingInteraction).simulate(horizon=_horizon(4, 0.2)).get_values('purity')
    assert purity[0] == pytest.approx(1)
    assert np.all(np.diff(purity) <= 1e-10)


def test_jump_trajectories_are_reproducible():
    """Test that two seeded trajectories of a decaying qubit are identical."""
    system = _qubit(DecayInteraction, JumpTrajectoriesSolver())
    system.set_params(random_state=3, observables=Z).prepare()
    runs = [system.simulate(horizon=_horizon(10, 0.5)) for _ in range(2)]
    assert np.array_equal(runs[0].get_values('z'), runs[1].get_values('z'))
    assert set(np.round(runs[0].get_values('z'), 8)) <= {-1.0, 1.0}


def test_jump_trajectories_average_to_the_master_equation():
    """Test that 500 trajectories average to the Lindblad decay within three standard errors."""
    system = _qubit(DecayInteraction, JumpTrajectoriesSolver())
    system.set_params(random_state=np.random.default_rng(0), observables=Z).prepare()
    values = np.array(
        [system.simulate(horizon=_horizon(4, 0.5)).get_values('z') for _ in range(500)],
    )
    excited = (1 + values) / 2
    times = np.arange(9) * 0.5
    errors = excited.std(axis=0) / np.sqrt(len(excited)) + 1e-12
    assert np.all(np.abs(excited.mean(axis=0) - np.exp(-GAMMA * times)) <= 3 * errors + 1e-9)


def test_operator_solvers_follow_constant_updates():
    """Test that a quench of the anisotropy changes the energy after the update."""
    trajectory = (
        _chain(6)
        .set_params(observables=MAGNETIZATION)
        .prepare()
        .simulate(_horizon(2, 0.5), data={'xxz.delta': (np.array([0.0, 1.0]), np.array([1.0, 0.0]))})
    )
    energy = trajectory.get_values('energy')
    assert np.ptp(energy[:2]) < 1e-8
    assert abs(energy[2] - energy[1]) > 0.1
    assert np.ptp(energy[2:]) < 1e-8


def test_operator_solvers_reject_classical_problems():
    """Test that an operator solver refuses a classical problem."""
    with pytest.raises(TagError, match='LindbladSolver'):
        LindbladSolver().prepare(dataclasses.replace(PassCompiler().prepare(System()).apply().problem_, random_state=0))


def test_operator_form_runs_with_the_lindblad_solver_by_default():
    """Test that a system of the operator form runs with `LindbladSolver` when no solver is given."""
    assert isinstance(_qubit(DecayInteraction).solver_, LindbladSolver)
