"""Test the `LammpsSolver` class."""

import dataclasses
import importlib
import os
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, arcsinh, exp, oo, sqrt, vector
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine._utils import symbol
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver, ExternalSolver, LammpsSolver, SymplecticSolver
from skcomplex.errors import BackendError, SolverError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Array, PerMember, Role, Step

from ...conftest import BodyElement, _horizon, _ideal_gas, _lotka_volterra

CUTOFF = 2.5

pytestmark = pytest.mark.extra('physics-particles')


def _inertia(mass: float | list[float] = 1.0) -> Interaction:
    """Return the masses `mass` of the members of the gas, which every force on it divides by."""
    return Interaction(
        'inertia',
        constants={'mass': PerMember('gas', mass)},
        laws=lambda s: [],
    )


def _trap_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the pull `-k (x - center)` of a harmonic trap centred at `(6, 6)` on the gas."""
    x = s.get_value('gas.x')
    return [
        DynamicLaw(
            target=x.diff(s.get_value('time'), 2),
            rate=-s.get_value('k') * (x - vector(SR, [6.0, 6.0])) / s.get_value('inertia').mass,
        ),
    ]


def _push_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the constant force `(0.5, -0.2)` on the gas."""
    return [
        DynamicLaw(
            target=s.get_value('gas.x').diff(s.get_value('time'), 2),
            rate=vector(SR, [0.5, -0.2]) / s.get_value('inertia').mass,
        ),
    ]


class DampingInteraction(Interaction):
    """Linear drag `-gamma x'` on the velocity of the target."""

    def __init__(self, label: str, *, target: Role, gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drag divided by the mass of the target."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(context.get_value('time'), 2),
                rate=-context.get_value('gamma')
                * x.diff(context.get_value('time'))
                / context.get_value('inertia').mass,
            ),
        ]


class LangevinThermostatInteraction(Interaction):
    """Langevin thermostat, a drag and a random force that hold the target at the temperature `temperature`."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        temperature: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.temperature = temperature
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drag `-gamma x'` and the noise `sqrt(2 gamma temperature)`, divided by the mass of the target."""
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, m = s.get_value(f'{self.target}.x'), s.get_value('inertia').mass
        self.laws_ = [
            DynamicLaw(target=x.diff(t, 2), rate=-x.diff(t) / (1 / s.get_value('gamma')) / m),
            DynamicLaw(target=x.diff(t, 2), noise=sqrt(2 * s.get_value('gamma') * s.get_value('temperature')) / m),
        ]


def _langevin(
    name: str,
    group: str,
    value: Callable[[str], Array],
    mass: Callable[[], float],
    seed: Callable[[], int],
    **kwargs: object,
) -> str:
    """Return the `fix langevin` command of a Langevin thermostat."""
    temperature, gamma = float(value('temperature')[0]), float(value('gamma')[0])
    return f'fix {name} {group} langevin {temperature} {temperature} {mass() / gamma} {seed()}'


def _distance(s, first='gas', second='gas'):
    """Return the distance between the two members of a pair, of the groups `first` and `second`."""
    separation = s.get_value(f'{first}.x', at='first') - s.get_value(f'{second}.x', at='second')
    return sqrt(separation.dot_product(separation))


class LennardJonesInteraction(Interaction):
    """Lennard-Jones pair energy, which LAMMPS runs as a Lepton pair style."""

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        cutoff: float = 1.0,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 1.0,
        sigma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, space=Neighborhood('radius', {'radius': cutoff}))
        self.first = first
        self.second = second
        self.cutoff = cutoff
        self.epsilon = epsilon
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the energy `4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)` of a pair."""
        super()._prepare(context)
        s = context
        r = _distance(s, self.first, self.second)
        epsilon, sigma = s.get_value('epsilon'), s.get_value('sigma')
        self.laws_ = [StaticLaw(objective=4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6))]


def _exponential(eps=1.0, sigma=0.5):
    """Return the laws of the exponential repulsion `eps * exp(-r / sigma)` of a pair."""
    return lambda s: [StaticLaw(objective=eps * exp(-_distance(s) / sigma))]


def _stepwise(contact=1.3):
    """Return the laws of a harmonic repulsion within a contact distance, an energy with a branch."""

    def laws(s):
        r = _distance(s)
        return [StaticLaw(objective=where(r < contact, (contact - r) ** 2, 0))]

    return laws


def _hyperbolic(s):
    """Return the laws of the energy `arcsinh(r)`, which has no Lepton form."""
    return [StaticLaw(objective=arcsinh(_distance(s)))]


def _lattice(n, spacing=1.2, offset=0.6):
    """Return the positions of a square lattice of `x` points."""
    side = int(np.ceil(np.sqrt(n)))
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[:n]
    return grid * spacing + offset


def _lennard_jones_gas(n=100, interactions=(), space=None):
    """Return a Lennard-Jones gas on a lattice with random velocities, in an open plane or a given space."""
    velocities = np.random.default_rng(0).normal(0, 0.5, (n, 2))
    return System(
        components=[
            BodyElement('gas', x=_lattice(n), n_members=n, states={"x'": velocities}),
            _inertia(),
            LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF),
            *interactions,
        ],
        space=space or ContinuousSpace(n_dim=2),
    )


def _run(system, solver, until, dt=0.05):
    """Return the trajectory of a run."""
    return system.set_params(solver=solver).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def test_lammps_starts_mpi_without_infiniband_by_default():
    """Test that the solver keeps MPI off the InfiniBand devices, which kill it on some machines."""
    assert os.environ['UCX_TLS']
    assert os.environ['FI_PROVIDER']


def test_lammps_loads():
    """Test that LAMMPS starts without a missing library after installation."""
    assert importlib.import_module('lammps').lammps(cmdargs=['-screen', 'none', '-log', 'none']).version() > 0


def test_lammps_trajectory_has_native_names_and_shapes():
    """Test that a LAMMPS run returns the same state names and shapes as a native run."""
    native = _run(_lennard_jones_gas(), SymplecticSolver(dt=0.005), 0.2)
    external = _run(_lennard_jones_gas(), LammpsSolver(dt=0.005), 0.2)
    for name in ('gas.x', "gas.x'"):
        assert external.get_values(name).shape == native.get_values(name).shape


def test_lammps_rejects_population_system():
    """Test that a Lotka-Volterra system names the backend and every unsupported item."""
    system = _lotka_volterra(K=100.0, solver=LammpsSolver())
    with pytest.raises(BackendError, match='LAMMPS') as error:
        system.prepare().simulate(horizon=1)
    for name in ('prey', 'predators', 'growth', 'predation', 'death'):
        assert name in str(error.value)


def test_lammps_rejects_pair_energy_without_lepton_form():
    """Test that a pair energy with a function Lepton does not know is reported as unsupported."""
    system = System(
        components=[
            BodyElement('gas', x=_lattice(4), n_members=4),
            Interaction('hyperbolic', space=Neighborhood('radius', {'radius': 1.0}), laws=_hyperbolic),
        ],
        space=ContinuousSpace(n_dim=2),
    )
    with pytest.raises(BackendError, match='arcsinh has no Lepton'):
        system.set_params(solver=LammpsSolver()).prepare().simulate(horizon=0.1)


def test_lammps_rejects_groups_with_different_masses():
    """Test that a group whose members have different masses is reported as unsupported."""
    system = System(
        components=[
            BodyElement('gas', x=_lattice(2), n_members=2),
            _inertia(mass=[1.0, 2.0]),
            LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF),
        ],
        space=ContinuousSpace(n_dim=2),
    )
    with pytest.raises(BackendError, match='different masses'):
        system.set_params(solver=LammpsSolver()).prepare().simulate(horizon=0.1)


def test_lammps_custom_pair_energy_matches_native_forces():
    """Test that a Lepton pair energy gives the native velocity change within 1e-8 relative error."""
    system = System(
        components=[
            BodyElement(
                'gas',
                x=_lattice(100) + np.random.default_rng(1).normal(0, 0.05, (100, 2)),
                n_members=100,
            ),
            Interaction(
                'exp',
                space=Neighborhood('radius', {'radius': CUTOFF}),
                laws=_exponential(eps=2.0),
            ),
        ],
        space=ContinuousSpace(n_dim=2),
    )
    native = _run(system, SymplecticSolver(dt=1e-4), 1e-4, dt=1e-4).get_values("gas.x'")[-1]
    external = _run(system, LammpsSolver(dt=1e-4), 1e-4, dt=1e-4).get_values("gas.x'")[-1]
    assert np.allclose(external, native, rtol=1e-8, atol=1e-8 * np.abs(native).max())


def test_lammps_conditional_pair_energy_matches_native_forces():
    """Test that a pair energy with a condition on the distance gives the native velocity change in LAMMPS."""
    system = System(
        components=[
            BodyElement(
                'gas',
                x=_lattice(100) + np.random.default_rng(1).normal(0, 0.1, (100, 2)),
                n_members=100,
            ),
            Interaction('contact', space=Neighborhood('radius', {'radius': CUTOFF}), laws=_stepwise()),
        ],
        space=ContinuousSpace(n_dim=2),
    )
    native = _run(system, SymplecticSolver(dt=1e-4), 1e-4, dt=1e-4).get_values("gas.x'")[-1]
    external = _run(system, LammpsSolver(dt=1e-4), 1e-4, dt=1e-4).get_values("gas.x'")[-1]
    assert np.abs(native).max() > 0
    assert np.allclose(external, native, rtol=1e-10, atol=1e-10 * np.abs(native).max())


def test_lammps_short_run_matches_native():
    """Test that 100 Lennard-Jones atoms agree with the native velocity Verlet run within 1e-6 after 0.1."""
    native = _run(_lennard_jones_gas(), SymplecticSolver(dt=0.005), 0.1).get_values('gas.x')
    external = _run(_lennard_jones_gas(), LammpsSolver(dt=0.005), 0.1).get_values('gas.x')
    assert np.allclose(external, native, atol=1e-6)


def test_lammps_periodic_box_matches_native():
    """Test that a periodic Lennard-Jones gas agrees with the native run and stays in the box."""
    size = 12.0
    system = _lennard_jones_gas(space=ContinuousSpace(extent=(size, size), boundary='periodic'))
    native = _run(system, SymplecticSolver(dt=0.002), 0.2).get_values('gas.x')
    external = _run(system, LammpsSolver(dt=0.002), 0.2).get_values('gas.x')
    assert np.allclose(external, native, atol=1e-6)
    assert np.all((external >= 0) & (external < size))


def test_lammps_walls_confine_atoms_on_their_own():
    """Test that LAMMPS walls keep atoms inside a reflecting box without the framework's boundary step."""
    problem = (
        PassCompiler()
        .prepare(_ideal_gas(n_molecules=500, kT=4.0, size=10.0, random_state=0).prepare().system_)
        .apply()
        .problem_
    )
    backend = LammpsSolver(dt=0.01)
    backend.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    state = problem.initial_state
    for step in range(20):
        state = backend.apply(Step(step * 0.5, state, problem.initial_constants, (step + 1) * 0.5)).state_
        positions = problem.states.read(state, 'gas.x')
        assert np.all((positions >= 0) & (positions <= 10))


@pytest.mark.parametrize(
    'interaction',
    [
        Interaction('trap', constants={'k': 2.0}, laws=_trap_laws),
        Interaction('push', laws=_push_laws),
        DampingInteraction('air', target='gas', gamma=0.3),
    ],
    ids=['external', 'addforce', 'viscous'],
)
def test_lammps_forces_match_native(interaction):
    """Test that external forces, constant forces, and drag agree with the native run."""
    system = _lennard_jones_gas(interactions=[interaction])
    native = _run(system, SymplecticSolver(dt=0.005), 0.2).get_values('gas.x')
    external = _run(system, LammpsSolver(dt=0.005), 0.2).get_values('gas.x')
    assert np.allclose(external, native, atol=1e-6)


def test_lammps_thermostat_temperature_changes_live():
    """Test that raising the thermostat temperature during a LAMMPS run heats the gas towards it."""
    gas = _ideal_gas(n_molecules=1000, kT=1.0, size=30.0, random_state=0).prepare().system_
    system = System(
        components=[
            *gas._get_elements(),
            *gas._get_interactions(),
            LangevinThermostatInteraction('bath', target='gas', temperature=1.0, gamma=2.0),
        ],
        space=gas.space,
        solver=LammpsSolver(dt=0.01, fixes={LangevinThermostatInteraction: _langevin}),
        random_state=0,
    )
    trajectory = system.prepare().simulate(
        _horizon(20, 0.5),
        data={'bath.temperature': (np.array([0.0, 10.0]), np.array([1.0, 3.0]))},
    )
    temperature = (trajectory.get_values("gas.x'") ** 2).sum(axis=2).mean(axis=1) / 2
    changed = int(np.argmax(trajectory.get_values('bath.temperature') == 3.0))
    assert temperature[:changed].mean() == pytest.approx(1.0, rel=0.1)
    assert temperature[-10:].mean() == pytest.approx(3.0, rel=0.1)


def test_lammps_calls_a_fix_with_keyword_arguments():
    """Test that the function of a fix is called with the name, group, value, mass, and seed as keyword arguments."""
    calls = []

    def command(**kwargs):
        calls.append(kwargs)
        return f'fix {kwargs["name"]} {kwargs["group"]} viscous {float(kwargs["value"]("gamma")[0])}'

    system = _lennard_jones_gas(interactions=[DampingInteraction('air', target='gas', gamma=0.3)])
    native = _run(system, SymplecticSolver(dt=0.005), 0.2).get_values('gas.x')
    external = _run(system, LammpsSolver(dt=0.005, fixes={DampingInteraction: command}), 0.2).get_values('gas.x')
    assert np.allclose(external, native, atol=1e-6)
    assert set(calls[0]) == {'name', 'group', 'value', 'mass', 'seed'}
    assert calls[0]['mass']() > 0
    assert isinstance(calls[0]['seed'](), int)


@pytest.mark.benchmark
def test_lammps_runs_10000_atoms_in_real_time():
    """Test that 10000 Lennard-Jones atoms keep a real-time clock within 0.2 seconds on LAMMPS."""
    n = 10_000
    system = System(
        components=[
            BodyElement(
                'gas',
                x=_lattice(n),
                n_members=n,
                states={"x'": np.random.default_rng(0).normal(0, 1, (n, 2))},
            ),
            LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF),
        ],
        space=ContinuousSpace(extent=(121.0, 121.0), boundary='reflecting'),
    )
    problem = PassCompiler().prepare(system).apply().problem_
    solver = LammpsSolver(dt=0.005).prepare(dataclasses.replace(problem, until=5.0))
    state, lags = solver.initial_state_, []
    start = time.perf_counter()
    for frame in range(100):
        step = Step(frame * 0.05, state, problem.initial_constants, (frame + 1) * 0.05)
        state = solver.apply(step, final=frame == 99).state_
        lags.append(time.perf_counter() - start - (frame + 1) * 0.05)
    assert max(lags) <= 0.2


def test_lammps_solver_is_an_external_solver():
    """Test that the LAMMPS solver derives from the external solver and the solver base."""
    assert issubclass(LammpsSolver, ExternalSolver)
    assert issubclass(LammpsSolver, BaseSolver)


def test_lammps_final_run_closes_the_instance():
    """Test that the last frame of a run closes the LAMMPS instance, which runs again only once refitted."""
    problem = PassCompiler().prepare(_lennard_jones_gas()).apply().problem_
    solver = LammpsSolver(dt=0.005).prepare(dataclasses.replace(problem, until=0.1))
    step = Step(0.0, problem.initial_state, problem.initial_constants, 0.1)
    state = solver.apply(step, final=True).state_
    assert solver.released_
    with pytest.raises(SolverError, match='closed its LAMMPS instance'):
        solver.apply(Step(0.1, state, problem.initial_constants, 0.2))
    solver = solver.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    assert not solver.released_


def test_lammps_solver_get_lepton_expression():
    """Test `LammpsSolver._get_lepton_expression` on a small case."""
    x = symbol('x')
    assert LammpsSolver._get_lepton_expression(4 * (x**-12 - x**-6), x) == '4/r^12 - 4/r^6'


class CrowdsLennardJonesInteraction(Interaction):
    """Lennard-Jones force between every pair of members of two crowds closer than the cutoff."""

    def __init__(self, label: str, *, first: Role, second: Role, epsilon: float = 1.0, sigma: float = 1.0) -> None:
        super().__init__(label, space=Neighborhood('radius', {'radius': CUTOFF}))
        self.first = first
        self.second = second
        self.epsilon = epsilon
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forces `-U'(r)` of `4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)` on both members."""
        super()._prepare(context)
        s = context
        separation = s.get_value(f'{self.first}.x', at='first') - s.get_value(f'{self.second}.x', at='second')
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        epsilon, sigma = s.get_value('epsilon'), s.get_value('sigma')
        energy = 4 * epsilon * ((sigma / distance) ** 12 - (sigma / distance) ** 6)
        force = -energy.diff(distance).subs({distance: r}) * separation / r
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.first}.x', at='first', order=2), rate=force),
            DynamicLaw(target=s.get_value(f'{self.second}.x', at='second', order=2), rate=-force),
        ]


def _lennard_jones_coefficients(value):
    """Return the coefficients of `lj/cut`."""
    return f'{float(value("epsilon")[0])} {float(value("sigma")[0])}'


def _crowds(solver):
    """Return the positions of two crowds of four atoms that a Lennard-Jones force within the cutoff couples."""
    space = ContinuousSpace(n_dim=2)
    left = Element(
        'left',
        states={'x': _lattice(4, spacing=2.4), "x'": np.zeros((4, 2))},
        constants={'n_members': 4},
        space=space,
    )
    right = Element(
        'right',
        states={'x': _lattice(4, spacing=2.4) + 1.2, "x'": np.zeros((4, 2))},
        constants={'n_members': 4},
        space=space,
    )
    forces = CrowdsLennardJonesInteraction('lj', first='left', second='right')
    system = System(components=[left, right, forces], space=space, solver=solver)
    return system.prepare().simulate(horizon=_horizon(0.1, 0.05)).get_values('right.x')


def test_lammps_runs_a_pair_force_within_a_radius_as_its_native_pair_style():
    """Test that a force on the pairs of two crowds within a radius runs as `lj/cut` and agrees with the native run."""
    pairs = {CrowdsLennardJonesInteraction: ('lj/cut', _lennard_jones_coefficients)}
    native = _crowds(SymplecticSolver(dt=0.005))
    external = _crowds(LammpsSolver(dt=0.005, pairs=pairs))
    assert np.abs(native[-1] - native[0]).max() > 1e-4
    assert np.allclose(external, native, atol=1e-6)


def test_lammps_runs_a_pair_energy_as_a_lepton_pair_style():
    """Test that the energy of the pairs of a gas becomes a Lepton pair style of the distance."""
    problem = PassCompiler().prepare(_lennard_jones_gas()).apply().problem_
    solver = LammpsSolver(dt=0.005).prepare(problem)
    commands = solver._get_pair_commands(problem, problem.initial_constants)
    assert f'pair_coeff 1 1 lepton "4.0/r^12 - 4.0/r^6" {CUTOFF}' in commands
