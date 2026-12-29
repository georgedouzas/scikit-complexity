"""Test the NumPy and Numba backends, compiled callables, kernel caching, and compiled stepper loops."""

import dataclasses
import inspect
from collections import defaultdict
from types import SimpleNamespace
from typing import Annotated

import numba
import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, oo, sqrt
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace, LatticeSpace, Neighborhood
from skcomplex.engine import backends as package
from skcomplex.engine._utils import vector
from skcomplex.engine.backends import (
    BaseBackend,
    JaxBackend,
    NumbaBackend,
    NumpyBackend,
    _numba,
)
from skcomplex.engine.problems._lowered_kernels import LoweredKernels
from skcomplex.engine.solvers import (
    GillespieSolver,
    IterationSolver,
    RungeKuttaSolver,
    SDESolver,
    SymplecticSolver,
)
from skcomplex.enums import FormKind, OrderKind
from skcomplex.errors import BackendWarning, SolverError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Call, Role, Step

from ...conftest import BodyElement, _sir

CUTOFF = 2.5


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x


def _still(label):
    """Return a zero rate of the value `x` of an element, which keeps it a state."""
    return Interaction(
        f'{label}_still',
        laws=lambda s: [DynamicLaw(target=s.get_value(f'{label}.x'), rate=0)],
    )


def _inertia(label):
    """Return a zero acceleration of the positions `x` of a group, which move at their velocities `x'`."""
    return Interaction(
        f'{label}_inertia',
        laws=lambda s: [DynamicLaw(target=s.get_value(f'{label}.x').diff(s.get_value('time'), 2), rate=0)],
    )


def _trap(label):
    """Return the unit harmonic force `-x` on the positions `x` of a group of unit mass."""
    return Interaction(
        f'{label}_trap',
        laws=lambda s: [
            DynamicLaw(target=s.get_value(f'{label}.x').diff(s.get_value('time'), 2), rate=-s.get_value(f'{label}.x')),
        ],
    )


def _ring():
    """Return a periodic ring of cells whose rule copies the value of the left neighbour, a lattice dynamics form."""
    shift = Neighborhood('lattice', {'offsets': ((-1,),)})
    rule = Interaction(
        'rule',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('ring.value'),
                update=lambda left, **kwargs: left,
                update_params={'neighborhood': shift},
            ),
        ],
    )
    ring = Element('ring', states={'value': np.arange(6.0)}, space=LatticeSpace(6))
    return System(components=[ring, rule])


def _problem(system, backend='auto'):
    """Return the problem a system compiles to on a backend."""
    prepared = system.set_params(backend=backend).prepare()
    return prepared.system_._problem if isinstance(prepared, BaseSystem) else prepared._problem


def _run(system, until, solver='auto', backend='auto', random_state=None, *, dt=None):
    """Return the trajectory of a system seeded and run with a solver on a backend, with frames `dt` apart if given."""
    system.set_params(solver=solver, backend=backend, random_state=random_state)
    horizon = until if dt is None else np.arange(round(until / dt) + 1) * dt
    return system.prepare().simulate(horizon)


class LennardJonesInteraction(Interaction):
    """Lennard-Jones pair potential between the members of two roles within the cutoff."""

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


@numba.njit
def _logistic(t, n, r):
    """Return the logistic growth rate of a member."""
    return r * n * (1 - n / 100)


class CompiledGrowthInteraction(Interaction):
    """Logistic growth computed by a Numba-compiled function."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the compiled rate."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x'),
                rate=Call(_logistic, (s.get_value(f'{self.target}.x'), s.get_value('r'))),
            ),
        ]


class PythonGrowthInteraction(Interaction):
    """Logistic growth computed by a plain Python callable of the values."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
    ) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the Python rate."""
        super()._prepare(context)
        s = context
        name = f'{self.target}.x'
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x'),
                rate=lambda t, values: values[name] * (1 - values[name] / 100),
            ),
        ]


class HalvingInteraction(Interaction):
    """Discrete halving of every member."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
    ) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value `n / 2`."""
        super()._prepare(context)
        s = context
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), update=s.get_value(f'{self.target}.x') / 2)]


class VolatilityInteraction(Interaction):
    """Noise proportional to every member."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
    ) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise amplitude."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=0.1 * s.get_value(f'{self.target}.x')),
            DynamicLaw(target=s.get_value(f'{self.target}.x'), noise=0.2 * s.get_value(f'{self.target}.x')),
        ]


class DecayInteraction(Interaction):
    """Jump with a negative propensity, which is invalid."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
    ) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a jump with a negative rate."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': -s.get_value(f'{self.target}.x'),
                        'change': {s.get_value(f'{self.target}.x'): -1},
                    },
                },
            ),
        ]


@pytest.fixture(scope='module')
def numba_backend(tmp_path_factory):
    """Return a Numba backend with a test cache directory."""
    return NumbaBackend(cache_dir=tmp_path_factory.mktemp('kernels'))


def _lennard_jones_gas(n=400, boundary='reflecting'):
    """Return a jittered lattice of Lennard-Jones particles in a box of a boundary."""
    rng = np.random.default_rng(0)
    side = int(np.ceil(np.sqrt(n)))
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[:n] * 1.2 + 0.5
    size = side * 1.2 + 1.0
    gas = BodyElement('gas', x=grid + rng.normal(0, 0.05, (n, 2)), states={"x'": rng.normal(0, 1, (n, 2))}, n_members=n)
    return System(
        components=[gas, LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF)],
        space=ContinuousSpace(extent=(size, size), boundary=boundary),
    )


def _herds(interaction, n=5):
    """Return a group of populations with one interaction."""
    return System(
        components=[Element('herds', states={'x': np.linspace(1.0, 50.0, n)}, constants={'n_members': n}), interaction],
    )


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_backend_runs_the_kernels_of_a_form(backend):
    """Test that a checked and prepared backend returns the functions of the form of the kernels it runs."""
    kernels = LoweredKernels(defaultdict(list), {}, {}, form=FormKind.ODE, size=2)
    lowering = backend().prepare().apply(kernels).functions_
    assert callable(lowering.drift)
    assert np.array_equal(lowering.drift(0.0, np.ones(2), np.zeros(0)), np.zeros(2))


def test_compile_auto_backend_depends_on_group_size():
    """Test that `auto` picks Numba for 1000 members and NumPy for two single elements."""
    large = System(
        components=[BodyElement('gas', x=np.zeros((1000, 2)), n_members=1000), _inertia('gas')],
        space=ContinuousSpace(n_dim=2),
    )
    small = System(
        components=[AmountElement('a', x=1.0), AmountElement('b', x=1.0), _still('a'), _still('b')],
    )
    assert _problem(large).backend == 'numba'
    assert _problem(small).backend == 'numpy'


@pytest.mark.slow
def test_simulation_uses_given_backend(numba_backend):
    """Test that a simulation compiles with the backend it is given."""
    trajectory = _run(_herds(HalvingInteraction('half', target='herds')), 2, backend=numba_backend)
    assert trajectory.problem.backend == 'numba'
    assert np.allclose(trajectory.get_values('herds.x')[-1], np.linspace(1.0, 50.0, 5) / 4)


@pytest.mark.slow
@pytest.mark.parametrize('boundary', ['reflecting', 'periodic'])
def test_backends_agree_on_gas_with_pair_interactions(numba_backend, boundary):
    """Test that drift and boundary agree between backends to 1e-12 relative error."""
    system = _lennard_jones_gas(boundary=boundary)
    reference, compiled = (
        _problem(system, NumpyBackend()),
        _problem(system, numba_backend),
    )
    x, p = reference.initial_state, reference.initial_constants
    for name in ('drift', 'boundary'):
        expected, result = getattr(reference, name)(0.0, x, p), getattr(compiled, name)(0.0, x, p)
        assert np.allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_backends_agree_on_two_groups(numba_backend):
    """Test that pair forces between two groups agree between backends."""
    rng = np.random.default_rng(1)
    system = System(
        components=[
            BodyElement('a', x=rng.uniform(0, 12, (150, 2)), states={"x'": np.zeros((150, 2))}, n_members=150),
            BodyElement('b', x=rng.uniform(3, 15, (100, 2)), states={"x'": np.zeros((100, 2))}, n_members=100),
            LennardJonesInteraction('lj', first='a', second='b', cutoff=CUTOFF),
        ],
        space=ContinuousSpace(n_dim=2),
    )
    reference, compiled = (
        _problem(system, NumpyBackend()),
        _problem(system, numba_backend),
    )
    x, p = reference.initial_state, reference.initial_constants
    assert np.allclose(compiled.drift(0.0, x, p), reference.drift(0.0, x, p), rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_backends_agree_on_discrete_update(numba_backend):
    """Test that the next state of a discrete map agrees between backends."""
    system = _herds(HalvingInteraction('half', target='herds'))
    reference, compiled = (
        _problem(system, NumpyBackend()),
        _problem(system, numba_backend),
    )
    x, p = reference.initial_state, reference.initial_constants
    assert np.allclose(compiled.update(0.0, x, p), reference.update(0.0, x, p), rtol=1e-12)


@pytest.mark.slow
def test_numba_pair_forces_conserve_momentum(numba_backend):
    """Test that compiled pair forces keep the total momentum of an isolated group."""
    gas = _lennard_jones_gas().elements[0]
    system = System(
        components=[gas, LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF)],
        space=ContinuousSpace(n_dim=2),
    )
    problem = _problem(system, numba_backend)
    accelerations = problem.states.read(
        problem.drift(0.0, problem.initial_state, problem.initial_constants),
        "gas.x'",
    )
    assert np.allclose(accelerations.sum(axis=0), 0.0, atol=1e-9)


@pytest.mark.slow
def test_compiled_call_runs_inside_kernels(numba_backend):
    """Test that a Numba-compiled law value runs in compiled kernels with the NumPy results."""
    system = _herds(CompiledGrowthInteraction('growth', target='herds', r=0.5))
    reference, compiled = (
        _problem(system, NumpyBackend()),
        _problem(system, numba_backend),
    )
    x, p = reference.initial_state, reference.initial_constants
    assert np.allclose(compiled.drift(0.0, x, p), reference.drift(0.0, x, p), rtol=1e-12)
    assert compiled.accelerated is not None


def test_numpy_backend_calls_vector_call_once_per_step():
    """Test that a call with a vector target runs once per step, not once per component."""
    calls = []

    def rotate(t, x, y):
        calls.append(t)
        return [-y, x]

    class PairElement(Element):
        """Pair element."""

        def __init__(self, label: str, *, x: object = 1.0, y: object = 0.0) -> None:
            super().__init__(label)
            self.x = x
            self.y = y

    def laws(s):
        """Return the rotation of the pair by a call."""
        x, y = s.get_value('pair.x'), s.get_value('pair.y')
        return [DynamicLaw(target=vector([x, y]), update=Call(rotate, (x, y)))]

    system = System(
        components=[PairElement('pair'), Interaction('turn', laws=laws)],
    )
    trajectory = _run(system, 4, backend=NumpyBackend())
    assert trajectory.get_values('pair.x').tolist() == [1.0, 0.0, -1.0, 0.0, 1.0]
    assert [calls.count(float(t)) for t in (1, 2, 3)] == [1, 1, 1]


def test_python_callable_runs_on_python_path(numba_backend):
    """Test that a plain Python callable compiles with the Numba backend through the Python path."""
    system = _herds(PythonGrowthInteraction('growth', target='herds'))
    compiled = _problem(system, numba_backend)
    expected = np.linspace(1.0, 50.0, 5) * (1 - np.linspace(1.0, 50.0, 5) / 100)
    assert np.allclose(compiled.drift(0.0, compiled.initial_state, compiled.initial_constants), expected)
    assert compiled.accelerated is None


def test_cached_kernels_are_keyed_on_the_compiled_helpers(tmp_path, monkeypatch):
    """Test that the same generated source is cached apart when the compiled helpers it imports change."""
    text = 'VALUE = 1\n'
    NumbaBackend._load(text, {}, tmp_path)
    monkeypatch.setattr(_numba, 'HELPERS_FINGERPRINT', 'other helpers')
    NumbaBackend._load(text, {}, tmp_path)
    assert len(list(tmp_path.glob('skcomplex_kernels_*.py'))) == 2


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=pytest.mark.slow)])
def test_rk4_matches_exponential(backend, numba_backend):
    """Test that RK4 with step 0.001 integrates exponential growth to 1e-10 relative error."""

    class GrowthInteraction(Interaction):
        """Exponential growth of every member."""

        def __init__(
            self,
            label: str,
            *,
            target: Role,
        ) -> None:
            super().__init__(label)
            self.target = target

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set the rate `x`."""
            super()._prepare(context)
            s = context
            self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=s.get_value(f'{self.target}.x'))]

    system = System(
        components=[
            Element('a', states={'x': np.ones(2)}, constants={'n_members': 2}),
            GrowthInteraction('g', target='a'),
        ],
    )
    problem = _problem(system, numba_backend if backend == 'numba' else NumpyBackend())
    stepper = RungeKuttaSolver(dt=0.001)
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    state = stepper.apply(Step(0.0, problem.initial_state, problem.initial_constants, 1.0)).state_
    assert np.allclose(state, np.e, rtol=1e-10)


@pytest.mark.slow
def test_compiled_gillespie_is_reproducible(numba_backend):
    """Test that the compiled Gillespie loop gives equal trajectories for equal random states."""
    runs = [
        _run(_sir(beta=0.0005, mode='jump'), 30, GillespieSolver(), numba_backend, dt=1.0, random_state=0)
        for _ in range(2)
    ]
    assert runs[0].problem.accelerated is not None
    assert np.array_equal(runs[0].states, runs[1].states)
    assert np.allclose(runs[0].states.sum(axis=1), 1000)


@pytest.mark.slow
def test_compiled_gillespie_negative_propensity_raises_error(numba_backend):
    """Test that a negative propensity in the compiled loop raises a solver error."""
    with pytest.raises(SolverError, match='non-negative'):
        _run(_herds(DecayInteraction('decay', target='herds')), 1, backend=numba_backend, dt=1.0)


@pytest.mark.slow
def test_compiled_euler_maruyama_is_reproducible(numba_backend):
    """Test that the compiled Euler-Maruyama loop is reproducible and keeps prices positive."""
    runs = [
        _run(
            _herds(VolatilityInteraction('vol', target='herds')),
            2,
            SDESolver(dt=1e-3),
            numba_backend,
            dt=0.1,
            random_state=5,
        )
        for _ in range(2)
    ]
    assert np.array_equal(runs[0].states, runs[1].states)
    assert np.all(runs[0].states > 0)


def test_compiled_iteration_matches_numpy(numba_backend):
    """Test that the compiled discrete loop matches the NumPy loop."""
    results = [
        _run(_herds(HalvingInteraction('half', target='herds')), 9, IterationSolver(), backend, dt=3).states
        for backend in (NumpyBackend(), numba_backend)
    ]
    assert np.allclose(results[0], results[1])


@pytest.mark.slow
@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_velocity_verlet_conserves_energy(backend, numba_backend):
    """Test that velocity Verlet keeps the energy of an oscillator within 1e-3 over 1000 time units."""
    system = System(
        components=[BodyElement('p', x=[[1.0]], states={"x'": [[0.0]]}, n_members=1), _trap('p')],
        space=ContinuousSpace(n_dim=1),
    )
    runner = numba_backend if backend == 'numba' else NumpyBackend()
    trajectory = _run(system, 1000, SymplecticSolver(dt=0.01), runner, dt=10.0)
    energy = 0.5 * trajectory.get_values("p.x'")[:, 0, 0] ** 2 + 0.5 * trajectory.get_values('p.x')[:, 0, 0] ** 2
    assert np.allclose(energy, energy[0], rtol=1e-3)


def test_velocity_verlet_needs_position_pairs():
    """Test that velocity Verlet names the states that are neither positions nor velocities."""
    with pytest.raises(SolverError, match=r'herds\.x are neither'):
        _run(_herds(CompiledGrowthInteraction('growth', target='herds')), 1, SymplecticSolver())


def test_backend_substituted_for_a_form_is_reported():
    """Test that a lattice system compiled with Numba warns that its form runs on NumPy, and records NumPy for it."""
    with pytest.warns(BackendWarning, match='lattice dynamics form runs on the numpy backend'):
        problem = _problem(_ring(), NumbaBackend())
    assert problem.backends['LATTICE'] == 'numpy'


def test_kernel_falling_back_to_python_is_reported(numba_backend):
    """Test that a kernel the Numba backend cannot compile warns once, naming the law kind, and records Python."""
    system = _herds(PythonGrowthInteraction('growth', target='herds'))
    with pytest.warns(BackendWarning, match='runs every DynamicLaw rate in Python') as found:
        problem = _problem(system, numba_backend)
    assert len([item for item in found if item.category is BackendWarning]) == 1
    assert problem.backends == {'ODE': 'numba', 'RateTerm': 'python'}


def test_backends_derive_from_the_backend_base():
    """Test that the code backends of the engine derive from the backend base of the core."""
    assert issubclass(NumbaBackend, BaseBackend)
    assert issubclass(NumpyBackend, BaseBackend)


def test_get_tags_states_what_a_backend_runs():
    """Test that a backend states the spaces and law forms it runs and what it can do."""
    assert JaxBackend().get_tags().backend_tags.space == {'none'}
    assert 'noise' not in JaxBackend().get_tags().backend_tags.law_forms
    assert 'noise' in NumpyBackend().get_tags().backend_tags.law_forms
    assert NumbaBackend().get_tags().backend_tags.compiled


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_backends_support_every_order(backend):
    """Test that every backend supports integer and fractional orders."""
    assert backend().get_tags().backend_tags.orders == set(OrderKind)


def test_public_names_are_classes_under_the_bases():
    """Every public name is a backend or a value a backend returns."""
    for name in package.__all__:
        item = getattr(package, name)
        assert inspect.isclass(item), name
        frozen = dataclasses.is_dataclass(item) and item.__dataclass_params__.frozen
        assert issubclass(item, BaseBackend) or frozen, name


def test_public_records_are_the_backend_contract():
    """No public name of the backends is a record, since tags live in the root module."""
    assert not {name for name in package.__all__ if dataclasses.is_dataclass(getattr(package, name))}


def test_backends_name_themselves_and_their_support():
    """Every concrete backend answers the hooks of its name and of what it supports."""
    for backend in (package.NumpyBackend, package.NumbaBackend, package.JaxBackend):
        assert isinstance(backend._get_name(), str)
        assert backend().get_tags().backend_tags.law_forms
