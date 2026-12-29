"""
# Tent map

Above slope 1 the tent map is chaotic at once, with no period-doubling cascade: the long-run values fill bands that
split in two at ever closer slopes as `mu` falls towards 1, and merge into a single band over
`[mu (1 - mu / 2), mu / 2]` above `mu = √2`.
"""

# %%
# The map runs at the slope `mu = 1.99`, and the system logs `x` as a time series. The orbit diagram, the values that
# `x` visits after a transient of 500 steps at 400 slopes, is logged once as points, and the blueprint puts it first, as
# the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from sklearn.base import clone

from shared.checks import check_system, expect_error
from shared.general.dynamics import AnnotatedElement, DynamicalSystem, EquationInteraction
from shared.general.dynamics.types import Equations
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.experiments import calibrate, orbit_diagram
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, Quantity, Role


class TentMapSystem(DynamicalSystem):
    """The tent map `x' = μ min(x, 1 - x)`.

    The map is chaotic with Lyapunov exponent `ln μ` for μ above 1.

    The system has the state `map.x`.

    Args:
        x:
            The initial value, between 0 and 1.

        mu:
            The slope, between 0 and 2.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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

    References:
        - Datseris and Parlitz 2022
        - Dilão 2023
    """

    _topics = ('chaos', 'discrete map', 'piecewise linear')

    def __init__(
        self,
        *,
        x: float = 0.3,
        mu: float = 1.99,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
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
            element='map',
            time='discrete',
            label=label,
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
        self.x = x
        self.mu = mu

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state."""
        return {
            'x': self.x,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the constants of the equations."""
        return {
            'mu': self.mu,
        }

    def _get_equations(self) -> Equations:
        """Return the tent map `x' = μ min(x, 1 - x)`."""
        return {
            'x': lambda s: s.get_value('mu')
            * where(s.get_value('map.x') < 1 / 2, s.get_value('map.x'), 1 - s.get_value('map.x')),
        }


SYSTEM = 'tent_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/orbit_diagram',
            name='orbit diagram',
            visual_bounds=rrb.VisualBounds2D(x_range=[95, 205], y_range=[-102, 2]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x at mu = 1.99', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = TentMapSystem().prepare().simulate(horizon=np.arange(201), observers=[observer])
slopes = np.linspace(1.0, 2.0, 400)
diagram = orbit_diagram(TentMapSystem(), 'mu', slopes, 'map.x', transient=500, keep=100)
points = np.array(
    [(100 * mu, -100 * x) for mu, values in zip(slopes, diagram.points, strict=True) for x in values],
)
observer.recording_.log('orbit_diagram', rr.Points2D(points, radii=0.12, colors=[90, 170, 255]), static=True)
observer.recording_.flush()

# %%
# Lyapunov exponent
# -----------------
# The map stretches every interval by `mu` at each step, so its Lyapunov exponent should equal `ln mu` at every slope,
# positive for all `mu > 1`, unlike the logistic map, whose exponent dips below 0 in periodic windows.

sample = np.linspace(1.05, 1.99, 20)
exponents = [
    lyapunov(
        TentMapSystem(),
        kind_params={'until': 2000, 'constants': {'equations.mu': mu}},
    ).exponents[0]
    for mu in sample
]
fig, (orbits, exponent_axes) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
orbits.plot(points[:, 0] / 100, -points[:, 1] / 100, ',', color='C0')
orbits.set_ylabel('long-run x')
orbits.set_title('Orbit diagram and Lyapunov exponent of the tent map')
exponent_axes.plot(slopes, np.log(slopes), color='black', label='ln mu')
exponent_axes.plot(sample, exponents, 'o', color='C3', label='Benettin estimate')
exponent_axes.set_xlabel('slope mu')
exponent_axes.set_ylabel('Lyapunov exponent')
exponent_axes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the tent map decays below unit slope and stays in its
# interval above.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(TentMapSystem())

# Check that the tent map tends to 0 for a slope below 1 and stays in `[0, μ / 2]` for a chaotic slope.
assert _run(TentMapSystem(x=0.3, mu=0.8), 100).get_values('map.x')[-1] < 1e-8
x = _run(TentMapSystem(x=0.3, mu=1.9), 500).get_values('map.x')
assert x.min() >= 0
assert x.max() <= 0.95 + 1e-12

# The former tests of `shared.general.dynamics`: `DynamicalSystem`, `EquationInteraction`, and `AnnotatedElement`.


# ----------------------------------------------------------------------
# tests/systems/general/dynamics/test_annotated_element.py
# ----------------------------------------------------------------------


def test_annotated_element_gives_the_hints_annotated_would_write() -> None:
    """Test that the allowed values and quantities of the values become their hints, in the order given."""
    nonnegative = RealSet.closed_open(0, oo)
    element = AnnotatedElement(
        'herd',
        states={'n': 4.0, 'status': 'S'},
        allowed={'n': nonnegative, 'status': {'S', 'I'}},
        quantities={'n': 'animals'},
    )
    hints = element._get_hints()
    assert hints == {
        'n': Annotated[object, nonnegative, Quantity('animals')],
        'status': Annotated[object, {'S', 'I'}],
    }


def test_annotated_element_keeps_its_allowed_values_when_cloned() -> None:
    """Test that a clone keeps the allowed values, which are no values of the element."""
    element = AnnotatedElement('tank', states={'level': 1.0}, allowed={'level': RealSet.closed_open(0, oo)})
    copy = clone(element)
    assert copy.allowed == element.allowed
    system = System(components=[copy]).prepare()
    assert 'tank.allowed' not in system.constants_


def test_annotated_element_rejects_a_category_it_does_not_allow() -> None:
    """Test that a categorical value outside its allowed set is rejected."""
    element = AnnotatedElement('herd', states={'status': 'X'}, allowed={'status': {'S', 'I'}})
    with expect_error(ValidationError, 'status'):
        System(components=[element]).prepare()


# ----------------------------------------------------------------------
# tests/systems/general/dynamics/test_dynamical.py
# ----------------------------------------------------------------------


class LorenzSystem(DynamicalSystem):
    """The Lorenz flow on `DynamicalSystem`, with its constants under their own names."""

    def __init__(
        self,
        *,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label=label, solver=solver, backend=backend)
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def _get_element_label(self) -> str:
        return 'lorenz'

    def _get_states(self) -> dict[str, object]:
        return {'x': 1.0, 'y': 1.0, 'z': 1.0}

    def _get_constants(self) -> dict[str, object]:
        return {'sigma': self.sigma, 'rho': self.rho, 'beta': self.beta}

    def _get_equations(self) -> Equations:
        return {
            'x': lambda s: s.get_value('sigma') * (s.get_value('lorenz.y') - s.get_value('lorenz.x')),
            'y': lambda s: s.get_value('lorenz.x') * (s.get_value('rho') - s.get_value('lorenz.z'))
            - s.get_value('lorenz.y'),
            'z': lambda s: s.get_value('lorenz.x') * s.get_value('lorenz.y')
            - s.get_value('beta') * s.get_value('lorenz.z'),
        }


class LorenzInteraction(Interaction):
    """The Lorenz flow written as one interaction."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x, y, z = (context.get_value(f'{self.target}.{name}') for name in ('x', 'y', 'z'))
        sigma, rho, beta = (context.get_value(f'{self.target}.{name}') for name in ('sigma', 'rho', 'beta'))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(f'{self.target}.x', order=1), rate=sigma * (y - x)),
            DynamicLaw(target=context.get_value(f'{self.target}.y', order=1), rate=x * (rho - z) - y),
            DynamicLaw(target=context.get_value(f'{self.target}.z', order=1), rate=x * y - beta * z),
        ]


class DynamicalDecaySystem(DynamicalSystem):
    """The decay `-k x` of a tank on `DynamicalSystem`, with its rate under its own name."""

    def __init__(self, *, k: float = 0.5, label: str = 'system') -> None:
        super().__init__(label=label, element='tank')
        self.k = k

    def _get_states(self) -> dict[str, object]:
        return {'x': 1.0}

    def _get_constants(self) -> dict[str, object]:
        return {'k': self.k}

    def _get_equations(self) -> Equations:
        return {'x': lambda s: -s.get_value('k') * s.get_value('tank.x')}


def henon(order: str) -> DynamicalSystem:
    """Return the Hénon map with its states in the given order."""
    equations = {
        'x': lambda s: 1 - s.get_value('a') * s.get_value('map.x') ** 2 + s.get_value('map.y'),
        'y': lambda s: s.get_value('b') * s.get_value('map.x'),
    }
    return DynamicalSystem(
        states=dict.fromkeys(order, 0.1),
        equations={name: equations[name] for name in order},
        constants={'a': 1.4, 'b': 0.3},
        time='discrete',
        element='map',
    )


def test_dynamical_system_decays_exponentially() -> None:
    """Test that the rate `-k x` decays to `exp(-k t)` and names the state after the element."""
    system = DynamicalSystem(
        states={'x': 1.0},
        equations={'x': lambda s: -s.get_value('k') * s.get_value('tank.x')},
        constants={'k': 0.5},
        element='tank',
    )
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.1))
    assert 'tank.x' in trajectory.names
    assert np.allclose(trajectory.get_values('tank.x')[-1], np.exp(-1.0), rtol=1e-5, atol=0)


def test_dynamical_system_rejects_a_state_outside_its_allowed_values() -> None:
    """Test that a population allowed only nonnegative sizes rejects a negative one."""
    system = DynamicalSystem(
        states={'n': -1.0},
        equations={'n': lambda s: -s.get_value('population.n')},
        allowed={'n': RealSet.closed_open(0, oo)},
        element='population',
    )
    with expect_error(ValidationError, 'n'):
        system.prepare()
    system.set_params(states={'n': 1.0})
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    assert np.allclose(trajectory.get_values('population.n')[-1], np.exp(-1.0), rtol=1e-4, atol=0)


def test_dynamical_system_rejects_an_equation_of_an_unknown_state() -> None:
    """Test that an equation of an undeclared state names it and the declared states."""
    system = DynamicalSystem(states={'x': 1.0}, equations={'y': lambda s: 0.0})
    with expect_error(ValidationError, r"'y'.*\['x'\]"):
        system.prepare()


def test_dynamical_system_iterates_the_logistic_map() -> None:
    """Test that the logistic map of `r = 2` reaches its fixed point `1/2` and is a discrete update."""
    system = DynamicalSystem(
        states={'x': 0.2},
        equations={'x': lambda s: s.get_value('r') * s.get_value('state.x') * (1 - s.get_value('state.x'))},
        constants={'r': 2.0},
        time='discrete',
    )
    trajectory = system.prepare().simulate(horizon=30)
    assert np.allclose(trajectory.get_values('state.x')[-1], 0.5, rtol=0, atol=1e-9)
    tags = system.get_tags().system_tags
    assert tags.laws == frozenset({'update'})
    assert tags.time == frozenset({'discrete'})


def test_dynamical_system_tags_an_ornstein_uhlenbeck_process() -> None:
    """Test that a rate with a noise amplitude is tagged with a rate, a noise, and randomness."""
    system = DynamicalSystem(states={'x': 1.0}, equations={'x': lambda s: -s.get_value('state.x')}, noises={'x': 0.3})
    tags = system.prepare().get_tags().system_tags
    assert tags.laws == frozenset({'rate', 'noise'})
    assert tags.randomness == 'stochastic'


def test_dynamical_system_drives_an_acceleration_with_noise() -> None:
    """Test that a noise on the acceleration `x''` shakes the velocity of a damped particle."""
    system = DynamicalSystem(
        states={'x': 0.0},
        equations={"x''": lambda s: -s.get_value('bead.x', order=1)},
        noises={"x''": 0.5},
        element='bead',
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.1))
    assert system.form_ == 'stochastic differential equations'
    assert np.ptp(trajectory.get_values("bead.x'")) > 0


def test_dynamical_system_rejects_noise_in_discrete_time() -> None:
    """Test that a noise amplitude in discrete time asks for continuous time."""
    system = DynamicalSystem(
        states={'x': 1.0},
        equations={'x': lambda s: s.get_value('state.x')},
        noises={'x': 0.1},
        time='discrete',
    )
    with expect_error(ValidationError, 'continuous time'):
        system.prepare()


def test_dynamical_system_maps_read_the_start_of_the_step() -> None:
    """Test that the Hénon map gives the same trajectory in both orders of its states."""
    first = henon('xy').prepare().simulate(horizon=10)
    second = henon('yx').prepare().simulate(horizon=10)
    for name in ('map.x', 'map.y'):
        np.testing.assert_array_equal(first.get_values(name), second.get_values(name))


def test_dynamical_system_gives_the_rate_of_a_derivative() -> None:
    """Test that the equation of `"x''"` is an acceleration, so `x'' = -x` from rest at 1 swings as `cos t`."""
    system = DynamicalSystem(
        states={'x': 1.0, "x'": 0.0},
        equations={"x''": lambda s: -s.get_value('spring.x')},
        element='spring',
    )
    trajectory = system.prepare().simulate(horizon=_horizon(3, 0.5))
    assert system.states_ == ('spring.x', "spring.x'")
    np.testing.assert_allclose(trajectory.get_values('spring.x'), np.cos(trajectory.times), atol=1e-5)


def test_dynamical_system_subclass_takes_its_own_constants() -> None:
    """Test that a subclass lists its own constants and settings and passes a changed one to the next `prepare`."""
    system = LorenzSystem()
    assert sorted(system.get_params(deep=False)) == ['backend', 'beta', 'label', 'rho', 'sigma', 'solver']
    built = system.set_params(rho=10.0).prepare().system_
    assert np.allclose(built.get_params()['equations__rho'], 10.0, rtol=1e-6, atol=1e-12)


def test_dynamical_system_holds_every_model_constant_once() -> None:
    """Test that the Lorenz flow compiles one constant per model constant, which `set_params` moves."""
    system = LorenzSystem().prepare()
    assert system.constants_ == ('equations.sigma', 'equations.rho', 'equations.beta')
    assert [name for name in system.system_.get_params() if name.endswith('__rho')] == ['equations__rho']
    changed = system.set_params(rho=10.0).prepare()
    assert np.allclose(changed.system_.get_params()['equations__rho'], 10.0, rtol=1e-6, atol=1e-12)


def test_dynamical_system_calibrates_its_one_constant() -> None:
    """Test that calibration recovers the one rate of a decay from its run."""
    system = DynamicalDecaySystem(k=0.8)
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.1))
    data = {'tank.x': (trajectory.times, trajectory.get_values('tank.x'))}
    result = calibrate(DynamicalDecaySystem(), data, {'k': (0.1, 2.0)})
    assert np.allclose(result.estimates['k'], 0.8, rtol=1e-3, atol=0)
    assert result.system.prepare().constants_ == ('equations.k',)


def test_dynamical_system_runs_on_the_backend_it_is_given() -> None:
    """Test that a dynamical system passes its backend to the system it prepares."""
    trajectory = LorenzSystem().set_params(backend=NumbaBackend()).prepare().simulate(horizon=_horizon(1, 0.5))
    assert trajectory.problem.backend == 'numba'


def test_dynamical_system_equals_the_same_equations_as_an_interaction() -> None:
    """Test that the states follow the same trajectory as the same equations written as one interaction."""
    rebased = LorenzSystem().prepare().simulate(horizon=_horizon(5, 0.01))
    lorenz = Element(
        'lorenz',
        states={'x': 1.0, 'y': 1.0, 'z': 1.0},
        constants={'sigma': 10.0, 'rho': 28.0, 'beta': 8.0 / 3.0},
    )
    original = System(components=[lorenz, LorenzInteraction('flow', target='lorenz')])
    original = original.prepare().simulate(horizon=_horizon(5, 0.01))
    states = ['lorenz.x', 'lorenz.y', 'lorenz.z']
    for name in states:
        np.testing.assert_array_equal(rebased.get_values(name), original.get_values(name))


# ----------------------------------------------------------------------
# tests/systems/general/dynamics/test_equation.py
# ----------------------------------------------------------------------


def test_equations_of_several_states_share_their_constants() -> None:
    """Test that two rates that read one constant compile it once, and `set_params` moves it."""
    equations = EquationInteraction(
        'equations',
        target='pair',
        equations={
            'x': lambda s: -s.get_value('k') * s.get_value('pair.x'),
            'y': lambda s: -s.get_value('k') * s.get_value('pair.y'),
        },
        constants={'k': 0.5},
    )
    system = System(components=[Element('pair', states={'x': 1.0, 'y': 2.0}), equations])
    assert system.prepare().constants_ == ('equations.k',)
    trajectory = system.set_params(equations__k=1.0).prepare().simulate(horizon=np.arange(2.0))
    assert np.allclose(trajectory.get_values('pair.y')[-1], 2.0 * np.exp(-1.0), rtol=1e-5, atol=0)


def test_equations_take_a_noise_and_a_next_value() -> None:
    """Test that a noise makes the rates stochastic, and that a discrete equation is an update."""
    noisy = EquationInteraction(
        'equations',
        target='bead',
        equations={'x': lambda s: -s.get_value('bead.x')},
        noises={'x': 0.1},
    )
    bead = Element('bead', states={'x': 1.0})
    tags = System(components=[bead, noisy]).prepare().get_tags().system_tags
    assert tags.laws == frozenset({'rate', 'noise'})
    step = EquationInteraction(
        'equations',
        target='bead',
        equations={'x': lambda s: s.get_value('bead.x') / 2},
        time='discrete',
    )
    system = System(components=[Element('bead', states={'x': 1.0}), step])
    assert system.prepare().simulate(horizon=2).get_values('bead.x').tolist() == [1.0, 0.5, 0.25]


test_annotated_element_gives_the_hints_annotated_would_write()
test_annotated_element_keeps_its_allowed_values_when_cloned()
test_annotated_element_rejects_a_category_it_does_not_allow()
test_dynamical_system_decays_exponentially()
test_dynamical_system_rejects_a_state_outside_its_allowed_values()
test_dynamical_system_rejects_an_equation_of_an_unknown_state()
test_dynamical_system_iterates_the_logistic_map()
test_dynamical_system_tags_an_ornstein_uhlenbeck_process()
test_dynamical_system_drives_an_acceleration_with_noise()
test_dynamical_system_rejects_noise_in_discrete_time()
test_dynamical_system_maps_read_the_start_of_the_step()
test_dynamical_system_gives_the_rate_of_a_derivative()
test_dynamical_system_subclass_takes_its_own_constants()
test_dynamical_system_holds_every_model_constant_once()
test_dynamical_system_calibrates_its_one_constant()
test_dynamical_system_runs_on_the_backend_it_is_given()
test_dynamical_system_equals_the_same_equations_as_an_interaction()
test_equations_of_several_states_share_their_constants()
test_equations_take_a_noise_and_a_next_value()
