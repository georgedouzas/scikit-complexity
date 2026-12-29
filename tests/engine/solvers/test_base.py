"""Test the `_base` module of `skcomplex.engine.solvers`."""

import dataclasses
import inspect
import math
import warnings
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import RR, oo, sin
from sage.sets.real_set import RealSet
from sklearn.base import clone

from skcomplex import SolverTags, Tags
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import pulse_train, series, sign, step, where
from skcomplex.engine import solvers
from skcomplex.engine._utils import symbol
from skcomplex.engine.problems import BaseProblem, Entry, Layout
from skcomplex.engine.runtime import BaseObserver
from skcomplex.engine.solvers import (
    AgentView,
    BaseSolver,
    FractionalSolver,
    GillespieSolver,
    LatticeSolver,
    OptimalControlSolver,
    RungeKuttaSolver,
    ScipyODESolver,
    SDESolver,
    Solver,
    SplitSolver,
    SymplecticSolver,
    SystemView,
)
from skcomplex.enums import FormKind, OrderKind
from skcomplex.errors import SkcomplexError, SolverError, TagError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Step

from ...conftest import _horizon

SOLVERS = [
    item
    for item in vars(solvers).values()
    if inspect.isclass(item)
    and issubclass(item, BaseSolver)
    and not inspect.isabstract(item)
    and item not in {BaseSolver, Solver}
]
VIEWS = {AgentView, SystemView}


class TubElement(Element):
    """Tub that holds the nonnegative amount of water `water`."""

    def __init__(self, label: str, *, water: Annotated[float, RealSet.closed_open(0, oo)] = 50.0) -> None:
        super().__init__(label)
        self.water = water


def _mackey_glass_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the delayed production and loss of blood cells, `x' = beta x_tau / (1 + x_tau^n) - gamma x`."""
    x = s.get_value('cells.x')
    history = x(t=s.get_value('time') - s.get_value('tau'))
    return [
        DynamicLaw(
            target=x,
            rate=s.get_value('beta') * history / (1 + history ** s.get_value('n')) - s.get_value('gamma') * x,
        ),
    ]


def _mackey_glass(*, x: float = 0.5, tau: float = 17.0) -> System:
    """Return the Mackey-Glass equation of the concentration `cells.x`, whose history is its initial value."""
    production = Interaction(
        'production',
        constants={'beta': 0.2, 'gamma': 0.1, 'n': 10.0, 'tau': tau},
        laws=_mackey_glass_laws,
    )
    return System(components=[Element('cells', states={'x': x}), production])


def _delayed_logistic_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return Hutchinson's delayed logistic growth `x' = r x (1 - x(t - tau) / K)`."""
    x = s.get_value('population.x')
    return [
        DynamicLaw(
            target=x,
            rate=s.get_value('r') * x * (1 - x(t=s.get_value('time') - s.get_value('tau')) / s.get_value('K')),
        ),
    ]


def _hutchinson(*, r: float = 1.0, tau: float = 2.0) -> System:
    """Return Hutchinson's delayed logistic equation of the population `population`, from 50 towards 100."""
    growth = Interaction(
        'growth',
        constants={'r': r, 'K': 100.0, 'tau': tau},
        laws=_delayed_logistic_laws,
    )
    return System(components=[Element('population', states={'x': 50.0}), growth])


def _bouncing_ball_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the fall of the height `h` under gravity and the impact on the floor that scales its speed by `e`."""
    height = s.get_value('ball.h')
    velocity = s.get_value('ball.h', order=1)
    return [
        DynamicLaw(target=s.get_value('ball.h', order=2), rate=-s.get_value('g')),
        DynamicLaw(
            events={
                'impact': {
                    'when': height,
                    'reset': {velocity: velocity - (1 + s.get_value('e')) * velocity},
                    'direction': -1,
                },
            },
        ),
    ]


def _bouncing_ball(solver: BaseSolver | str = 'auto') -> System:
    """Return a ball dropped from the height 1 that falls under gravity and bounces with restitution 0.8."""
    ball = Element('ball', states={'h': 1.0, "h'": 0.0})
    motion = Interaction('motion', constants={'g': 9.81, 'e': 0.8}, laws=_bouncing_ball_laws)
    return System(components=[ball, motion], solver=solver)


def _bathtub_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the faucet that opens after five minutes and the drain that empties the tub while there is water."""
    water = s.get_value('tub.water')
    return [
        DynamicLaw(target=water, rate=s.get_value('inflow') * step(s.get_value('time'), 5.0)),
        DynamicLaw(target=water, rate=-where(water > 0, s.get_value('outflow'), 0)),
    ]


def _bathtub(water: float) -> System:
    """Return a tub of water `tub.water` with equal inflow and outflow of 5 gallons per minute."""
    flows = Interaction('flows', constants={'inflow': 5.0, 'outflow': 5.0}, laws=_bathtub_laws)
    return System(components=[TubElement('tub', water=water), flows])


def _clock_laws(label: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return a pendulum clock whose escapement `2 lam sign(|theta| - theta_c)` damps or pumps its swing."""
    theta = s.get_value(f'{label}.theta')
    escapement = 2 * s.get_value('lam') * sign(abs(theta) - s.get_value('theta_c'))
    return [
        DynamicLaw(
            target=s.get_value(f'{label}.theta', order=2),
            rate=-s.get_value('g') * sin(theta) - escapement * s.get_value(f'{label}.theta', order=1),
        ),
    ]


def _clocks(n_clocks: int = 2) -> System:
    """Return pendulum clocks with escapements, the first starting at the angle 0.2 and the others at rest."""
    clocks = [Element(f'clock_{index}', states={'theta': 0.2 if index == 0 else 0.0}) for index in range(n_clocks)]
    motions = [
        Interaction(
            f'motion_{index}',
            constants={'g': 9.8, 'lam': 0.1, 'theta_c': 0.1},
            laws=partial(_clock_laws, f'clock_{index}'),
        )
        for index in range(n_clocks)
    ]
    return System(components=[*clocks, *motions])


def test_get_tags_of_a_solver_without_tags_raises():
    """Test that a solver that states no tags raises, since the base cannot know what it runs."""

    class BlankSolver(BaseSolver[BaseProblem]):
        """Solver that states nothing."""

    with pytest.raises(NotImplementedError):
        BlankSolver().get_tags()


class _DoublingSolver(BaseSolver[BaseProblem]):
    """Solver that doubles the state once per unit of time and counts its releases."""

    def _get_tags(self):
        """Return the tags of a solver of discrete maps."""
        return Tags('solver', solver_tags=SolverTags(FormKind.DISCRETE))

    def _prepare(self, context):
        """Fit the base and start with no release."""
        super()._prepare(context)
        self.releases_ = 0

    def _advance(self, t, x, p, until):
        """Return the state doubled once per unit of time."""
        return x * 2.0 ** (until - t)

    def _release(self):
        """Count the release."""
        self.releases_ += 1


def _discrete_problem():
    """Return a discrete problem of one state with the initial value 1."""
    return BaseProblem(
        FormKind.DISCRETE,
        Layout((Entry('a.x', 0, (), RR),)),
        Layout(()),
        np.array([1.0]),
        np.zeros(0),
        symbol('t'),
    )


def test_solver_fit_sets_the_fitted_attributes():
    """Test that preparing a solver stores the problem, the generator, and the initial state, with nothing run yet."""
    problem, rng = _discrete_problem(), np.random.default_rng(0)
    seeded = dataclasses.replace(problem, random_state=rng, until=3.0)
    solver = _DoublingSolver().prepare(seeded)
    assert solver.problem_ is seeded
    assert solver.random_state_ is rng
    assert solver.initial_state_.tolist() == [1.0]
    assert solver.initial_state_ is not problem.initial_state
    assert (solver.events_, solver.stopped_at_, solver.snapshot_, dict(solver.agents_)) == ([], None, None, {})


def test_solver_run_advances_and_releases_on_the_final_run():
    """Test that `apply` keeps the advanced state in `state_` and releases only on the final run."""
    problem = _discrete_problem()
    solver = _DoublingSolver().prepare(dataclasses.replace(problem, random_state=0))
    state = solver.apply(Step(0.0, problem.initial_state, problem.initial_constants, 2.0)).state_
    assert state.tolist() == [4.0]
    assert solver.releases_ == 0
    state = solver.apply(Step(2.0, state, problem.initial_constants, 3.0), final=True).state_
    assert state.tolist() == [8.0]
    assert solver.releases_ == 1


def test_solver_run_of_no_length_returns_the_state():
    """Test that a run that does not go forward in time keeps the state without advancing it."""
    problem = _discrete_problem()
    solver = _DoublingSolver().prepare(dataclasses.replace(problem, random_state=0))
    state = np.array([5.0])
    assert solver.apply(Step(1.0, state, problem.initial_constants, 1.0), final=True).state_ is state
    assert solver.releases_ == 1


def test_solver_speaks_only_the_estimator_verbs():
    """Test that the solver base has none of the former main public methods."""
    for name in ('initialize', 'advance', 'plan', 'initial_state', 'drain_events', 'snapshot', 'agents_of'):
        assert not hasattr(BaseSolver, name)


def test_solvers_state_the_times_spaces_and_law_forms_they_run():
    """Test that a solver states the times, spaces, and law forms it runs, with an empty space for any."""
    ode = ScipyODESolver().get_tags().solver_tags
    assert ode.time == {'continuous'}
    assert 'jump' not in ode.law_forms
    assert ode.space == frozenset()
    assert GillespieSolver().get_tags().solver_tags.law_forms == {'jump', 'boundary'}
    assert 'none' not in LatticeSolver().get_tags().solver_tags.space
    assert LatticeSolver().get_tags().solver_tags.law_forms == {'boundary', 'lattice', 'map', 'sampling'}


@pytest.mark.parametrize('solver', SOLVERS, ids=lambda solver: solver.__name__)
def test_every_solver_declares_orders(solver):
    """Test that every solver declares the orders it integrates."""
    assert solver().get_tags().solver_tags.orders


@pytest.mark.parametrize('method', ['grunwald-letnikov', 'l1', 'abm'])
def test_fractional_solvers_support_every_order(method):
    """Test that every method of the fractional solver integrates integer and fractional orders."""
    assert FractionalSolver(method).get_tags().solver_tags.orders == set(OrderKind)


def test_public_names_are_classes_under_the_bases():
    """Every public name is a solver, an error, or a view that system rules receive."""
    for name in solvers.__all__:
        item = getattr(solvers, name)
        assert inspect.isclass(item), name
        assert issubclass(item, BaseSolver | SkcomplexError) or item in VIEWS, name


def test_concrete_solvers_answer_their_hooks():
    """Every concrete solver names its form and what it supports, and takes no random state and no end time."""
    for name in solvers.__all__:
        item = getattr(solvers, name)
        if not inspect.isclass(item) or not issubclass(item, BaseSolver) or inspect.isabstract(item):
            continue
        try:
            assert item().get_tags().solver_tags.form, name
        except (NotImplementedError, TypeError):
            continue
        assert not {'random_state', 'until'} & set(item().get_params()), name


@pytest.mark.parametrize(
    'solver',
    [SDESolver, SplitSolver, FractionalSolver, RungeKuttaSolver, OptimalControlSolver],
    ids=lambda klass: klass.__name__,
)
def test_solver_with_methods_rejects_an_unknown_method(solver):
    """Test that a solver with several methods names itself, the param, and its methods for an unknown method."""
    with pytest.raises(ValidationError, match=rf"The method of {solver.__name__} is 'unknown'. Use one of '"):
        solver(method='unknown').prepare(None)


def test_solver_with_methods_rejects_an_unknown_setting_of_the_method():
    """Test that a key of `method_params` the method does not take is refused with the settings it takes."""
    with pytest.raises(ValidationError, match=r"unknown key 'order' in `method_params`. The method 'rk4' takes no"):
        RungeKuttaSolver(method_params={'order': 2}).prepare(None)
    with pytest.raises(ValidationError, match=r"key 'memory' in `method_params`\. The method 'ssprk' takes order"):
        RungeKuttaSolver('ssprk', method_params={'memory': 2}).prepare(None)


def test_solver_with_methods_rejects_method_params_that_are_no_dict():
    """Test that `method_params` must be a dict of settings."""
    with pytest.raises(ValidationError, match='The method_params of RungeKuttaSolver are 2'):
        RungeKuttaSolver('ssprk', method_params=2).prepare(None)


def test_solver_with_methods_fills_the_defaults_of_the_method():
    """Test that the settings of a method are its defaults updated by `method_params`."""
    assert RungeKuttaSolver('ssprk', method_params={'order': 2}).get_method_params() == {'order': 2, 'cfl': 0.4}
    assert RungeKuttaSolver('ssprk').get_method_params() == {'order': 3, 'cfl': 0.4}
    assert SDESolver('heun').get_method_params() == {}


def _system(label, laws, solver='auto', constants=None, **values):
    """Return one element of values whose interaction `laws` sets the laws, a function of the namespace."""
    interaction = Interaction('laws', laws=laws)
    return System(components=[Element(label, states=values, constants=constants), interaction], solver=solver)


def _clock(s):
    """Return a clock that ends the run at 3.2."""
    x = s.get_value('clock.x')
    return [
        DynamicLaw(target=s.get_value('clock.x', order=1), rate=1),
        DynamicLaw(events={'stop': {'when': x - 3.2, 'stop': True}}),
    ]


def _first_order(s):
    """Return a first-order response to a step at 5."""
    y = s.get_value('f.y')
    return [
        DynamicLaw(target=s.get_value('f.y', order=1), rate=-s.get_value('f.k') * y + step(s.get_value('time'), 5.0)),
    ]


def _geometric(convention):
    """Return the laws of a geometric Brownian motion whose noise follows a convention."""

    def laws(s):
        """Return the drift and the noise of the motion."""
        x = s.get_value('g.x')
        return [
            DynamicLaw(target=s.get_value('g.x', order=1), rate=s.get_value('g.mu') * x),
            DynamicLaw(target=x, noise=s.get_value('g.sigma') * x, noise_params={'convention': convention}),
        ]

    return laws


def _geometric_system(convention, solver='auto'):
    """Return a geometric Brownian motion whose noise follows a convention."""
    return _system('g', _geometric(convention), solver, x=1.0, constants={'mu': 0.5, 'sigma': 0.8})


def _delayed(s):
    """Return a decay driven by the state one unit of time ago."""
    x = s.get_value('d.x')
    return [DynamicLaw(target=s.get_value('d.x', order=1), rate=-x(t=s.get_value('time') - 1.0))]


def _impact_times(n_impacts, h=1.0, g=9.81, e=0.8):
    """Return the analytic impact times of a ball dropped from rest."""
    times, speed = [math.sqrt(2 * h / g)], math.sqrt(2 * g * h)
    while len(times) < n_impacts:
        speed *= e
        times.append(times[-1] + 2 * speed / g)
    return np.asarray(times)


def _divergence_rate(tau, until=1500.0, window=100.0):
    """Return the growth rate of the distance between two Mackey-Glass runs that start 1e-8 apart.

    The rate is the slope of the logarithm of the largest distance in successive windows, which estimates the largest
    Lyapunov exponent while the distance stays small.
    """
    solver = ScipyODESolver(rtol=1e-9, atol=1e-12)
    first = (
        _mackey_glass(tau=tau)
        .set_params(solver=solver)
        .prepare()
        .simulate(horizon=np.arange(0.0, until + 0.5 / 2, 0.5))
    )
    second = (
        _mackey_glass(x=0.5 + 1e-8, tau=tau)
        .set_params(solver=clone(solver))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + 0.5 / 2, 0.5))
    )
    distance = np.abs(first.get_values('cells.x') - second.get_values('cells.x'))
    starts = np.arange(0.0, until, window)
    peaks = [distance[(first.times >= start) & (first.times < start + window)].max() for start in starts]
    return np.polyfit(starts, np.log(peaks), 1)[0]


@pytest.mark.slow
def test_mackey_glass_is_chaotic_at_seventeen():
    """Test that Mackey-Glass at tau = 17 separates nearby runs exponentially, a positive largest exponent."""
    assert _divergence_rate(17.0) > 0.003


@pytest.mark.slow
def test_mackey_glass_is_periodic_at_six():
    """Test that Mackey-Glass at tau = 6 settles on a periodic orbit whose maxima repeat."""
    values = _mackey_glass(tau=6.0).prepare().simulate(horizon=_horizon(600, 0.1)).get_values('cells.x')[3000:]
    peaks = values[1:-1][(values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])]
    assert peaks.size > 10
    assert np.ptp(peaks) < 1e-3
    assert abs(_divergence_rate(6.0)) < 0.002


def test_hutchinson_oscillates_above_threshold():
    """Test that the delayed logistic oscillates around K with a stable amplitude when r tau is above pi/2."""
    values = _hutchinson(r=1.0, tau=2.0).prepare().simulate(horizon=_horizon(200, 0.1)).get_values('population.x')
    middle, late = values[1000:1500], values[1500:]
    assert np.ptp(late) > 50
    assert np.ptp(late) == pytest.approx(np.ptp(middle), rel=0.01)
    assert late.mean() == pytest.approx(100, rel=0.5)


def test_hutchinson_settles_below_threshold():
    """Test that the delayed logistic settles at K when r tau is below pi/2."""
    values = _hutchinson(r=1.0, tau=1.0).prepare().simulate(horizon=_horizon(200, 0.1)).get_values('population.x')
    assert values[-1] == pytest.approx(100, abs=1e-3)


@pytest.mark.parametrize('solver', [ScipyODESolver, pytest.param(RungeKuttaSolver, marks=pytest.mark.slow)])
def test_delayed_decay_matches_method_of_steps(solver):
    """Test that `x' = -x(t - 1)` with history 1 matches its exact solution `1 - t + (t - 1)^2 / 2` on [1, 2]."""
    trajectory = _system('d', _delayed, solver(), x=1.0).prepare().simulate(horizon=_horizon(2, 0.1))
    times = trajectory.times
    exact = np.where(times <= 1, 1 - times, 1 - times + (times - 1) ** 2 / 2)
    assert trajectory.get_values('d.x') == pytest.approx(exact, abs=1e-6)


def test_declared_history_is_read_before_the_start():
    """Test that a history given as a function of time feeds the delayed state before the start."""
    trajectory = (
        _system('d', _delayed, x=1.0, **{'x[-1]': lambda t: 1 + t}).prepare().simulate(horizon=_horizon(1, 0.1))
    )
    assert trajectory.get_values('d.x')[-1] == pytest.approx(1 - 0.5, abs=1e-5)


def test_history_is_keyed_by_state():
    """Test that the history of a state is compiled under the name of its state."""
    assert _system('d', _delayed, x=1.0, **{'x[-1]': 2.0}).prepare()._problem.history == {'d.x': 2.0}


@pytest.mark.parametrize('solver', [ScipyODESolver, pytest.param(RungeKuttaSolver, marks=pytest.mark.slow)])
def test_bouncing_ball_impact_times(solver):
    """Test that the impact times of a ball with restitution 0.8 match the analytic times within 1e-6."""
    trajectory = _bouncing_ball(solver()).prepare().simulate(horizon=_horizon(3.3, 0.01))
    times = np.asarray([event.time for event in trajectory.events])
    assert times.size == 7
    assert times == pytest.approx(_impact_times(times.size), abs=1e-6)
    first = trajectory.events[0]
    assert first.label == 'impact'
    assert first.after[1] == pytest.approx(-0.8 * first.before[1])


def test_terminal_event_ends_the_run():
    """Test that a terminal event at 3.2 ends the run there with the state at the crossing."""
    trajectory = _system('clock', _clock, x=0.0).prepare().simulate(horizon=_horizon(10, 0.5))
    assert trajectory.times[-1] == pytest.approx(3.2)
    assert trajectory.get_values('clock.x')[-1] == pytest.approx(3.2)
    assert [event.label for event in trajectory.events] == ['stop']


def test_event_without_reset_fires_once():
    """Test that an event that keeps the state fires once at its crossing and the run goes on past it."""

    def marker(s):
        """Return a decline that marks its crossing of zero."""
        x = s.get_value('m.x')
        return [
            DynamicLaw(target=s.get_value('m.x', order=1), rate=-1),
            DynamicLaw(events={'event': {'when': x, 'direction': -1}}),
        ]

    trajectory = _system('m', marker, x=1.0).prepare().simulate(horizon=_horizon(2, 0.5))
    assert [event.time for event in trajectory.events] == pytest.approx([1.0])
    assert trajectory.get_values('m.x')[-1] == pytest.approx(-1.0)


@pytest.mark.parametrize('solver', [ScipyODESolver, RungeKuttaSolver])
def test_chattering_event_raises(solver):
    """Test that an event whose reset puts the state back just before the guard, so it fires again, raises an error."""

    def sticky(s):
        """Return a decline whose reset puts the state just above zero."""
        x = s.get_value('c.x')
        return [
            DynamicLaw(target=s.get_value('c.x', order=1), rate=-1),
            DynamicLaw(events={'event': {'when': x, 'reset': {x: 1e-12}, 'direction': -1}}),
        ]

    with pytest.raises(SolverError, match='chattering'):
        _system('c', sticky, solver(), x=1.0).prepare().simulate(horizon=_horizon(2, 0.5))


def test_events_of_one_name_in_two_components_fire_together():
    """Test that two components whose events share a name fire them at the same time without a chattering error."""

    def fill(name, s):
        """Return a growth whose event resets the level to 1 when it crosses 2."""
        x = s.get_value(f'{name}.x')
        return [
            DynamicLaw(target=s.get_value(f'{name}.x', order=1), rate=x / 2),
            DynamicLaw(events={'refill': {'when': x - 2, 'reset': {x: 1.0}, 'direction': 1}}),
        ]

    tanks = [Element(name, states={'x': 1.0}) for name in ('a', 'b')]
    interactions = [Interaction(f'fill_{name}', laws=partial(fill, name)) for name in ('a', 'b')]
    trajectory = System(components=[*tanks, *interactions], solver=ScipyODESolver()).prepare().simulate(2.0)
    assert [event.label for event in trajectory.events] == ['refill', 'refill']
    assert trajectory.events[0].time == pytest.approx(trajectory.events[1].time)


@pytest.mark.parametrize('solver', [ScipyODESolver, pytest.param(RungeKuttaSolver, marks=pytest.mark.slow)])
def test_step_response(solver):
    """Test that a first-order system is unforced before a step at 5 and follows the step response after it."""
    trajectory = (
        _system('f', _first_order, solver(), y=0.0, constants={'k': 1.0}).prepare().simulate(horizon=_horizon(10, 0.25))
    )
    times, values = trajectory.times, trajectory.get_values('f.y')
    assert np.all(values[times < 5] == 0.0)
    assert values == pytest.approx(np.where(times >= 5, 1 - np.exp(-(times - 5)), 0.0), abs=1e-6)


def test_pulse_train_and_series_breakpoints():
    """Test that periodic pulses and interpolated series give the breakpoints of their discontinuities."""

    def driven(s):
        """Return a rate of periodic pulses and an interpolated series."""
        drive = pulse_train(s.get_value('time'), 2.0, 0.5) + series(
            s.get_value('time'),
            [1.0, 3.0],
            [0.0, 1.0],
            kind='previous',
        )
        return [DynamicLaw(target=s.get_value('d.y', order=1), rate=drive)]

    system = _system('d', driven, y=0.0).prepare()
    assert system._problem.breakpoints.get_between(0.0, 5.0) == [0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 4.5]
    trajectory = system.simulate(horizon=_horizon(5, 0.5))
    assert trajectory.get_values('d.y')[-1] == pytest.approx(1.5 + 2.0, abs=1e-6)


def test_schedule_ramps_a_constant():
    """Test that a scheduled constant takes the value of its function of time before every frame."""
    system = _system('f', _first_order, y=0.0, constants={'k': 1.0}).prepare()
    times = np.arange(4.0)
    trajectory = system.simulate(times, data={'f.k': (times, 1.0 + times)})
    assert trajectory.constants[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.slow
@pytest.mark.parametrize('method', ['euler-maruyama', 'milstein', 'heun'])
def test_stratonovich_geometric_brownian_motion(method):
    """Test that the Stratonovich mean of geometric Brownian motion at 1 is exp(mu + sigma^2 / 2) within 3 SE."""
    system = _geometric_system('stratonovich').prepare()._problem
    values = np.asarray(
        [
            SDESolver(method=method, dt=0.01)
            .prepare(dataclasses.replace(system, random_state=seed))
            .apply(Step(0.0, system.initial_state, system.initial_constants, 1.0))
            .state_[0]
            for seed in range(1000)
        ],
    )
    error = values.std() / math.sqrt(values.size)
    assert abs(values.mean() - math.exp(0.5 + 0.8**2 / 2)) < 3 * error


def test_noise_convention_adds_drift_correction():
    """Test that the Stratonovich and anti-Itô corrections add half and all of `g dg/dx` to the drift."""
    for noise, alpha in [('ito', 0.0), ('stratonovich', 0.5), ('anti-ito', 1.0)]:
        problem = _geometric_system(noise).prepare()._problem
        drift = problem.drift(0.0, np.asarray([2.0]), problem.initial_constants)
        assert drift[0] == pytest.approx(0.5 * 2 + alpha * 0.8**2 * 2)


def test_unknown_noise_convention_is_rejected():
    """Test that a noise convention other than the three is rejected."""
    with pytest.raises(ValidationError, match='noise convention'):
        _geometric_system('marcus').prepare()


@pytest.mark.slow
def test_milstein_and_heun_converge_on_additive_noise():
    """Test that Milstein and Heun integrate an Ornstein-Uhlenbeck process to its stationary variance."""

    def ornstein(s):
        """Return the relaxation and the additive noise of the process."""
        x = s.get_value('o.x')
        return [DynamicLaw(target=s.get_value('o.x', order=1), rate=-x), DynamicLaw(target=x, noise=1.0)]

    for stepper in (SDESolver(method='milstein', dt=0.01), SDESolver(method='heun', dt=0.01)):
        system = _system('o', ornstein, stepper, x=0.0).prepare()
        trajectory = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(1001.0))
        assert np.var(trajectory.get_values('o.x')[100:]) == pytest.approx(0.5, rel=0.2)


def test_steppers_without_hybrid_path_reject_events():
    """Test that velocity Verlet and Gillespie name the steppers to use for events and delays."""
    problem = _bouncing_ball().prepare()._problem
    with pytest.raises(SolverError, match='does not integrate delays or events'):
        SymplecticSolver().prepare(dataclasses.replace(problem, random_state=0))
    with pytest.raises(TagError, match='GillespieSolver'):
        GillespieSolver().prepare(dataclasses.replace(problem, random_state=0))


def test_fixed_step_longer_than_delay_is_rejected():
    """Test that a fixed step longer than the smallest delay raises an error."""
    with pytest.raises(SolverError, match='smallest delay'):
        _system('d', _delayed, RungeKuttaSolver(dt=2.0), x=1.0).prepare().simulate(horizon=_horizon(2, 2))


def test_events_are_attached_to_frames():
    """Test that every frame carries the events since the previous one."""
    frames = []

    class Collector(BaseObserver):
        def _apply(self, inputs):
            if inputs is not None:
                frames.append(inputs)

    _bouncing_ball().prepare().simulate(observers=[Collector()], horizon=_horizon(1.5, 0.5))
    assert [len(frame.events) for frame in frames] == [0, 1, 0, 1]


def _short_delay(s):
    """Return a decay driven by the state a delay `tau` ago."""
    x = s.get_value('d.x')
    return [DynamicLaw(target=s.get_value('d.x', order=1), rate=-x(t=s.get_value('time') - s.get_value('d.tau')))]


@pytest.mark.parametrize('tau', [1e-4, 1e-6])
def test_very_short_delay_with_scipy(tau):
    """Test that ScipyODE integrates a delay shorter than its first step and matches the delay-free decay."""
    system = _system('d', _short_delay, ScipyODESolver(), x=1.0, constants={'tau': tau}).prepare()
    trajectory = system.simulate(horizon=0.2)
    assert trajectory.get_values('d.x')[-1] == pytest.approx(math.exp(-0.2), abs=1e-3)


def _monthly_dose(s):
    """Return a decay with a short dose every 21 days."""
    c = s.get_value('a.c')
    return [
        DynamicLaw(
            target=s.get_value('a.c', order=1),
            rate=-s.get_value('a.k') * c + pulse_train(s.get_value('time'), 21, 1 / 24),
        ),
    ]


def test_periodic_breakpoints_over_unbounded_runs():
    """Test that periodic breakpoints bound a persistent integrator, which looks for the next one without an end."""
    system = _system('a', _monthly_dose, c=0.0, constants={'k': 0.1}).prepare()
    assert system._problem.breakpoints.get_next_after(1.0) == 21.0
    trajectory = system.simulate(horizon=_horizon(10, 0.5))
    expected = (1 - math.exp(-0.1 / 24)) / 0.1 * math.exp(-0.1 * (10 - 1 / 24))
    assert trajectory.get_values('a.c')[-1] == pytest.approx(expected, rel=1e-5)


def _scaled_delay(s):
    """Return a decay driven by the state twice the constant `tau` ago."""
    x = s.get_value('d.x')
    return [DynamicLaw(target=s.get_value('d.x', order=1), rate=-x(t=s.get_value('time') - 2 * s.get_value('d.tau')))]


def test_delay_of_constant_expression():
    """Test that a delay that is an expression of constants takes its smallest value from their values."""
    system = _system('d', _scaled_delay, x=1.0, constants={'tau': 0.5}).prepare()
    assert system._problem.delays[0].minimum == 1.0
    trajectory = system.simulate(horizon=_horizon(3, 0.5))
    assert trajectory.get_values('d.x')[-1] == pytest.approx(-1 / 6, abs=1e-6)


def test_state_conditions_restart_the_integrator_without_stalling():
    """Test that the bathtub drains without a stall warning, keeps its water nonnegative, and records no events."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        trajectory = _bathtub(20.0).prepare().simulate(horizon=np.arange(7.0))
    assert np.all(np.asarray(trajectory.get_values('tub.water')) >= -1e-6)
    assert not trajectory.events


def test_state_conditions_compile_into_hidden_events():
    """Test that the condition of a rate law compiles into a hidden event without a reset."""
    problem = _bathtub(20.0).prepare()._problem
    hidden = [event for event in problem.events if event.hidden]
    assert len(hidden) == 1
    assert hidden[0].reset is None


def test_sign_conditions_compile_into_hidden_events():
    """Test that the escapement `sign(|theta| - theta_c)` of each clock compiles into a hidden event."""
    problem = _clocks().prepare()._problem
    assert sum(event.hidden for event in problem.events) == 2


def _crossing(label: str, guard, reset) -> Interaction:
    """Return an interaction of the counter whose crossing of a guard resets the tally."""
    return Interaction(
        label,
        laws=lambda s: [
            DynamicLaw(events={label: {'when': guard(s), 'reset': {s.get_value('counter.tally'): reset(s)}}}),
        ],
    )


def _doubling() -> Interaction:
    """Return a crossing at time 0.5 that doubles the tally and adds 1."""
    return _crossing('doubling', lambda n: n.get_value('time') - 0.5, lambda n: n.get_value('counter.tally') * 2 + 1)


def _adding() -> Interaction:
    """Return a crossing at time 0.5 that adds 10 to the tally."""
    return _crossing('adding', lambda n: n.get_value('time') - 0.5, lambda n: n.get_value('counter.tally') + 10)


@pytest.mark.parametrize('solver', ['auto', RungeKuttaSolver(dt=0.01)])
def test_apply_runs_tied_crossings_in_declaration_order(solver):
    """Test that crossings at one time all fire, each reading the state the crossing before it left."""
    for crossings, expected, order in (
        ((_doubling(), _adding()), 11.0, ['doubling', 'adding']),
        ((_adding(), _doubling()), 21.0, ['adding', 'doubling']),
    ):
        counter = Element('counter', states={'tally': 0.0})
        system = System(components=[counter, *list(crossings)], solver=solver)
        trajectory = system.prepare().simulate(horizon=1.0)
        assert trajectory.get_values('counter.tally')[-1] == pytest.approx(expected)
        assert [event.label for event in trajectory.events] == order


def test_apply_fires_every_member_of_a_group_that_crosses_at_one_time():
    """Test that identical members whose guards cross at one time each fire their reset."""
    group = Element('counter', states={'tally': np.zeros(3)}, constants={'n_members': 3})
    crossing = _crossing(
        'tick',
        lambda n: n.get_value('time') - 0.5 - n.get_value('counter.tally'),
        lambda n: n.get_value('counter.tally') + 1,
    )
    trajectory = System(components=[group, crossing]).prepare().simulate(horizon=1.0)
    assert np.allclose(trajectory.get_values('counter.tally')[-1], 1.0)
    assert sorted(event.member for event in trajectory.events) == [0, 1, 2]
