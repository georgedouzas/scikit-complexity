"""Test the `_system` module of `skcomplex.systems`."""

import re
from types import SimpleNamespace
from typing import ClassVar

import networkx as nx
import numpy as np
import pytest
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm, NoiseTerm, RateTerm
from skcomplex.components.laws.utils import neighbors, reduction, series
from skcomplex.components.spaces import CellSpace, ContinuousSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import NumbaBackend
from skcomplex.engine.solvers import (
    GillespieSolver,
    GradientFlowSolver,
    IterationSolver,
    MetropolisSolver,
    MinimizeSolver,
    RungeKuttaSolver,
    ScipyODESolver,
    SDESolver,
)
from skcomplex.errors import LabelError, TagError, ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

from ..conftest import _horizon, _lotka_volterra


def _langevin_birth_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the birth of one unit of the stock at the rate `k`, as its mean rate and its Langevin noise."""
    n = s.target.n
    return [DynamicLaw(target=n, rate=s.k), DynamicLaw(target=n, noise=np.sqrt(s.k))]


class LangevinInteraction(Interaction):
    """Interaction written without a class whose laws are rates and noises."""

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (RateTerm, NoiseTerm)


def meadow_system(solver: RungeKuttaSolver | str = 'auto') -> System:
    """Return a system of one nested Lotka-Volterra meadow."""
    return System('ecology', components=[_lotka_volterra(label='meadow')], solver=solver)


def test_get_params_lists_nested_names() -> None:
    """The constants of a nested component appear under its label."""
    params = meadow_system().get_params()
    assert params['meadow__growth__r'] == pytest.approx(1.1)
    assert params['solver'] == 'auto'


def test_set_params_tunes_component() -> None:
    """A nested name sets the constant of the component with that label."""
    system = meadow_system().set_params(meadow__growth__r=1.5)
    assert system._get_systems()[0]._get_interactions()[0].constants['r'] == pytest.approx(1.5)
    assert system.get_params()['meadow__growth__r'] == pytest.approx(1.5)


def ball_system() -> System:
    """Return a system of a ball thrown upwards under gravity, with its values given as data."""
    fall = Interaction(
        'fall',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('ball.x').diff(s.get_value('time'), 2), rate=-s.get_value('ball.g')),
        ],
    )
    return System(components=[Element('ball', states={'x': 10.0, "x'": 3.0}, constants={'g': 9.8}), fall])


def test_set_params_reaches_a_value_of_an_element() -> None:
    """A nested name `<element>__<value>` sets one value of an element and changes its run."""
    system = ball_system()
    given = system._get_elements()[0].states
    system.set_params(ball__x=2.0)
    assert system.get_params()['ball__x'] == 2.0
    assert system._get_elements()[0].states == {'x': 2.0, "x'": 3.0}
    assert given == {'x': 10.0, "x'": 3.0}
    assert system.prepare().simulate(horizon=0.0).get_values('ball.x')[0] == pytest.approx(2.0)


def test_clone_and_deep_params_round_trip() -> None:
    """A clone has the deep constants of the system, and setting them back leaves the system as it is."""
    system = ball_system()
    params = system.get_params()
    assert clone(system).get_params().keys() == params.keys()
    assert clone(system).get_params()['ball__states'] == params['ball__states']
    nested = {name: value for name, value in params.items() if name.startswith('ball__')}
    assert system.set_params(**nested).get_params()['ball__states'] == params['ball__states']


def test_set_params_unknown_component_raises() -> None:
    """A nested name that matches no component raises an error that lists the components."""
    with pytest.raises(ValidationError, match=r"no component labelled 'forest'.*'meadow'"):
        meadow_system().set_params(forest__r=1.0)


def test_set_params_unknown_param_raises() -> None:
    """A nested name whose constant the component lacks raises an error that names both."""
    with pytest.raises(ValidationError, match=r"'meadow'.*no param 'mass'"):
        meadow_system().set_params(meadow__mass=2.0)


def test_set_params_unknown_own_param_raises() -> None:
    """A plain name that is not a param of the system raises an error."""
    with pytest.raises(ValidationError, match="no param 'time'"):
        meadow_system().set_params(time=1.0)


@pytest.mark.parametrize('setting', ['until', 'dt'])
def test_init_rejects_a_run_setting(setting: str) -> None:
    """An end time or a spacing given to the constructor raises a `TypeError`, since `simulate` takes the horizon."""
    with pytest.raises(TypeError, match=setting):
        System(**{setting: 5.0})


def test_get_params_lists_the_data_settings() -> None:
    """The constants of a system hold the bindings and the learning option and no end time or spacing."""
    params = System(bindings={'rain': ('pond.inflow', 'drive')}, learning='run').get_params(deep=False)
    assert params['bindings'] == {'rain': ('pond.inflow', 'drive')}
    assert (params['learning'], params['learning_params']) == ('run', None)
    assert not {'until', 'dt', 'schedule'} & set(params)
    assert not hasattr(System, 'schedule')


def test_clone_keeps_components() -> None:
    """Cloning a system keeps its label, components, and settings."""
    copy = clone(meadow_system(solver=RungeKuttaSolver()))
    assert copy.label == 'ecology'
    assert isinstance(copy.solver, RungeKuttaSolver)
    assert copy.get_params()['meadow__prey__x'] == pytest.approx(40.0)


def test_prepare_compiles_once_for_many_runs() -> None:
    """Two runs of one prepared system keep what prepare learned."""
    system = meadow_system().prepare()
    equations = system.equations_
    system.simulate(horizon=1.0)
    system.simulate(horizon=2.0)
    assert system.equations_ is equations


def test_prepare_sets_learned_attributes() -> None:
    """A prepared system names its states and constants and shows its equations and form."""
    system = meadow_system().prepare()
    assert system.states_ == ('meadow/prey.x', 'meadow/predators.x')
    assert 'meadow/growth.r' in system.constants_
    predators = 'meadow/predation.b*meadow/predators.x*meadow/prey.x - meadow/death.d*meadow/predators.x'
    assert system.equations_['meadow/predators.x'] == predators
    assert system.form_ == 'ordinary differential equations'
    assert type(system.backend_).__name__ == 'NumpyBackend'


def test_prepare_names_nested_states_by_path() -> None:
    """The states of a nested system are named by their path from the system that holds it."""
    parent = System('world', components=[meadow_system()]).prepare()
    assert parent.states_ == ('ecology/meadow/prey.x', 'ecology/meadow/predators.x')


def test_prepare_uses_named_solver() -> None:
    """A solver given to the system runs the problem."""
    system = meadow_system(solver=RungeKuttaSolver()).prepare()
    assert isinstance(system.solver_, RungeKuttaSolver)
    assert system.simulate(horizon=_horizon(1, 0.01)).times[-1] == pytest.approx(1.0)


def test_prepare_compiles_for_the_named_backend() -> None:
    """A backend given to the system is the one its problem is compiled for, not only the one that runs it."""
    system = System('ecology', components=[_lotka_volterra(label='meadow')], backend=NumbaBackend()).prepare()
    assert isinstance(system.backend_, NumbaBackend)
    assert system._problem.backend == 'numba'


def test_prepare_rejects_bad_solver() -> None:
    """A solver that is neither 'auto', a name, nor a solver raises an error."""
    with pytest.raises(ValidationError, match="solver of the system 'ecology' must be 'auto'"):
        meadow_system(solver='fast').prepare()


def test_prepare_checks_the_options_of_its_solver_and_backend() -> None:
    """A solver or a backend with an invalid option fails when the system is prepared, before it compiles."""
    system = System('ecology', components=[_lotka_volterra(label='meadow')], solver=ScipyODESolver(method='bogus'))
    with pytest.raises(ValidationError, match="method of ScipyODESolver is 'bogus'"):
        system.prepare()
    assert not hasattr(system, '_problem')
    system = System('ecology', components=[_lotka_volterra(label='meadow')], backend=NumbaBackend(parallel='yes'))
    with pytest.raises(ValidationError, match='parallel of NumbaBackend'):
        system.prepare()


def test_prepare_compiles_for_a_backend_given_by_name() -> None:
    """A backend given by name is the one the problem is compiled for, and a solver by name runs it."""
    system = System(
        'ecology',
        components=[_lotka_volterra(label='meadow')],
        solver='runge_kutta',
        solver_params={'dt': 0.01},
        backend='numba',
    ).prepare()
    assert system._problem.backend == 'numba'
    assert isinstance(system.solver_, RungeKuttaSolver)


def test_nested_system_runs_in_parent() -> None:
    """A system nested in another one runs inside it."""
    parent = System('world', components=[meadow_system()]).prepare()
    assert 'ecology/meadow/prey.x' in parent.simulate(horizon=1.0).names


class _Consensus(Interaction):
    """Interaction that moves every member toward its neighbours, or toward the mean of its group."""

    def __init__(self, label: str, *, target: Role = 'nodes', over: str = 'neighbours') -> None:
        super().__init__(label)
        self.target = target
        self.over = over

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull toward the neighbours or toward the mean."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        pull = (
            neighbors(context.get_value(f'{self.target}.other').x - x)
            if self.over == 'neighbours'
            else reduction(x, kind='mean') - x
        )
        self.laws_: list[BaseTerm] = [DynamicLaw(target=x.diff(context.get_value('time')), rate=pull)]


def test_prepare_writes_reductions_readably():
    """Test that sums over neighbours and means over a group appear in the equations by the states they read."""
    nodes = Element('nodes', states={'x': [1.0, 0.0, 0.0]}, space=NetworkSpace(nx.path_graph(3)))
    crowd = Element('crowd', states={'x': [1.0, 2.0, 6.0]}, constants={'n_members': 3})
    system = System(
        components=[nodes, crowd, _Consensus('consensus'), _Consensus('pull', target='crowd', over='group')],
    ).prepare()
    assert system.equations_['nodes.x[i]'] == "neighbors(-nodes.x[i] + nodes.x[j], kind='sum')"
    assert system.equations_['crowd.x[i]'] == 'mean(crowd.x) - crowd.x[i]'
    assert not any(re.search(r'(?<![\w.])_\w', equation) for equation in system.equations_.values())


def _keep(center, *around, **kwargs):
    """Return every cell unchanged."""
    return center


class _Rules(Interaction):
    """Interaction with a named local rule and a lookup local rule of the same cells."""

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a named function rule, then a totalistic rule, of the cells."""
        super()._prepare(context)
        alive = context.get_value(f'{self.target}.alive')
        around = Neighborhood('radius', {'radius': 1, 'center': True})
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=alive, update=_keep, update_params={'neighborhood': around}),
            DynamicLaw(
                target=alive,
                update={1: 1},
                update_params={'neighborhood': around, 'rule': 'totalistic'},
                label='parity',
            ),
        ]


def test_prepare_writes_local_rules_by_their_names():
    """Test that local rules appear in the equations by name and the neighbours they read, one after the other."""
    cells = Element('cells', states={'alive': [0.0, 1.0, 0.0]}, space=LatticeSpace(3))
    system = System(components=[cells, _Rules('rules')]).prepare()
    reads = "neighbors(cells.alive, kind='each')"
    assert system.equations_ == {'cells.alive[i]': f'keep({reads}), then parity({reads})'}


class _Process(Interaction):
    """Interaction whose laws make one kind of problem."""

    def __init__(self, label: str, *, target: Role = 'p', kind: str = 'ode') -> None:
        super().__init__(label)
        self.target = target
        self.kind = kind

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the kind."""
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        if self.kind == 'dae':
            y = context.get_value(f'{self.target}.y')
            self.laws_: list[BaseTerm] = [
                DynamicLaw(target=x.diff(t), rate=-x + y),
                StaticLaw(constraint=y - 2 * x == 0, over=y),
            ]
            return
        laws: dict[str, list[BaseTerm]] = {
            'ode': [DynamicLaw(target=x.diff(t), rate=-x)],
            'sde': [DynamicLaw(target=x.diff(t), rate=-x), DynamicLaw(target=x, noise=0.1)],
            'jump': [DynamicLaw(jumps={'jump': {'frequency': x, 'change': {x: -1}}})],
            'map': [DynamicLaw(target=x, update=x / 2)],
            'hybrid': [
                DynamicLaw(target=x.diff(t), rate=-1),
                DynamicLaw(events={'event': {'when': x, 'reset': {x: 1}}}),
            ],
            'objective': [StaticLaw(objective=(x - 3) ** 2, over=x)],
        }
        self.laws_ = laws[self.kind]


def _process(kind: str, solver: object = 'auto') -> System:
    """Return a system of one element whose laws make one kind of problem."""
    values = {'x': 1.0, 'y': 0.0} if kind == 'dae' else {'x': 10.0 if kind == 'jump' else 1.0}
    return System(components=[Element('p', states=values), _Process('law', kind=kind)], solver=solver)


@pytest.mark.parametrize(
    ('kind', 'solver', 'form', 'default'),
    [
        ('ode', 'auto', 'ordinary differential equations', ScipyODESolver),
        ('sde', 'auto', 'stochastic differential equations', SDESolver),
        ('jump', 'auto', 'jump process', GillespieSolver),
        ('dae', 'auto', 'differential-algebraic equations', ScipyODESolver),
        ('map', 'auto', 'discrete map', IterationSolver),
        ('hybrid', 'auto', 'ordinary differential equations with events', ScipyODESolver),
        ('objective', 'auto', 'static solution', MinimizeSolver),
        ('objective', MetropolisSolver(), 'static solution', MetropolisSolver),
        ('objective', GradientFlowSolver(), 'static solution', GradientFlowSolver),
    ],
)
def test_prepare_infers_the_problem_and_its_solver(kind, solver, form, default):
    """Test that the laws decide the problem, its default solver, and the solvers a user may name instead."""
    system = _process(kind, solver).prepare()
    assert system.form_ == form
    assert isinstance(system.solver_, default)
    step = 1.0 if kind == 'map' else 0.5
    frames = np.arange(round(1.0 / step) + 1) * step
    end = system.set_params(random_state=0).prepare().simulate(horizon=frames).times[-1]
    assert end == pytest.approx(0.0 if default is MinimizeSolver else 1.0)


def test_prepare_names_the_solvers_of_a_map_given_an_ode_solver():
    """Test that a map prepared with an ODE solver raises an error naming the map and the solvers that run it."""
    with pytest.raises(
        TagError,
        match=r"RungeKuttaSolver\(method='rk4'\) does not fit the time discrete.*The laws fit .*IterationSolver",
    ):
        _process('map', RungeKuttaSolver()).prepare()


class _Conversion(Interaction):
    """Interaction that converts units of `a` into `b` one at a time at a rate."""

    def __init__(self, label: str, *, a: Role = 'A', b: Role = 'B', k: float = 1.0) -> None:
        super().__init__(label)
        self.a = a
        self.b = b
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the transfer of one unit at the rate `k a`."""
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('k') * context.get_value(f'{self.a}.n'),
                        'change': {context.get_value(f'{self.a}.n'): -1, context.get_value(f'{self.b}.n'): 1},
                    },
                },
            ),
        ]


def test_one_reaction_runs_as_jumps_or_as_its_mean_with_two_solvers():
    """Test that one conversion runs as a jump process by default and as its mean `100 exp(-t)` with an ODE solver."""
    elements = [Element('A', states={'n': 100.0}), Element('B', states={'n': 0.0})]
    jumps = System(components=[*elements, _Conversion('convert')], random_state=0).prepare()
    mean = clone(jumps).set_params(solver=ScipyODESolver()).prepare()
    assert (jumps.form_, mean.form_) == ('jump process', 'ordinary differential equations')
    assert float(jumps.simulate(horizon=1.0).get_values('A.n')[-1]).is_integer()
    assert mean.simulate(horizon=1.0).get_values('A.n')[-1] == pytest.approx(100 * np.exp(-1), rel=1e-4)


class _Hold(Interaction):
    """Controller that sets its input once per step to the negative half of the plant."""

    def __init__(self, label: str, *, control: Role = 'input', plant: Role = 'plant') -> None:
        super().__init__(label)
        self.control = control
        self.plant = plant

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next input."""
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context.get_value(f'{self.control}.u'), update=-context.get_value(f'{self.plant}.x') / 2),
        ]


class _Plant(Interaction):
    """Plant that relaxes towards its input, `x' = -x + u`."""

    def __init__(self, label: str, *, plant: Role = 'plant', control: Role = 'input') -> None:
        super().__init__(label)
        self.plant = plant
        self.control = control

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the plant."""
        super()._prepare(context)
        x, t = context.get_value(f'{self.plant}.x'), context.get_value('time')
        self.laws_: list[BaseTerm] = [DynamicLaw(target=x.diff(t), rate=-x + context.get_value(f'{self.control}.u'))]


def test_nested_systems_keep_the_time_their_laws_imply() -> None:
    """A discrete controller steps once per unit of time next to a continuous plant that holds its input."""
    system = System(
        components=[
            _Hold('policy', control='control/input', plant='house/plant'),
            _Plant('rate', plant='house/plant', control='control/input'),
            System('control', components=[Element('input', states={'u': 0.0})]),
            System('house', components=[Element('plant', states={'x': 1.0})]),
        ],
    ).prepare()
    trajectory = system.simulate(horizon=np.arange(3.0))
    first = 1.5 * np.exp(-1) - 0.5
    assert system.form_ == 'co-simulation'
    assert trajectory.get_values('control/input.u') == pytest.approx([0.0, -0.5, -first / 2], rel=1e-4)
    assert trajectory.get_values('house/plant.x')[1] == pytest.approx(first, rel=1e-4)


def test_system_without_laws_is_static() -> None:
    """A system whose values no law changes reports a static problem."""
    system = System(components=[Element('ball', constants={'x': 1.0, 'm': 2.0})]).prepare()
    assert (system.form_, system.states_, system.constants_) == ('static solution', (), ('ball.x', 'ball.m'))


class _Balance(Interaction):
    """Interaction that sets the price where the supply `p` meets the demand `d - p`."""

    def __init__(self, label: str, *, target: Role = 'market', d: float = 4.0) -> None:
        super().__init__(label)
        self.target = target
        self.d = d

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the balance of supply and demand as the law."""
        super()._prepare(context)
        price = context.get_value(f'{self.target}.p')
        self.laws_ = [StaticLaw(constraint=price == context.get_value('d') - price, over=price)]


def test_system_of_constraints_alone_is_static() -> None:
    """A system whose laws are all constraints is solved once, as a static problem."""
    system = System(components=[Element('market', states={'p': 0.0}), _Balance('balance')]).prepare()
    assert system.form_ == 'static solution'
    assert system.simulate(horizon=1.0).get_values('market.p')[-1] == pytest.approx(2.0)


class _Attraction(Interaction):
    """Interaction whose members move towards the mean of all the others of the group."""

    def __init__(self, label: str, *, target: Role = 'crowd') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull of every member towards the others."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=x.diff(context.get_value('time')),
                rate=reduction(context.get_value(f'{self.target}.other').x - x) / reduction(1, kind='count'),
            ),
        ]


class _Majority(Interaction):
    """Interaction that pulls every member of a hyperedge towards the mean of its members."""

    def __init__(
        self,
        label: str,
        *,
        group: str = 'nodes',
        space: CellSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='hyperedges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull towards the mean of the members of the hyperedge."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.group}.x', at='member').diff(s.get_value('time')),
                rate=2.0
                * (
                    reduction(
                        s.get_value(f'{self.group}.x', at='members'),
                        kind='mean',
                        over=s.get_value(self.group, at='members'),
                    )
                    - s.get_value(f'{self.group}.x', at='member')
                ),
            ),
        ]


def test_prepare_names_the_other_members_a_law_reads():
    """Test that equations name the other member of a group as `[j]` and those of a hyperedge as `[j0]`, `[j1]`."""
    crowd = Element('crowd', states={'x': [1.0, 2.0, 6.0]}, constants={'n_members': 3})
    space = NetworkSpace(nx.empty_graph(4), hyperedges=[(0, 1, 2)])
    nodes = Element('nodes', states={'x': np.array([3.0, 0.0, 0.0, 5.0])}, space=space)
    system = System(components=[crowd, nodes, _Attraction('attraction'), _Majority('majority')]).prepare()
    assert system.equations_['crowd.x[i]'] == '-(sum(1)*crowd.x[i] - sum(crowd.x[j]))/count(1)'
    assert 'nodes.x[i]' in system.equations_['nodes.x[i]']
    assert 'nodes.x[j0]' in system.equations_['nodes.x[i]']
    assert not any('__' in equation for equation in system.equations_.values())


def test_prepare_reduces_over_the_members_of_a_hyperedge():
    """Test that a mean over `s.members` on a hyperedge pulls its three members to their mean, and others not."""
    space = NetworkSpace(nx.empty_graph(4), hyperedges=[(0, 1, 2)])
    nodes = Element('nodes', states={'x': np.array([3.0, 0.0, 0.0, 5.0])}, space=space)
    system = System(components=[nodes, _Majority('majority')]).prepare()
    last = system.simulate(horizon=_horizon(0.5, 0.01)).get_values('nodes.x')[-1]
    assert last == pytest.approx([1.0 + 2.0 * np.exp(-1.0), 1.0 - np.exp(-1.0), 1.0 - np.exp(-1.0), 5.0], abs=1e-5)


class _Lookup(Interaction):
    """Interaction whose rate is a lookup table of the state, as in system dynamics."""

    def __init__(self, label: str, *, target: Role = 'stock') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a rate that a table of breakpoints between whole numbers gives."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(context.get_value('time')),
                rate=-series(x, (0.0, 0.25, 0.5, 1.0), (0.0, 1.0, 1.5, 2.0)),
            ),
        ]


def test_prepare_keeps_the_breakpoints_of_a_lookup_table():
    """Test that a table read through an interaction keeps its breakpoints.

    The state therefore falls at the rate 2 above 1.
    """
    system = System(components=[Element('stock', states={'x': 2.0}), _Lookup('lookup')]).prepare()
    assert '< 0.25' in system.equations_['stock.x']
    assert system.simulate(horizon=_horizon(0.5, 0.5)).get_values('stock.x')[-1] == pytest.approx(1.0)


def _growth(label: str, target: str) -> Interaction:
    """Return an interaction of exponential growth of the value `n` of its target."""
    return Interaction(
        label,
        roles={'target': target},
        laws=lambda s: [
            DynamicLaw(target=s.get_value(f'{target}.n').diff(s.get_value('time')), rate=s.get_value(f'{target}.n')),
        ],
    )


def test_prepare_checks_every_component():
    """Test that preparing a system checks its components, which reject their invalid labels."""
    with pytest.raises(LabelError, match='must be a string'):
        System(components=[Element(1, constants={'n': 1.0})]).prepare()


def test_prepare_reports_two_children_of_one_label():
    """Test that two direct children with one label raise an error that names the label."""
    elements = [Element('a', constants={'n': 1.0}), Element('a', constants={'n': 1.0})]
    with pytest.raises(LabelError, match="'a' is used by more than one child"):
        System('farm', components=[*elements]).prepare()


def test_elements_on_edges_take_the_network_of_their_system():
    """Test that an element on the edges of the network of its system has one member per edge."""
    weights = Element('weights', states={'n': 1.0}, space=CellSpace(kind='edges'))
    system = System(
        components=[weights, _growth('growth', 'weights')],
        space=NetworkSpace(nx.cycle_graph(30)),
    )
    assert system.prepare().simulate(horizon=0).get_values('weights.n').shape == (1, 30)


def test_interactions_couple_the_elements_of_nested_systems_by_path():
    """Test that an interaction couples the elements of a nested system by their path."""
    meadow = System('meadow', components=[Element('rabbits', states={'n': 2.0})])
    system = System(components=[_growth('growth', 'meadow/rabbits'), meadow]).prepare()
    trajectory = system.simulate(horizon=_horizon(1, 0.5))
    assert trajectory.get_values('meadow/rabbits.n')[-1] == pytest.approx(2.0 * np.e, rel=1e-4)


def test_periodic_space_wraps_positions_and_keeps_velocities():
    """Test that a point crossing the side of a periodic space re-enters on the opposite side with its velocity."""
    space = ContinuousSpace(extent=(1.0, 1.0), boundary='periodic')
    point = Element('p', states={'x': 0.9, 'y': 0.5, "x'": 1.0, "y'": 0.0})
    trajectory = System(components=[point], space=space).prepare().simulate(horizon=_horizon(0.2, 0.2))
    assert trajectory.get_values('p.x')[-1] == pytest.approx(0.1)
    gas = Element('gas', states={'x': [0.95], 'y': [0.5], "x'": [1.0], "y'": [0.0]}, constants={'n_members': 1})
    trajectory = System(components=[gas], space=space).prepare().simulate(horizon=_horizon(0.2, 0.1))
    assert trajectory.get_values('gas.x')[-1] == pytest.approx([0.15])
    assert trajectory.get_values("gas.x'")[-1] == pytest.approx([1.0])


def test_tags_follow_the_laws_of_the_components():
    """Test that a system of a rate and a noise interaction is stochastic, with both law kinds."""
    noisy = LangevinInteraction('growth', roles={'target': 'stock'}, constants={'k': 1.0}, laws=_langevin_birth_laws)
    tags = System(components=[Element('stock', constants={'n': 1.0}), noisy]).get_tags().system_tags
    assert (tags.laws, tags.randomness, tags.time, tags.space, tags.domains) == (
        {'rate', 'noise'},
        'stochastic',
        {'continuous'},
        {'none'},
        {'real'},
    )


def test_tags_reject_elements_on_spaces_that_nothing_joins():
    """Test that elements on a lattice and on a network, in a system without a space, disagree on the space."""
    cells = Element('cells', constants={'n': 1.0}, space=LatticeSpace((3,)))
    nodes = Element('nodes', constants={'n': 1.0}, space=NetworkSpace(nx.cycle_graph(3)))
    with pytest.raises(TagError, match=r"Element 'cells' and Element 'nodes' disagree on the space"):
        System(components=[cells, nodes]).get_tags()
    assert System(components=[cells, nodes], space=ContinuousSpace(n_dim=2)).get_tags().system_tags.space == {
        'continuous',
        'lattice',
        'network',
    }


def _harvest(s):
    """Return the harvest of a fishery, the catch rate of the interaction times the fish."""
    return s.fishing.q * s.fish.n


def test_observables_read_the_constants_of_interactions():
    """An observable reads a constant of an interaction by its label, as it reads a state by its element."""
    fishing = Interaction(
        'fishing',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('fish.n').diff(s.get_value('time')),
                rate=-s.get_value('q') * s.get_value('fish.n'),
            ),
        ],
        constants={'q': 0.2},
    )
    system = System(
        components=[Element('fish', states={'n': 100.0}), fishing],
        observables=[Observable('harvest', _harvest)],
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    harvest = trajectory.get_values('harvest')
    np.testing.assert_allclose(harvest, 0.2 * trajectory.get_values('fish.n'))
    trajectory = system.set_params(fishing__q=0.5).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('harvest'), 0.5 * trajectory.get_values('fish.n'))


def _fall_under_gravity(system):
    """Return the law of a ball that falls under the gravity `g`."""
    return [DynamicLaw(target=system.get_value('ball.x', order=2), rate=-system.get_value('gravity.g'))]


def test_named_uses_are_systems():
    """Test that an element, an interaction, and a system are each a `BaseSystem`."""
    components = [Element('ball', states={'x': 1.0}), Interaction('gravity'), System('world')]
    assert all(isinstance(component, BaseSystem) for component in components)


def test_generic_composite():
    """Test that a system of components is a `BaseSystem` whose tags come from its components."""
    ball = Element('ball', states={'x': 10.0})
    gravity = Interaction('gravity', constants={'g': 9.81}, laws=_fall_under_gravity)
    system = System(components=[ball, gravity])
    assert isinstance(system, BaseSystem)
    assert system.get_tags() == System(components=[ball, gravity]).get_tags()
    trajectory = system.prepare().simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('ball.x')[-1], 10.0 - 9.81 / 2, rtol=1e-4)


def test_one_list_of_components():
    """Test that a system takes its elements, interactions, and nested systems in one list of components."""
    ball = Element('ball', states={'x': 10.0})
    gravity = Interaction('gravity', constants={'g': 9.81}, laws=_fall_under_gravity)
    system = System(components=[ball, gravity])
    assert not {'elements', 'interactions', 'systems'} & set(system.get_params(deep=False))
    with pytest.raises(TypeError, match='elements'):
        System(elements=[ball], interactions=[gravity])


def test_constants_of_a_component_are_params():
    """Test that the constants of a component inside a system are params reached through its label."""
    gravity = Interaction('gravity', constants={'g': 9.81}, laws=_fall_under_gravity)
    system = System(components=[Element('ball', states={'x': 10.0}), gravity]).set_params(gravity__g=1.62)
    assert system.get_params()['gravity__g'] == 1.62


def test_system_holds_components_of_every_kind():
    """Test that a system accepts elements, interactions, and nested systems in one list."""
    ball = Element('ball', states={'x': 10.0})
    gravity = Interaction('gravity', constants={'g': 9.81}, laws=_fall_under_gravity)
    world = System('world', components=[ball, gravity])
    system = System(components=[world, Element('stone', states={'y': 1.0})]).prepare()
    assert 'world/ball.x' in system.states_
    assert 'stone.y' in {*system.states_, *system.constants_}
