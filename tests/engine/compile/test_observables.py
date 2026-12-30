"""Test the `_observables` module of `skcomplex.engine.compile`."""

import dataclasses
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import Expression, I, exp

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, UpdateTerm
from skcomplex.components.laws.utils import distributed_delay, inverse_helmholtz, reduction, step
from skcomplex.components.spaces import LatticeSpace, NetworkSpace
from skcomplex.engine._utils import symbol
from skcomplex.engine.backends import NumpyBackend
from skcomplex.engine.compile._observables import ObservableEvaluator
from skcomplex.engine.compile._operator_compiler import OperatorCompiler
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import MesaSolver
from skcomplex.errors import RoleError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role

from ...conftest import (
    GrowthInteraction,
    HoldingElement,
    _boids,
    _gray_scott,
    _horizon,
    _ideal_gas,
    _ising,
    _logistic_growth,
    _logistic_map,
    _lorenz,
    _lotka_volterra,
    _poisson_process,
    _schelling,
    _sir,
    _total,
    _two_populations,
    _vicsek,
)
from .conftest import phase_system

FIELD_WEIGHTS = np.ones((4, 4)) - np.eye(4)


def _get_name(builder: Callable[..., object]) -> str:
    """Return the name of a builder, that of its function for a partial one."""
    function = builder.func if isinstance(builder, partial) else builder
    return function.__name__.strip('_')


BUILDERS = [
    pytest.param(builder, observables, id=_get_name(builder))
    for builder, observables in (
        (_logistic_growth, (Observable('size', group='population', variable='x', kind='sum'),)),
        (_lotka_volterra, (Observable('prey_size', group='prey', variable='x', kind='sum'),)),
        (partial(_logistic_map, x=[0.2, 0.3, 0.4]), (Observable('mean_x', group='map', variable='x'),)),
        (_sir, (Observable('infected', group='I', variable='x', kind='sum'),)),
        (_lorenz, (Observable('mean_x', group='lorenz', variable='x'),)),
        (_poisson_process, (Observable('events', group='counters', variable='count', kind='sum'),)),
        (_ising, (Observable('magnetization', group='spins', variable='spin'),)),
        (_ideal_gas, ()),
        (_boids, ()),
        (_schelling, ()),
        (_vicsek, ()),
        (_gray_scott, (Observable('mean_u', group='cells', variable='u'),)),
    )
]


def _rule(label, laws):
    """Return a one-off interaction of an element whose laws are a function of its namespace."""
    return Interaction(f'{label}_rule', laws=lambda s: laws(s.get_value(label)))


def _save(agent, system):
    """Add one to the wealth of an agent."""
    del system
    agent.wealth += 1


def _keep(agent, system):
    """Keep the wealth of an agent."""
    del system
    agent.wealth = agent.wealth


def _growing(*elements, interactions=(), label='system'):
    """Return a system of populations, each growing at the rate 0."""
    growth = [GrowthInteraction(f'{element.label}_growth', target=element.label) for element in elements]
    return System(label, components=[*list(elements), *growth, *interactions])


def _road_energy(s: SimpleNamespace) -> Expression:
    """Return the energy of the tire of a car on a road that steps up at a time."""
    return s.tire.kt * (s.car.y - step(s.t, s.tire.at, s.tire.height)) ** 2 / 2


def _road_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rise of a car towards a road that steps up at a time."""
    return [
        DynamicLaw(
            target=s.get_value('car.y'),
            rate=s.get_value('kt')
            * (step(s.get_value('time'), s.get_value('at'), s.get_value('height')) - s.get_value('car.y')),
        ),
    ]


def _road_step() -> System:
    """Return a car that rises towards a road step, with the energy of its tire, which reads the time, observed."""
    tire = Interaction(
        'tire',
        constants={'kt': 2.0, 'at': 0.5, 'height': 0.1},
        laws=_road_laws,
    )
    return System(
        components=[Element('car', states={'y': 0.0}), tire],
        observables=[Observable('energy', _road_energy)],
    )


def _harvest_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the harvest of the soil at a rate proportional to the number of farmers."""
    return [
        DynamicLaw(
            target=s.get_value('land/soil.x'),
            rate=-0.1 * reduction(1, kind='count', over=s.get_value('village/farmers')) * s.get_value('land/soil.x'),
        ),
    ]


def _tuned_observables(system):
    """Return the observables a system records by default."""
    return list(system.prepare().observables_)


def _composite(system):
    """Return the composite system a system builds."""
    return system.prepare()._get_composite()


def _observed(builder, observables):
    """Return a system with its observables, and the paths of those that laws read at the current state."""
    built = builder(**({'observables': observables} if observables else {}))
    system = _composite(built)
    observables = _tuned_observables(built)
    compiler = PassCompiler(observables=observables).prepare(system)
    if compiler.learning_ is not None:
        pytest.skip('A system that trains a nested system records no observables of its own.')
    compilation = compiler.compilation_
    nodes = {node.path: node for node in compilation.nodes}
    found, blocked = [], set()
    for observable in observables:
        scope = observable.label.rpartition('/')[0]
        group = nodes.get(f'{scope}/{observable.group}' if scope else observable.group)
        agents = group is not None and group.is_agent
        unread = observable.group is not None and (group is None or agents or not isinstance(observable.kind, str))
        if scope in blocked or observable.element is not None or observable.function is not None or unread:
            blocked.add(scope)
            continue
        found.append(observable.label)
    return system, observables, found


class ReadInteraction(Interaction):
    """Rate of a probe at the modulus of the value it reads from a source."""

    def __init__(
        self,
        label: str,
        *,
        probe: Role,
        source: Role,
    ) -> None:
        super().__init__(label)
        self.probe = probe
        self.source = source

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the probe."""
        super()._prepare(context)
        s = context
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.probe}.y'), rate=abs(s.get_value(f'{self.source}.value')))]


def _double(s):
    """Return twice the complex state of the oscillator."""
    return 2 * s.osc.z


def _size(s):
    """Return the modulus of the complex state of the oscillator."""
    return abs(s.osc.z)


class InflowInteraction(Interaction):
    """Inflow into the population of a target at the value of a source."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: Role,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the inflow."""
        super()._prepare(context)
        s = context
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.n'), rate=s.get_value(f'{self.source}.value'))]


def _phase_vector(member):
    """Return the unit complex number of a member's phase."""
    return exp(I * member.theta)


def _modulus(s):
    """Return the modulus of the complex mean field."""
    return abs(s.z)


ORDER = [Observable('z', _phase_vector, group='osc'), Observable('order', _modulus)]


def _share(s):
    """Return the share of the first population in the total."""
    return s.a.n / s.total


def _volume(s):
    """Return twice the population of the market."""
    return 2 * s.a.n


def _herd(s):
    """Return the symbol of a group member, outside a reduction."""
    return s.herd.n


def _timed(s):
    """Return the population times the time."""
    return s.a.n * s.t


def _member_timed(member):
    """Return a member's population plus the time."""
    return member.n + member.t


def _local_field_energy(member):
    """Return a member's state times the weighted total of the states of the others."""
    return member.x * reduction(member.x, weights=FIELD_WEIGHTS)


def _deviation(member):
    """Return a member's deviation from the group mean."""
    return member.x - reduction(member.x, kind='mean')


def _deviation_from_other(member):
    """Return a member's state minus the mean of a symbol that is not one of its group."""
    return member.x - reduction(member.x, kind='mean', over=symbol('elsewhere'))


def _perceived(s):
    """Return the stock of an element smoothed over its perception time."""
    return distributed_delay(s.n, conserved=False, time=s.perception_time)


def _smoothed_population(s):
    """Return the population smoothed over one unit of time."""
    return distributed_delay(s.n, conserved=False, time=1.0)


def _oscillators():
    """Return oscillators whose order parameter `ORDER` builds from a complex mean."""
    oscillators = Element(
        'osc',
        states={'theta': np.linspace(0, 1, 50)},
        constants={'omega': np.linspace(0.5, 1.5, 50), 'n_members': 50},
    )
    return System(
        components=[oscillators, _rule('osc', lambda o: [DynamicLaw(target=o.theta, rate=o.omega)])],
    )


def _decaying_group(*observables, until=0.0):
    """Return the trajectory of a decaying group of 4 members with observables until a time."""
    group = Element('u', states={'x': np.arange(1.0, 5.0)}, constants={'n_members': 4})
    system = System(components=[group, _rule('u', lambda u: [DynamicLaw(target=u.x, rate=-u.x)])])
    return (
        system.set_params(observables=list(observables))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + 0.5 / 2, 0.5))
    )


@pytest.mark.slow
@pytest.mark.parametrize(('builder', 'observables'), BUILDERS)
def test_reductions_agree_with_observables(builder, observables):
    """Test that laws reading a system's observables at a state read the values the observable evaluator records."""
    observed, observables, paths = _observed(builder, observables)
    if OperatorCompiler._contains_operator(observed):
        pytest.skip('An operator system cannot share a co-simulation with classical readers.')
    if str(PassCompiler().prepare(observed).apply().problem_.form) == 'static solution':
        pytest.skip('A static system has no time axis, so rate laws of a continuous system cannot read its values.')
    if not paths:
        pytest.skip('The system has no observable that laws read at the current state.')
    observed.label = 'system'
    probes = [Element(f'probe_{index}', constants={'y': 0.0}) for index in range(len(paths))]
    readers = [
        ReadInteraction(f'read_{index}', probe=f'probe_{index}', source=f'system/{path}')
        for index, path in enumerate(paths)
    ]
    nested = [dataclasses.replace(observable, label=f'system/{observable.label}') for observable in observables]
    system = System(components=[*probes, *readers, observed])
    problem = PassCompiler(backend=NumpyBackend(), observables=nested).prepare(system).apply().problem_
    reading = next((item.problem for item in problem.partitions if 'probe_0' in item.owners), problem)
    x, p = problem.initial_state, problem.initial_constants
    rates = reading.drift(0.0, x, p)
    frame = x if problem.algebraic is None else problem.algebraic(0.0, x, p)
    recorded = ObservableEvaluator(problem).prepare().evaluate(0.0, frame, p, agents_of=lambda group: [])
    for index, path in enumerate(paths):
        value = rates[problem.states.get_entry(f'probe_{index}.y').start]
        assert value == pytest.approx(abs(recorded[f'system/{path}']), rel=1e-12, abs=1e-12)


def test_laws_read_an_observable_of_time():
    """Test that a law reads an observable written with the time of the system, as the evaluator records it."""
    observed = _composite(_road_step())
    observed.label = 'system'
    observables = [dataclasses.replace(item, label=f'system/{item.label}') for item in _tuned_observables(_road_step())]
    reader = ReadInteraction('read', probe='probe', source='system/energy')
    system = System(components=[Element('probe', states={'y': 0.0}), reader, observed])
    problem = PassCompiler(backend=NumpyBackend(), observables=observables).prepare(system).apply().problem_
    reading = next((item.problem for item in problem.partitions if 'probe' in item.owners), problem)
    x, p = problem.initial_state, problem.initial_constants
    rates = reading.drift(1.0, x, p)
    recorded = ObservableEvaluator(problem).prepare().evaluate(1.0, x, p, agents_of=lambda group: [])
    assert recorded['system/energy'] > 0
    assert rates[problem.states.get_entry('probe.y').start] == pytest.approx(recorded['system/energy'], rel=1e-12)


def test_function_observable_reads_the_names_of_its_own_system():
    """Test that a function observable of a nested system reads its values by their names within that system."""
    system = _composite(_ising(shape=4, random_state=0))
    observables = _tuned_observables(_ising(shape=4, random_state=0))
    alone = PassCompiler(backend=NumpyBackend(), observables=observables).prepare(system).apply().problem_
    expected = ObservableEvaluator(alone).prepare().evaluate(0.0, alone.initial_state, alone.initial_constants)
    system.label = 'system'
    nested = [dataclasses.replace(item, label=f'system/{item.label}') for item in observables]
    problem = (
        PassCompiler(backend=NumpyBackend(), observables=nested).prepare(System(components=[system])).apply().problem_
    )
    recorded = ObservableEvaluator(problem).prepare().evaluate(0.0, problem.initial_state, problem.initial_constants)
    assert recorded['system/energy'] == pytest.approx(expected['energy'])


class MixedReductionInteraction(Interaction):
    """Rate that reads a reduction of agents mixed with other symbols."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        first: Role,
        second: Role,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.first = first
        self.second = second

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a rate that reads the reduction the interaction tests."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x'),
                rate=reduction(s.get_value(f'{self.first}.wealth') + s.get_value(f'{self.second}.wealth')),
            ),
        ]


class ForeignReductionInteraction(Interaction):
    """Rate that reduces agents with a state of a single element."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        first: Role,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.first = first

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a rate that reduces the wealth of the agents times the target."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x'),
                rate=reduction(s.get_value(f'{self.first}.wealth') * s.get_value(f'{self.target}.x')),
            ),
        ]


def _village(interaction):
    """Return a land and a village of two agent groups, coupled by an interaction."""
    village = System(
        'village',
        components=[
            Element('a', constants={'wealth': 1.0, 'n_members': 2}),
            Element('b', constants={'wealth': 1.0, 'n_members': 2}),
            _rule('a', lambda a: [DynamicLaw(target=a, update=_keep)]),
            _rule('b', lambda b: [DynamicLaw(target=b, update=_keep)]),
        ],
    )
    land = System('land', components=[Element('soil', states={'x': 1.0})])
    return System(components=[interaction, land, village])


def test_held_reduction_reads_one_group():
    """Test that a reduction of the agents of two groups is reported as a role error."""
    interaction = MixedReductionInteraction('mix', target='land/soil', first='village/a', second='village/b')
    (issue,) = PassCompiler().prepare(_village(interaction)).report_.errors
    assert issue.error is RoleError
    assert 'village/a and village/b' in issue.message


def test_held_reduction_reads_only_agents():
    """Test that a reduction of agents that reads a state of a single element names the symbol it cannot read."""
    interaction = ForeignReductionInteraction('foreign', target='land/soil', first='village/a')
    (issue,) = PassCompiler().prepare(_village(interaction)).report_.errors
    assert issue.code == 'reduction'
    assert 'x_land_soil' in issue.message


def _field_streamfunction(s):
    """Return the streamfunction of a site, the inversion of its vorticity with walls at rest."""
    return inverse_helmholtz(s.u, 0, ('fixed', 0))


def _field_values(values):
    """Return the values of every site."""
    return np.array(values)


def test_observable_evaluator_lowers_field_operators():
    """Test that an observable of a field applies a field inversion at every site, as a law of the field would."""
    values = np.sin(np.pi * np.arange(1, 9) / 9)
    field = Element('field', constants={'u': values}, space=LatticeSpace(8, boundary={'u': ('fixed', 0)}))
    observable = Observable('psi', _field_streamfunction, group='field', kind=_field_values)
    problem = PassCompiler(observables=[observable]).prepare(System(components=[field])).apply().problem_
    evaluator = ObservableEvaluator(problem).prepare()
    psi = evaluator.evaluate(0.0, problem.initial_state, problem.initial_constants)['psi']
    stencil = np.diff(np.concatenate([[0.0], psi, [0.0]]), 2)
    np.testing.assert_allclose(stencil, values, atol=1e-12)


def _scaled_streamfunction(s):
    """Return the streamfunction of a site times the constant `k` of the interaction `scale`."""
    return s.scale.k * inverse_helmholtz(s.u, 0, ('fixed', 0))


def test_field_observable_with_an_operator_reads_the_constants_of_an_interaction():
    """Test that an observable of a field that applies an operator reads `s.scale.k` and follows `set_params`."""
    values = np.sin(np.pi * np.arange(1, 9) / 9)
    field = Element('field', states={'u': values}, space=LatticeSpace(8, boundary={'u': ('fixed', 0)}))
    scale = Interaction(
        'scale',
        constants={'k': 2.0},
        laws=lambda s: [DynamicLaw(target=s.get_value('field.u'), rate=0 * s.get_value('k'))],
    )
    observable = Observable('psi', _scaled_streamfunction, group='field', kind=_field_values)
    system = System(components=[field, scale], observables=[observable])
    for k in (2.0, 3.0):
        psi = system.set_params(scale__k=k).prepare().simulate(horizon=0).get_values('psi')[0]
        stencil = np.diff(np.concatenate([[0.0], psi, [0.0]]), 2)
        np.testing.assert_allclose(stencil, k * values, atol=1e-12)


class ScaleInteraction(Interaction):
    """Interaction that holds one scale `k` per member of its target and changes nothing."""

    def __init__(self, label, *, target: Role, k: Annotated[object, PerMember('target')] = 1.0):
        super().__init__(label)
        self.target = target
        self.k = k

    def _prepare(self, context):
        """Set a rate of zero that reads the scale of every member."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.u'), rate=0 * context.get_value('k'))]


def _member_scaled(s):
    """Return the value of a member times its own scale `k` of the interaction `scale`."""
    return s.u * s.scale.k


def _member_scaled_streamfunction(s):
    """Return the streamfunction of a site times its own scale `k` of the interaction `scale`."""
    return s.scale.k * inverse_helmholtz(s.u, 0, ('fixed', 0))


def test_group_observable_reads_a_constant_per_member_of_an_interaction():
    """Test that an observable of a group reads its own value of a constant per member, and follows it."""
    group = Element('field', states={'u': [1.0, 2.0, 3.0]}, constants={'n_members': 3})
    observable = Observable('scaled', _member_scaled, group='field', kind=_field_values)
    system = System(components=[group, ScaleInteraction('scale', target='field', k=[1.0, 2.0, 3.0])])
    system.set_params(observables=[observable])
    assert system.prepare().simulate(horizon=0).get_values('scaled')[0].tolist() == [1.0, 4.0, 9.0]
    system.set_params(scale__k=[3.0, 2.0, 1.0])
    assert system.prepare().simulate(horizon=0).get_values('scaled')[0].tolist() == [3.0, 4.0, 3.0]


def test_field_observable_with_an_operator_reads_a_constant_per_member_of_an_interaction():
    """Test that an observable of a field that applies an operator reads the scale of every site, and follows it."""
    values = np.sin(np.pi * np.arange(1, 9) / 9)
    field = Element('field', states={'u': values}, space=LatticeSpace(8, boundary={'u': ('fixed', 0)}))
    observable = Observable('psi', _member_scaled_streamfunction, group='field', kind=_field_values)
    system = System(components=[field, ScaleInteraction('scale', target='field', k=np.ones(8))])
    system.set_params(observables=[observable])
    unscaled = system.prepare().simulate(horizon=0).get_values('psi')[0]
    scales = np.arange(1.0, 9.0)
    scaled = system.set_params(scale__k=scales).prepare().simulate(horizon=0).get_values('psi')[0]
    np.testing.assert_allclose(scaled, scales * unscaled, atol=1e-12)


def test_observable_evaluator_get_held_reductions_of():
    """Test `ObservableEvaluator._get_held_reductions_of` on a small case."""
    village = System(
        'village',
        components=[
            Element('farmers', constants={'wealth': 0.0, 'n_members': 3}),
            _rule('farmers', lambda farmers: [DynamicLaw(target=farmers, update=_save)]),
        ],
    )
    harvest = Interaction(
        'harvest',
        laws=_harvest_laws,
    )
    land = System('land', components=[Element('soil', states={'x': 1.0})])
    system = System(components=[harvest, land, village])
    problem = PassCompiler().prepare(system).apply().problem_
    assert [path for path, _ in ObservableEvaluator._get_held_reductions_of(problem)] == ['village/farmers_count']


def test_complex_observable_is_complex():
    """Test that an observable of a complex state is complex, and the observable of its modulus is real."""
    observables = [Observable('double', _double), Observable('size', _size)]
    trajectory = (
        phase_system(z=3 + 4j, omega=0.0)
        .set_params(observables=observables)
        .prepare()
        .simulate(horizon=_horizon(0.5, 0.5))
    )
    assert trajectory.get_values('double')[0] == 6 + 8j
    assert trajectory.get_values('size')[0] == 5.0


def test_order_parameter_every_frame():
    """Test that the modulus of the mean of exp(i theta) is recorded at every frame between 0 and 1."""
    trajectory = _oscillators().set_params(observables=ORDER).prepare().simulate(horizon=_horizon(10, 0.5))
    order = trajectory.get_values('order')
    assert order.shape == (21,)
    assert np.all((order >= 0) & (order <= 1))
    expected = np.abs(np.exp(1j * np.asarray(trajectory.get_values('osc.theta'))).mean(axis=1))
    assert np.allclose(order, expected)


def test_expression_observable_of_elements():
    """Test that a system observable combines symbols of single elements and earlier observables."""
    observables = [Observable('total', _total), Observable('share', _share)]
    trajectory = _two_populations().set_params(observables=observables).prepare().simulate(horizon=_horizon(1, 0.5))
    assert np.allclose(trajectory.get_values('total'), trajectory.get_values('a.n') + trajectory.get_values('b.n'))
    assert np.allclose(trajectory.get_values('share'), trajectory.get_values('a.n') / trajectory.get_values('total'))


def test_observable_by_subsystem_path():
    """Test that an observable of a subsystem is recorded under the subsystem's path."""
    system = System(components=[_growing(HoldingElement('a', n=3.0), label='market')]).prepare()
    trajectory = (
        system.set_params(observables=[Observable('market/volume', _volume)]).prepare().simulate(horizon=np.arange(3.0))
    )
    assert trajectory.get_values('market/volume').tolist() == [6.0, 6.0, 6.0]


def test_agent_reduction_read_by_other_partition():
    """Test that the mean wealth of agents is recorded and read by an ODE in another partition."""
    savers = Element('savers', states={'wealth': 1.0}, constants={'n_members': 4})
    village = System(
        'village',
        components=[savers, _rule('savers', lambda a: [DynamicLaw(target=a, update=_save)])],
    )
    system = System(
        components=[
            InflowInteraction('inflow', target='land/soil', source='village/mean_wealth'),
            village,
            _growing(HoldingElement('soil', n=0.0), label='land'),
        ],
    )
    observables = [Observable('village/mean_wealth', group='savers', variable='wealth')]
    trajectory = system.set_params(observables=observables).prepare().simulate(horizon=np.arange(3.0))
    assert trajectory.get_values('village/mean_wealth').tolist() == [1.0, 2.0, 3.0]
    assert trajectory.get_values('land/soil.n')[-1] == pytest.approx(2.0 + 3.0)


def test_observable_read_in_one_form_is_lowered():
    """Test that a law reading a symbolic observable of a system with one form reads it at the current state."""
    system = _growing(
        HoldingElement('herd', n=[1.0, 2.0, 6.0], n_members=3),
        HoldingElement('soil', n=1.0),
        interactions=[InflowInteraction('inflow', target='soil', source='mean_n')],
    )
    observables = [Observable('mean_n', group='herd', variable='n')]
    trajectory = system.set_params(observables=observables).prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values('soil.n')[-1] == pytest.approx(trajectory.get_values('soil.n')[0] + 3.0)


def test_observable_of_a_member_symbol_outside_a_reduction_is_rejected():
    """Test that an observable using a group member's symbol outside a reduction is rejected."""
    system = _growing(HoldingElement('herd', n=1.0, n_members=3)).prepare()
    with pytest.raises(AttributeError, match='herd'):
        system.set_params(observables=[Observable('bad', _herd)]).prepare().simulate(horizon=1)


def test_simulation_checks_its_observables():
    """Test that a run rejects an observable whose expression is a lambda before compiling."""
    system = _growing(HoldingElement('a', n=1.0)).prepare()
    with pytest.raises(ValidationError, match="'total'"):
        system.set_params(observables=[Observable('total', lambda s: s.a.n)]).prepare().simulate(horizon=1)


def test_observables_read_time():
    """Test that system observables and member expressions of reductions read the time as `s.t`."""
    system = _growing(HoldingElement('a', n=2.0), HoldingElement('herd', n=[1.0, 3.0], n_members=2))
    observables = [Observable('timed', _timed), Observable('member_timed', _member_timed, group='herd')]
    trajectory = system.set_params(observables=observables).prepare().simulate(horizon=np.arange(3.0))
    assert trajectory.get_values('timed').tolist() == [0.0, 2.0, 4.0]
    assert trajectory.get_values('member_timed').tolist() == [2.0, 3.0, 4.0]


def test_observable_reads_weighted_reduction_of_its_members():
    """Test that a member expression with a weighted total gives the local field energy at every frame."""
    trajectory = _decaying_group(Observable('energy', _local_field_energy, group='u', kind='sum'), until=2)
    x = np.asarray(trajectory.get_values('u.x'))
    np.testing.assert_allclose(
        trajectory.get_values('energy'),
        np.einsum('fi,ij,fj->f', x, FIELD_WEIGHTS, x),
        rtol=1e-12,
    )


def test_observable_reads_plain_reduction_of_its_members():
    """Test that a member expression with a plain mean gives the variance of the group at every frame."""
    trajectory = _decaying_group(Observable('spread', _deviation, group='u', kind='var'), until=2)
    np.testing.assert_allclose(
        trajectory.get_values('spread'),
        np.asarray(trajectory.get_values('u.x')).var(axis=1),
        rtol=1e-12,
    )


def test_observable_rejects_reduction_over_another_group():
    """Test that a reduction over a group other than the observable's raises the role error of laws."""
    with pytest.raises(RoleError, match=r'observable other reads a group other than u'):
        _decaying_group(Observable('other', _deviation_from_other, group='u', kind='sum'))


def test_observable_of_an_element_records_its_expression_with_delays():
    """Test that an observable of an element's expression records it under the element and reads its delays."""
    observed = Observable('perceived', _perceived, element='tank')
    tank = Element('tank', states={'n': 1.0}, constants={'perception_time': 2.0})
    system = System(
        components=[tank, _rule('tank', lambda n: [DynamicLaw(target=n.n, rate=2.0 - _perceived(n))])],
    )
    trajectory = system.set_params(observables=[observed]).prepare().simulate(horizon=_horizon(4, 0.5))
    perceived = trajectory.get_values('tank.perceived')
    np.testing.assert_allclose(perceived, trajectory.get_values('tank_rule.smoothing_delay1_0')[:, 0])
    assert perceived[0] == pytest.approx(1.0)
    assert perceived[-1] > perceived[0]


def test_observable_of_an_element_rejects_a_delay_no_law_uses():
    """Test that observing a delay that no law of the system reads raises an error that names the observable."""
    observed = Observable('smoothed', _smoothed_population, element='rabbits')
    with pytest.raises(ValidationError, match=r'rabbits\.smoothed'):
        _growing(HoldingElement('rabbits', n=2.0)).set_params(observables=[observed]).prepare().simulate(horizon=1)


class SpringInteraction(Interaction):
    """Spring `x'' = -x` of the element it binds."""

    def __init__(self, label, *, target: Role = 'mass'):
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=-x)]


def _spring_energy(s):
    """Return the energy `(x'^2 + x^2) / 2` of the mass."""
    return (s.mass.x.diff(s.t) ** 2 + s.mass.x**2) / 2


def _spring_jerk(s):
    """Return the third derivative of the position, which no law reads."""
    return s.mass.x.diff(s.t, 3)


def test_observable_reads_the_derivative_of_a_plain_element():
    """Test that an observable reads `x'` of a plain element as `s.mass.x.diff(s.t)`, so the energy is conserved."""
    system = System(components=[Element('mass', states={'x': 1.0}), SpringInteraction('spring')])
    trajectory = (
        system.set_params(observables=[Observable('energy', _spring_energy)])
        .prepare()
        .simulate(horizon=_horizon(3, 0.5))
    )
    np.testing.assert_allclose(trajectory.get_values('energy'), 0.5, rtol=1e-3)


def test_observable_of_a_derivative_the_system_does_not_hold_raises():
    """Test that an observable of a derivative that no law reads raises an error that names it."""
    system = System(components=[Element('mass', states={'x': 1.0}), SpringInteraction('spring')])
    with pytest.raises(ValidationError, match=r"mass\.x'''"):
        system.set_params(observables=[Observable('jerk', _spring_jerk)]).prepare().simulate(horizon=1.0)


def _member_energy(member):
    """Return the energy `(x'^2 + x^2) / 2` of one mass."""
    return (member.x.diff(member.t) ** 2 + member.x**2) / 2


def _member_speed(member):
    """Return the speed `|x'|` of one mass."""
    return abs(member.x.diff(member.t))


def _springs():
    """Return masses on springs that start at rest at different places."""
    masses = Element('masses', states={'x': [1.0, 2.0, 3.0]}, constants={'n_members': 3})
    return System(components=[masses, SpringInteraction('spring', target='masses')])


def test_reduction_over_members_reads_their_derivatives():
    """Test that the mean energy of masses on springs reads `x'` of every mass, so it is conserved."""
    observable = Observable('energy', _member_energy, group='masses', kind='mean')
    trajectory = _springs().set_params(observables=[observable]).prepare().simulate(horizon=_horizon(3, 0.5))
    np.testing.assert_allclose(trajectory.get_values('energy'), 7 / 3, rtol=1e-3)


def test_laws_read_a_reduction_of_the_derivatives_of_members():
    """Test that a law reads the mean speed of masses as the evaluator records it, which is not zero."""
    observed = _springs()
    observed.label = 'system'
    observables = [Observable('system/speed', _member_speed, group='masses', kind='mean')]
    reader = ReadInteraction('read', probe='probe', source='system/speed')
    system = System(components=[Element('probe', states={'y': 0.0}), reader, observed])
    problem = PassCompiler(backend=NumpyBackend(), observables=observables).prepare(system).apply().problem_
    reading = next((item.problem for item in problem.partitions if 'probe' in item.owners), problem)
    x, p = problem.initial_state, problem.initial_constants
    x[problem.states.get_entry('system/masses.x_d1').start :][:3] = [1.0, -2.0, 0.5]
    rates = reading.drift(0.0, x, p)
    recorded = ObservableEvaluator(problem).prepare().evaluate(0.0, x, p, agents_of=lambda group: [])
    assert recorded['system/speed'] == pytest.approx(3.5 / 3, rel=1e-12)
    assert rates[problem.states.get_entry('probe.y').start] == pytest.approx(3.5 / 3, rel=1e-12)


def _age(s):
    """Return the age of a good."""
    return s.age


def test_reductions_over_a_grown_group_read_only_its_members():
    """Test that a network that gains one node per step counts and sums its nodes, not the spare rows of the group."""
    goods = Element('goods', states={'age': 1.0}, space=NetworkSpace(nx.empty_graph(3)))
    request = {'independent': True, 'one': True}
    growth = Interaction(
        'growth',
        laws=lambda s: [UpdateTerm(None, 1.0, request='add-node', request_params=request)],
    )
    observables = [
        Observable('count', group='goods', kind='count'),
        Observable('total', group='goods', variable='age', kind='sum'),
        Observable('aged', _age, group='goods', kind='count'),
    ]
    trajectory = (
        System(components=[goods, growth], random_state=0, observables=observables).prepare().simulate(horizon=4)
    )
    for name in ('count', 'total', 'aged'):
        assert trajectory.get_values(name).tolist() == [3.0, 4.0, 5.0, 6.0, 7.0]


def _dragged(s):
    """Return the value of a member times the constant `k` of the interaction `drag`."""
    return s.x * s.drag.k


def _drag_system(*interactions):
    """Return a group of 3 members that a drag of rate `k = 2` slows, with the observable `dragged`."""
    group = Element('u', states={'x': [1.0, 2.0, 3.0]}, constants={'n_members': 3})
    drag = Interaction(
        'drag',
        constants={'k': 2.0},
        laws=lambda s: [DynamicLaw(target=s.get_value('u.x'), rate=0 * s.get_value('k'))],
    )
    observables = [Observable('dragged', _dragged, group='u', kind='sum')]
    return System(
        components=[group, Element('probe', states={'y': 0.0}), drag, *interactions],
        observables=observables,
    )


def test_group_observable_reads_the_constants_of_an_interaction():
    """Test that an observable of the members of a group reads `s.drag.k` beside their values, and follows it."""
    system = _drag_system()
    assert system.prepare().simulate(horizon=0).get_values('dragged').tolist() == [12.0]
    assert system.set_params(drag__k=3.0).prepare().simulate(horizon=0).get_values('dragged').tolist() == [18.0]


def test_law_reads_a_group_observable_of_the_constants_of_an_interaction():
    """Test that a law reads an observable of a group that reads a constant of an interaction, as recorded."""
    problem = (
        _drag_system(ReadInteraction('read', probe='probe', source='dragged')).prepare().simulate(horizon=0).problem
    )
    x, p = problem.initial_state, problem.initial_constants
    reading = next((item.problem for item in problem.partitions if 'probe' in item.owners), problem)
    assert reading.drift(0.0, x, p)[problem.states.get_entry('probe.y').start] == pytest.approx(12.0)


def _leave(agent, system):
    """Leave an agent as it is."""
    del agent, system


def test_agent_group_observable_reads_the_constants_of_an_interaction():
    """Test that an observable of the agents of a group reads `s.drag.k` beside their values, and follows it."""
    group = Element('u', states={'x': [1.0, 2.0, 3.0]}, constants={'n_members': 3})
    drag = Interaction(
        'drag',
        constants={'k': 2.0},
        laws=lambda s: [DynamicLaw(target=s.get_value('u'), update=_leave)],
    )
    system = System(
        components=[group, drag],
        observables=[Observable('dragged', _dragged, group='u', kind='sum')],
        solver=MesaSolver(),
    )
    assert system.prepare().simulate(horizon=0).get_values('dragged').tolist() == [12.0]
    assert system.set_params(drag__k=3.0).prepare().simulate(horizon=0).get_values('dragged').tolist() == [18.0]
