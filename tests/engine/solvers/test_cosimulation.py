"""Test co-simulation: partitioning, held inputs, held reductions, agent inputs, scheduling, and convergence."""

from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import neighbors, reduction
from skcomplex.components.spaces import LatticeSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.compile._observables import ObservableEvaluator
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import (
    BaseSolver,
    CoSimulationSolver,
    MetropolisSolver,
    ScipyODESolver,
    SystemView,
)
from skcomplex.enums import FormKind
from skcomplex.errors import IncompatibleLawsError, SolverError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable

from ...conftest import (
    _exponential_growth_laws,
    _horizon,
    _logistic_growth_laws,
    _mortality_laws,
    _predation_laws,
)


def breed(agent, system):
    """Create one offspring of an agent."""
    del system
    agent.create()


def observe(agent, system):
    """Record the soil an agent sees at the last synchronisation point."""
    agent.seen = system.inputs['land/soil.x']


def tend(system):
    """Do nothing for the whole system."""
    del system


def _rule(label, target, rule):
    """Return a one-off interaction that runs a rule on every member of a group."""
    return Interaction(label, roles={'target': target}, laws=lambda s: [DynamicLaw(target=s.target, update=rule)])


def _population(label: str, x: float = 1.0) -> Element:
    """Return a population of the size `x`."""
    return Element(label, states={'x': x})


def _growth(target: str, r: float = 1.0) -> Interaction:
    """Return the exponential growth `growth` of a population at the rate `r`."""
    return Interaction('growth', roles={'target': target}, constants={'r': r}, laws=_exponential_growth_laws)


def _cobweb_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next price `(a - c - d * price) / b`, at which demand buys the supply of the last price."""
    return [DynamicLaw(target=s.target.price, update=(s.a - s.c - s.d * s.target.price) / s.b)]


def _cobweb(target: str) -> Interaction:
    """Return the cobweb map `cobweb` of the price of a market."""
    params = {'a': 10.0, 'b': 2.0, 'c': 1.0, 'd': 1.0}
    return Interaction('cobweb', roles={'target': target}, constants=params, laws=_cobweb_laws)


def _stock_growth_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the logistic growth `n' = r n (1 - n / K)` of a stock."""
    stock = s.get_value('stock.n')
    return [DynamicLaw(target=stock, rate=s.get_value('r') * stock * (1 - stock / s.get_value('K')))]


def _harvest_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the harvest `-effort * N * n` of a stock by the `N` members of the harvesters."""
    stock = s.get_value('land/stock.n')
    return [
        DynamicLaw(
            target=stock,
            rate=-s.get_value('effort') * reduction(1, kind='count', over=s.get_value('village/farmers')) * stock,
        ),
    ]


def catch(agent: AgentViewProtocol, system: SystemView) -> None:
    """Add the effort times the stock at the last synchronisation point to the wealth of a farmer."""
    agent.wealth += system.constants['harvest.effort'] * float(system.inputs.get('land/stock.n', 0.0))


def _harvesting(
    n_farmers: int = 10,
    effort: float = 0.05,
    r: float = 1.0,
    K: float = 1000.0,
    solver: BaseSolver | str = 'auto',
) -> System:
    """Return the stock of the ODE subsystem `land` that the farmer agents of the subsystem `village` harvest."""
    land = System(
        'land',
        components=[
            Element('stock', states={'n': K}),
            Interaction('growth', constants={'r': r, 'K': K}, laws=_stock_growth_laws),
        ],
    )
    village = System(
        'village',
        components=[
            Element('farmers', states={'wealth': 0.0}, constants={'n_members': n_farmers}),
            _rule('catch', 'farmers', catch),
        ],
    )
    harvest = Interaction(
        'harvest',
        constants={'effort': effort},
        laws=_harvest_laws,
    )
    return System(components=[harvest, land, village], solver=solver)


def _counting(label, target, source):
    """Return a one-off interaction whose rate is the number of members of a group, `dn/dt = count(source)`."""
    return Interaction(
        label,
        roles={'target': target, 'source': source},
        laws=lambda s: [
            DynamicLaw(target=s.get_value(f'{target}.x'), rate=reduction(1, kind='count', over=s.get_value(source))),
        ],
    )


def _wealth(label, target, source, kind='sum'):
    """Return a one-off interaction whose rate reduces the wealth of a group, such as `dn/dt = sum(source.wealth)`."""
    return Interaction(
        label,
        roles={'target': target, 'source': source},
        laws=lambda s: [
            DynamicLaw(target=s.get_value(f'{target}.x'), rate=reduction(s.get_value(f'{source}.wealth'), kind)),
        ],
    )


def _farmers(size, label='farmers'):
    """Return a village of idle farmers who record the soil they see."""
    return System(
        'village',
        components=[
            Element(label, states={'wealth': 1.0, 'seen': 0.0}, constants={'n_members': size}),
            _rule('observe', label, observe),
        ],
    )


def _lotka_volterra(solver='auto'):
    """Return a Lotka-Volterra system split into a prey and a predator subsystem."""
    return System(
        components=[
            Interaction(
                'hunt',
                roles={'predator': 'predators/foxes', 'prey': 'prey/rabbits'},
                constants={'a': 0.4, 'b': 0.1},
                laws=_predation_laws,
            ),
            System(
                'prey',
                components=[
                    _population('rabbits', 40.0),
                    Interaction(
                        'growth',
                        roles={'target': 'rabbits'},
                        constants={'r': 1.1, 'K': 1000.0, 'tau': 0.0},
                        laws=_logistic_growth_laws,
                    ),
                ],
            ),
            System(
                'predators',
                components=[
                    _population('foxes', 9.0),
                    Interaction('death', roles={'target': 'foxes'}, constants={'d': 0.4}, laws=_mortality_laws),
                ],
            ),
        ],
        solver=solver,
    )


def _counting_system(agents=3, solver='auto', village_first=False):
    """Return land and a village of breeders whose count a land rate reads."""
    land = System('land', components=[_population('soil', 0.0)])
    village = System(
        'village',
        components=[Element('farmers', states={'n_members': agents}), _rule('breed', 'farmers', breed)],
    )
    return System(
        components=[
            _counting('accumulate', 'land/soil', 'village/farmers'),
            *([village, land] if village_first else [land, village]),
        ],
        solver=solver,
    )


def _ledger(interaction):
    """Return a ledger tally beside three growing herds, joined by an interaction."""
    return System(
        components=[
            interaction,
            System('ledger', components=[Element('tally', states={'k': 0.0})]),
            System(
                'herds',
                components=[
                    Element('herd', states={'x': [1.0, 2.0, 3.0]}, constants={'n_members': 3}),
                    _growth('herd'),
                ],
            ),
        ],
    )


def test_agents_and_ode_split_into_two_partitions():
    """Test that agents and differential equations in sibling subsystems give an agent and an ODE partition."""
    problem = _harvesting().prepare()._problem
    assert problem.form == FormKind.COUPLED
    assert [(item.name, item.problem.form) for item in problem.partitions] == [
        ('land', FormKind.ODE),
        ('village', FormKind.AGENT),
    ]


def test_laws_join_the_partition_of_their_target():
    """Test that one interaction's rate and system rule join the partitions of their targets, the rate per farmer."""
    tending = Interaction(
        'tend',
        roles={'soil': 'land/soil', 'farmers': 'village/farmers'},
        laws=lambda s: [DynamicLaw(target=s.get_value('land/soil.x'), rate=1.0), DynamicLaw(target=s, update=tend)],
    )
    system = System(
        components=[
            tending,
            System('land', components=[_population('soil', 0.0)]),
            System('village', components=[Element('farmers', states={'wealth': 1.0}, constants={'n_members': 2})]),
        ],
    ).prepare()
    land, village = system._problem.partitions
    assert (land.problem.form, village.problem.form) == (FormKind.ODE, FormKind.AGENT)
    assert [path for path, _ in village.problem.system_rules] == ['tend']
    assert system.simulate(horizon=np.arange(3.0)).get_values('land/soil.x')[-1] == pytest.approx(2 * 2)


def test_mixed_leaf_subsystem_names_itself():
    """Test that a subsystem without children that mixes kinds names itself and suggests splitting it."""
    system = System(
        components=[
            System(
                'economy',
                components=[
                    Element('market', states={'price': 1.0}),
                    _population('herd'),
                    _cobweb('market'),
                    _growth('herd'),
                ],
            ),
        ],
    )
    with pytest.raises(IncompatibleLawsError, match=r'economy: No form takes the laws.*nested system'):
        PassCompiler().prepare(system._get_composite()).apply()


def test_mix_across_subsystems_gives_partitions():
    """Test that a discrete subsystem next to an ODE subsystem gives a discrete and an ODE partition."""
    system = System(
        components=[
            System(
                'market',
                components=[Element('wheat', states={'price': 1.0}), _cobweb('wheat')],
            ),
            System(
                'herd',
                components=[_population('sheep'), _growth('sheep')],
            ),
        ],
    ).prepare()
    assert [item.problem.form for item in system._problem.partitions] == [FormKind.DISCRETE, FormKind.ODE]


def test_held_input_keeps_start_of_interval_value():
    """Test that an ODE reading a count of agents uses its value from the start of the synchronisation interval."""
    system = _counting_system(3, solver=CoSimulationSolver(sync_dt=2)).prepare()
    trajectory = system.simulate(horizon=_horizon(2, 2))
    assert trajectory.get_values('land/soil.x')[-1] == pytest.approx(3 * 2)
    assert trajectory.get_values('village/farmers_count.value').tolist() == [3.0, 12.0]


def test_held_reduction_counts_agents():
    """Test that an ODE law reading the count of 12 agents sees the value 12 until the next synchronisation point."""
    trajectory = _counting_system(12, solver=CoSimulationSolver()).prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values('village/farmers_count.value')[0] == 12
    assert trajectory.get_values('land/soil.x')[-1] == pytest.approx(12)


@pytest.mark.parametrize(('kind', 'expected'), [('sum', 3.0), ('mean', 1.0), ('max', 1.0)])
def test_held_reductions_of_agent_states(kind, expected):
    """Test that laws read the total, the mean, and the largest value of an agent state across partitions."""
    system = System(
        components=[
            _wealth('accumulate', 'land/soil', 'village/farmers', kind),
            System('land', components=[_population('soil')]),
            _farmers(3),
        ],
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values(f'village/farmers_{kind}.value')[0] == expected
    assert trajectory.get_values('land/soil.x')[-1] == pytest.approx(1.0 + expected)


def test_held_reductions_of_one_group_share_an_element():
    """Test that two laws reading the same reduction of agents read one element, and other reductions get their own."""
    system = System(
        components=[
            _wealth('first', 'land/soil', 'village/farmers'),
            _wealth('second', 'land/dust', 'village/farmers'),
            _counting('third', 'land/dust', 'village/farmers'),
            System('land', components=[_population('soil'), _population('dust')]),
            _farmers(3),
        ],
    ).prepare()
    paths = [path for path, _ in ObservableEvaluator._get_held_reductions_of(system._problem)]
    assert paths == ['village/farmers_sum', 'village/farmers_count']


def test_reduction_of_element_group_reads_other_partition():
    """Test that a discrete law reads the total of a group of an ODE partition.

    The total is that of an element group, read at the synchronisation point.
    """
    tally = Interaction(
        'tally',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('ledger/tally.k'), update=reduction(s.get_value('herds/herd.x'))),
        ],
    )
    system = _ledger(tally).prepare()
    trajectory = system.simulate(horizon=np.arange(2.0))
    assert ObservableEvaluator._get_held_reductions_of(system._problem) == []
    assert trajectory.get_values('ledger/tally.k')[-1] == pytest.approx(6.0)


def test_held_observable_reduces_element_group():
    """Test that an observable reducing an element group with a function is held for a role of another partition."""
    copy = Interaction(
        'copy',
        laws=lambda s: [DynamicLaw(target=s.get_value('ledger/tally.k'), update=s.get_value('herds/largest.value'))],
    )
    largest = Observable('herds/largest', group='herd', kind=np.max, variable='x')
    trajectory = _ledger(copy).set_params(observables=[largest]).prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values('herds/largest.value')[0] == 3.0
    assert trajectory.get_values('ledger/tally.k')[-1] == pytest.approx(3.0)


def test_subsystem_partitions_hold_reductions_of_agents():
    """Test that compiling one partition per subsystem holds the reductions of agents that laws read."""
    problem = PassCompiler(partition='subsystems').prepare(_harvesting()._get_composite()).apply().problem_
    assert [partition.name for partition in problem.partitions] == ['land', 'village']


def test_agent_rules_read_other_partitions():
    """Test that agent rules read the states of the ODE partition at the last synchronisation point."""
    system = System(
        components=[
            System(
                'land',
                components=[_population('soil', 5.0), _growth('soil', r=1.0)],
            ),
            _farmers(2),
        ],
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_agents('village/farmers', 1).values['seen'].tolist() == pytest.approx(
        [5.0 * np.e] * 2,
        rel=1e-5,
    )


def test_sync_interval_must_divide_frame():
    """Test that a synchronisation interval that does not divide the frame names both values."""
    system = _lotka_volterra(CoSimulationSolver(split=True, sync_dt=0.03)).prepare()
    with pytest.raises(ValidationError, match=r'0\.03.*0\.1'):
        system.simulate(horizon=_horizon(0.1, 0.1))


def test_sync_interval_must_be_whole_steps_for_agents():
    """Test that agent partitions need a whole number of steps between synchronisation points."""
    with pytest.raises(ValidationError, match='whole number of steps'):
        _harvesting(solver=CoSimulationSolver(sync_dt=0.5)).prepare().simulate(horizon=np.arange(2.0))


def test_gauss_seidel_reads_already_advanced_values():
    """Test that Gauss-Seidel reads the partitions advanced before and Jacobi reads the start of the interval."""
    gauss_seidel = (
        _counting_system(3, CoSimulationSolver(), village_first=True).prepare().simulate(horizon=np.arange(2.0))
    )
    jacobi = _counting_system(3, CoSimulationSolver(scheme='jacobi'), village_first=True)
    assert gauss_seidel.get_values('land/soil.x')[-1] == pytest.approx(6)
    assert jacobi.prepare().simulate(horizon=np.arange(2.0)).get_values('land/soil.x')[-1] == pytest.approx(3)


def test_unknown_scheme_raises_error():
    """Test that an unknown scheme is rejected when the system is prepared."""
    with pytest.raises(ValidationError, match=r'scheme of CoSimulationSolver.*gauss-seidel, jacobi'):
        _harvesting(solver=CoSimulationSolver(scheme='newton')).prepare()


def test_single_form_needs_split():
    """Test that a problem of one form needs `split=True` to run as a co-simulation."""
    with pytest.raises(SolverError, match='split=True'):
        _lotka_volterra(CoSimulationSolver()).prepare().simulate(horizon=0.1)


@pytest.mark.slow
def test_split_lotka_volterra_converges():
    """Test that the splitting error shrinks by a factor of at least 1.8 with each halving of `sync_dt`."""
    precise = ScipyODESolver(rtol=1e-10, atol=1e-12)
    joint = _lotka_volterra(precise).prepare().simulate(horizon=_horizon(10, 0.1)).states[-1]
    errors = []
    for interval in (0.1, 0.05, 0.025):
        solver = CoSimulationSolver(split=True, sync_dt=interval, solvers={'prey': precise, 'predators': precise})
        split = _lotka_volterra(solver).prepare().simulate(horizon=_horizon(10, 0.1)).states[-1]
        errors.append(np.abs(split - joint).max())
    assert errors[0] >= 1.8 * errors[1]
    assert errors[1] >= 1.8 * errors[2]


def test_mixed_trajectory_holds_states_and_agents():
    """Test that a co-simulation trajectory returns ODE states per frame and agent states per agent."""
    trajectory = _harvesting(n_farmers=5).prepare().simulate(horizon=10)
    assert trajectory.get_values('land/stock.n').shape == (11,)
    snapshot = trajectory.get_agents('village/farmers', 10)
    assert len(snapshot.values['wealth']) == 5
    assert np.all(snapshot.values['wealth'] > 0)


def test_cosimulation_is_reproducible():
    """Test that equal random states give equal co-simulations with agents."""
    system = _counting_system(3).prepare()
    runs = [system.set_params(random_state=0).prepare().simulate(horizon=np.arange(4.0)) for _ in range(2)]
    assert np.array_equal(runs[0].states, runs[1].states)


def test_live_constant_reaches_partitions():
    """Test that a constant change during a run applies inside the partitions."""
    trajectory = (
        _harvesting(n_farmers=10, effort=0.05)
        .prepare()
        .simulate(30, data={'harvest.effort': (np.array([0.0, 12.0]), np.array([0.05, 0.0]))})
    )
    stock = trajectory.get_values('land/stock.n')
    assert stock[-1] > stock[10]


def _ising(s):
    """Return the objective of an Ising spin, minus its aligned neighbours over the temperature."""
    return [StaticLaw(objective=-s.target.s * neighbors(s.target.other.s) / s.target.T, over=s.target.s)]


def _tick(s):
    """Return the rate of a clock, one per unit of time."""
    return [DynamicLaw(target=s.get_value('clock.n'), rate=1)]


@pytest.mark.parametrize(('temperature', 'ordered'), [(0.1, True), (100.0, False)])
def test_cosimulation_nested_system_keeps_its_metropolis_solver(temperature, ordered):
    """Test that a magnet nested beside a clock is sampled by its own Metropolis solver, ordered only when cold."""
    ring = Element('ring', states={'s': np.ones(16)}, constants={'T': temperature}, space=LatticeSpace(16))
    ising = Interaction('ising', roles={'target': 'ring'}, laws=_ising)
    tick = Interaction('tick', laws=_tick)
    solver = MetropolisSolver(moves={'ring.s': 'flip'})
    system = System(
        components=[
            System('magnet', components=[ring, ising], solver=solver),
            System('timer', components=[Element('clock', states={'n': 0.0}), tick]),
        ],
        random_state=0,
    ).prepare()
    trajectory = system.simulate(horizon=20)
    assert isinstance(system.solver_, CoSimulationSolver)
    assert trajectory.get_values('timer/clock.n')[-1] == pytest.approx(20.0)
    assert bool(trajectory.get_values('magnet/ring.s')[-1].mean() == 1.0) is ordered
