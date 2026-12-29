"""Test the `_simulations` module of `skcomplex.engine.runtime`."""

import inspect
import time
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, UpdateTerm
from skcomplex.components.laws.utils import draw, neighbors, where
from skcomplex.components.spaces import CellSpace, ContinuousSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.runtime import BaseObserver, ConservationObserver, RealTimeClock
from skcomplex.engine.runtime._simulations import Simulation
from skcomplex.engine.solvers import GillespieSolver, RungeKuttaSolver, ScipyODESolver
from skcomplex.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParamError, SimulationError, TagError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, PerMember, Quantity, Role, check_random_state

from ...conftest import BodyElement, _boids, _correlated, _horizon, _ideal_gas, _ising, _sir, _summed, _weighted

STORED_GEOMETRIC_BROWNIAN_MOTION = [
    100.0,
    106.84701129798354,
    108.17826266273447,
    105.65734164064845,
    110.49449907498547,
    109.94445714673115,
    110.82007444147138,
    114.5517667447161,
    111.32038165744878,
    109.67041359152822,
    108.34081429617326,
]
HEALTH = FiniteEnumeratedSet(['susceptible', 'infected', 'recovered'])
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
EULER = RungeKuttaSolver(method='euler', dt=1.0)
LIFE_RULE = {(0, 3): 1, (1, 2): 1, (1, 3): 1}


class MarketElement(Element):
    """Market of one good described by its price."""

    def __init__(self, label: str, *, price: float = 1.0) -> None:
        super().__init__(label)
        self.price = price


class CobwebInteraction(Interaction):
    """Cobweb map of the price, `(a - c - d * price) / b`, whose demand slope `b` is positive."""

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'market',
        a: float = 10.0,
        b: Annotated[float, RealSet.open(0, oo)] = 2.0,
        c: float = 1.0,
        d: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next price."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.price'),
                update=(s.get_value('a') - s.get_value('c') - s.get_value('d') * s.get_value(f'{self.target}.price'))
                / s.get_value('b'),
            ),
        ]


class SectorElement(Element):
    """Sector of an economy whose deposits are money, with further values such as loans and sales."""

    def __init__(
        self,
        label: str,
        *,
        deposits: Annotated[object, RealSet.closed_open(0, oo), Quantity('money')] = 0.0,
        states: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.deposits = deposits


class CellElement(Element):
    """Cell of a lattice that is dead or alive."""

    def __init__(
        self,
        label: str,
        *,
        alive: Annotated[object, {0, 1}] = 0,
        space: LatticeSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.alive = alive


def _get_growth_laws(target: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the exponential growth of the population `target`."""
    x = s.get_value(f'{target}.x')
    return [DynamicLaw(target=x, rate=s.get_value('r') * x)]


def _get_logistic_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the logistic growth of the population of the target."""
    return [
        DynamicLaw(
            target=s.get_value('rabbits.x'),
            rate=s.get_value('r') * s.get_value('rabbits.x') * (1 - s.get_value('rabbits.x') / s.get_value('K')),
        ),
    ]


def _get_brownian_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the drift `mu * price` and the noise `sigma * price` of the price of an asset."""
    price = s.get_value('asset.price')
    return [
        DynamicLaw(target=price, rate=s.get_value('mu') * price),
        DynamicLaw(target=price, noise=s.get_value('sigma') * price),
    ]


def _get_consumption(s: SimpleNamespace, owner: str = '') -> Expression:
    """Return the consumption of a period, out of the wages of the sales and the deposits of the households.

    The shares are the constants of the interaction at the path `owner`, the own ones when it is empty.
    """
    income, wage, wealth = (s.get_value(f'{owner}{name}') for name in ('alpha_income', 'wage_share', 'alpha_wealth'))
    return income * wage * s.get_value('firms.sales') + wealth * s.get_value('households.deposits')


def _get_circuit_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the labelled flows of money of a period between households, firms, and a bank."""
    households, firms, bank = (s.get_value(f'{sector}.deposits') for sector in ('households', 'firms', 'bank'))
    sales, loans = s.get_value('firms.sales'), s.get_value('firms.loans')
    flows = [
        ({households: -1, firms: +1}, _get_consumption(s), 'consumption'),
        ({firms: -1, households: +1}, s.get_value('wage_share') * sales, 'wages'),
        ({firms: -1, bank: +1}, s.get_value('interest') * loans, 'interest'),
        ({bank: -1, households: +1}, s.get_value('payout') * bank, 'dividends'),
        ({firms: -1, households: +1}, s.get_value('distribution') * firms, 'profits'),
        ({firms: +1}, s.get_value('credit') * sales, 'lending'),
        ({firms: -1}, s.get_value('repayment') * loans, 'repayments'),
    ]
    return [DynamicLaw(target=target, rate=amount, label=flow) for target, amount, flow in flows]


def _get_ledger_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the loans of the firms after a period and their sales, the consumption of the period."""
    loans, sales = s.get_value('firms.loans'), s.get_value('firms.sales')
    updated = loans + s.get_value('circuit.credit') * sales - s.get_value('circuit.repayment') * loans
    return [DynamicLaw(target=loans, update=updated), DynamicLaw(target=sales, update=_get_consumption(s, 'circuit.'))]


def _economy() -> System:
    """Return a stock-flow consistent economy whose money only lending and repayment create and destroy."""
    shares = {
        'alpha_income': 0.6,
        'alpha_wealth': 0.4,
        'wage_share': 0.7,
        'interest': 0.03,
        'payout': 0.5,
        'distribution': 0.3,
        'credit': 0.1,
        'repayment': 0.08,
    }
    return System(
        components=[
            SectorElement('households', deposits=60.0),
            SectorElement('firms', deposits=20.0, states={'loans': 50.0, 'sales': 40.0}),
            SectorElement('bank', deposits=10.0),
            Interaction('circuit', constants=shares, laws=_get_circuit_laws),
            Interaction('ledger', laws=_get_ledger_laws),
        ],
        solver=EULER,
    )


def _market() -> System:
    """Return a market whose price follows the cobweb map."""
    return System(components=[MarketElement('m'), CobwebInteraction('c', target='m')])


def _asset(**system_params: object) -> System:
    """Return an asset whose price follows geometric Brownian motion from 100."""
    gbm = Interaction('gbm', constants={'mu': 0.05, 'sigma': 0.2}, laws=_get_brownian_laws)
    return System(components=[Element('asset', states={'price': 100.0}), gbm], **system_params)


def _life(shape: tuple[int, int], **system_params: object) -> System:
    """Return Conway's Game of Life on a torus, every cell alive with the chance 0.3."""
    alive = (check_random_state(system_params.get('random_state')).random(shape) < 0.3).astype(float)
    life = Interaction(
        'rule',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('cells.alive'),
                update=LIFE_RULE,
                update_params={'neighborhood': MOORE, 'rule': 'outer-totalistic'},
                label='rule',
            ),
        ],
    )
    cells = CellElement('cells', alive=alive.ravel(), space=LatticeSpace(shape))
    return System(components=[cells, life], **system_params)


def _pushed_gas(n=500):
    """Return a group pushed by a constant force, whose velocity change depends on the mass."""
    gas = BodyElement('gas', x=np.zeros((n, 2)), states={"x'": np.zeros((n, 2))}, n_members=n)
    push = Interaction(
        'push',
        constants={'F': [1.0, 0.0]},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('gas.x').diff(s.get_value('time'), 2),
                rate=s.get_value('F') / s.get_value('inertia').mass,
            ),
        ],
    )
    return System(
        components=[
            gas,
            Interaction(
                'inertia',
                constants={'mass': PerMember('gas', np.ones(n))},
            ),
            push,
        ],
        space=ContinuousSpace(n_dim=2),
    )


class FrameCounterObserver(BaseObserver):
    """Observer that keeps the times of the frames it receives."""

    def _prepare(self, context):
        """Start with no frames."""
        self.times_ = []
        self.stopped_ = False

    def _apply(self, inputs):
        """Keep the time of the frame."""
        if inputs is not None:
            self.times_.append(inputs.time)

    def _release(self):
        """Mark the end of the run."""
        self.stopped_ = True


def _compiled(system):
    """Return the problem a system compiles to, which a simulation runs."""
    return system.prepare()._problem


def _growth(r=1.0):
    """Return a system of exponential growth."""
    return System(
        components=[
            Element('a', states={'x': 1.0}),
            Interaction('g', constants={'r': r}, laws=partial(_get_growth_laws, 'a')),
        ],
    )


def _epidemic():
    """Return a stochastic SIR system."""
    return _sir(susceptible=95.0, infected=5.0, beta=0.01, gamma=0.3, mode='jump')


def _logistic():
    """Return a logistic population."""
    growth = Interaction(
        'growth',
        constants={'r': 1.0, 'K': 100.0},
        laws=_get_logistic_laws,
    )
    return System(components=[Element('rabbits', states={'x': 10.0}), growth])


def _save(agent, system):
    """Add the rate of an agent to its savings."""
    del system
    agent.savings += agent.rate


class HeaterElement(Element):
    """Heater whose temperature `T` follows a power bounded between 0 and 1."""

    def __init__(self, label: str, *, T: float = 0.0, power: Annotated[float, RealSet.closed(0, 1)] = 0.0) -> None:
        super().__init__(label)
        self.T = T
        self.power = power


def _heating(s):
    """Return the heating of the temperature `T` toward the power of the heater."""
    return [DynamicLaw(target=s.get_value('heater.T'), rate=s.get_value('heater.power') - s.get_value('heater.T'))]


class ChainInteraction(Interaction):
    """Markov chain of two symbols whose first symbol stays with the chance `stay`."""

    def __init__(self, label: str, *, target: Role = 'c', stay: float = 0.9) -> None:
        super().__init__(label)
        self.target = target
        self.stay = stay

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw of the next symbol from the row of the transition matrix of the current one."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        matrix = [[context.get_value('stay'), 1 - context.get_value('stay')], [0.4, 0.6]]
        weights = [sum(where(x == row, matrix[row][column], 0) for row in range(2)) for column in range(2)]
        self.laws_ = [DynamicLaw(target=x, update=draw('next', 'categorical', weights=weights))]


def _chain():
    """Return a Markov chain of two symbols."""
    return System(components=[Element('c', states={'x': 0}), ChainInteraction('chain')])


def test_simulation_updates_one_per_entry_weight_live():
    """Test that a live update of one component of a per-entry constant changes that entry only."""
    data = {'sum.weights[1]': ([0.0, 1.0], [1.0, 10.0])}
    system = _summed(['a', 'b', 'c'], weights=[1.0, 1.0, 1.0])
    trajectory = system.prepare().simulate(np.arange(3.0), data)
    assert trajectory.get_values('target.x').tolist() == [0.0, 7.0, 25.0]


def test_closed_economy_changes_money_only_by_lending_and_repayment():
    """Test that total money changes by lending minus repayment, and every transaction-flow row sums to zero."""
    trajectory = _economy().prepare().simulate(np.arange(101.0), observers=[ConservationObserver()])
    money = (
        trajectory.get_values('households.deposits')
        + trajectory.get_values('firms.deposits')
        + trajectory.get_values('bank.deposits')
    )
    created = trajectory.get_values('firms.lending') - trajectory.get_values('firms.repayments')
    assert np.diff(money) == pytest.approx(created[:-1], abs=1e-9)
    for frame in (0, 50, 100):
        matrix = loops(trajectory, kind='flow-matrix', kind_params={'frame': frame}).matrix
        assert matrix.sum(axis=1) == pytest.approx(0.0, abs=1e-12)


def test_trajectory_returns_group_arrays():
    """Test that a group state over 100 frames has the shape `(100, 500, 2)`."""
    trajectory = _pushed_gas().prepare().simulate(_horizon(0.99, 0.01))
    assert trajectory.get_values('gas.x').shape == (100, 500, 2)
    assert trajectory.get_values('inertia.mass').shape == (100, 500)


def test_group_constant_changes_by_drive_data():
    """Test that a driven mass of every member applies to the frames after the change."""
    data = {'inertia.mass': ([0.0, 0.2], [1.0, 2.0])}
    trajectory = _pushed_gas().prepare().simulate(_horizon(0.4, 0.01), data)
    changed = int(np.argmax(np.all(trajectory.get_values('inertia.mass') == 2.0, axis=1)))
    assert changed > 0
    accelerations = np.diff(trajectory.get_values("gas.x'")[:, :, 0], axis=0) / 0.01
    assert np.allclose(accelerations[changed:], 0.5)
    assert np.allclose(accelerations[: changed - 1], 1.0)


def test_group_constant_takes_per_member_values():
    """Test that a driven group constant accepts one value per member."""
    data = {'inertia.mass': ([0.0], [[1.0, 2.0, 4.0]])}
    trajectory = _pushed_gas(3).prepare().simulate(_horizon(0.1, 0.1), data)
    assert trajectory.get_values('inertia.mass')[-1].tolist() == [1.0, 2.0, 4.0]


def test_group_constant_with_wrong_shape_raises_error():
    """Test that a driven group constant rejects values that do not broadcast to the group."""
    with pytest.raises(ValidationError, match=r'At t = 0\.0, the data drives inertia\.mass .* broadcasts'):
        _pushed_gas(3).prepare().simulate(_horizon(0.1, 0.1), {'inertia.mass': ([0.0], [[1.0, 2.0]])})


@pytest.mark.slow
def test_reflecting_box_keeps_members_inside_ode_run():
    """Test that no member crosses a wall of a reflecting box in an ODE system."""
    trajectory = _ideal_gas(n_molecules=500, kT=4.0, random_state=1).prepare().simulate(_horizon(2, 0.01))
    positions = trajectory.get_values('gas.x')
    assert np.all((positions >= 0) & (positions <= 1))


@pytest.mark.benchmark
def test_ideal_gas_runs_in_real_time():
    """Test that an ideal gas of 10000 molecules keeps a real-time clock within 0.1 seconds."""
    simulation = Simulation(
        _compiled(_ideal_gas(n_molecules=10_000, random_state=0)),
        clock=RealTimeClock(speed=1.0),
        record=False,
    ).prepare()
    simulation.apply(_horizon(5, 0.01))
    assert simulation.clock_.max_lag_ <= 0.1


def test_simulation_hands_frames_to_observers():
    """Test that observers receive one frame per frame time and the end of the run."""
    counter = FrameCounterObserver()
    Simulation(_compiled(_growth()), observers=[counter]).prepare().apply(_horizon(1, 0.1))
    assert np.allclose(counter.times_, np.linspace(0, 1, 11))
    assert counter.stopped_


def test_simulation_discrete_frames_are_integer_times():
    """Test that discrete maps produce frames at integer times."""
    system = _market()
    trajectory = system.prepare().simulate(horizon=10)
    assert trajectory.times.tolist() == list(map(float, range(11)))


def test_simulation_discrete_fractional_times_raise_error():
    """Test that a discrete map takes frame times only at whole steps, naming the time and the form."""
    system = _market()
    with pytest.raises(ValidationError, match=r'time 0\.5, which is not a whole step of the discrete map form'):
        Simulation(_compiled(system)).prepare().apply([0.5, 1.0])


def test_simulate_discrete_fractional_times_raise_error():
    """Test that simulating a discrete map at the times 1.5 and 3 names the time 1.5 and the form."""
    system = _market()
    with pytest.raises(ValidationError, match=r'time 1\.5, which is not a whole step of the discrete map form'):
        system.prepare().simulate(horizon=[1.5, 3.0])


def test_simulate_irregular_frame_times():
    """Test that an ODE system simulated at irregular times holds the start frame and a frame at every time."""
    trajectory = _growth().prepare().simulate(horizon=[0.5, 2.0, 7.25])
    assert trajectory.times.tolist() == [0.0, 0.5, 2.0, 7.25]
    np.testing.assert_allclose(trajectory.get_values('a.x'), np.exp([0.0, 0.5, 2.0, 7.25]), rtol=1e-4)


def test_simulation_wrong_solver_raises_error():
    """Test that a solver of another form is rejected."""
    with pytest.raises(TagError, match='GillespieSolver'):
        Simulation(_compiled(_growth()), solver=GillespieSolver()).prepare().apply(1)


def test_simulation_real_time_paces_frames(wall_clock):
    """Test that a real-time run sleeps for its simulated duration."""
    clock = RealTimeClock(speed=1.0)
    _growth().prepare().simulate(_horizon(0.5, 0.1), clock=clock)
    assert wall_clock[0] == pytest.approx(0.5)
    assert clock.max_lag_ == 0.0


def test_simulation_drive_unknown_constant_raises_error():
    """Test that only constants of the problem can be driven."""
    with pytest.raises(ParamError, match=r"'g\.k'"):
        Simulation(_compiled(_growth()), drive={'g.k': ([0.0], [1.0])}).prepare().apply(0.1)


def test_simulate_drive_value_outside_domain_raises_error():
    """Test that driven values are checked against their domain, with the constant and the time named."""
    system = _market()
    data = {'c.b': ([0.0, 3.0], [1.0, -1.0])}
    message = r'At t = 3\.0, the data drives c\.b = -1\.0, which is not a value .* in the domain \(0, \+oo\)'
    with pytest.raises(ValidationError, match=message):
        system.prepare().simulate(5, data)


def test_simulate_drive_holds_the_last_data_value():
    """Test that a driven value holds from its data time to the next, and the system keeps its own value before."""
    data = {'g.r': ([1.5, 4.0], [0.5, 3.0])}
    trajectory = _growth().prepare().simulate(np.arange(7.0), data)
    assert trajectory.get_values('g.r').tolist() == [1.0, 1.0, 0.5, 0.5, 3.0, 3.0, 3.0]


def test_param_error_is_a_validation_error():
    """Test that one except clause of `ValidationError` catches an unknown driven constant too."""
    with pytest.raises(ValidationError):
        Simulation(_compiled(_growth()), drive={'g.k': ([0.0], [1.0])}).prepare().apply(0.1)


def test_simulation_trajectory_before_run_raises_error():
    """Test that the trajectory needs a run first."""
    with pytest.raises(SimulationError, match='has not been run'):
        _ = Simulation(_compiled(_growth())).trajectory_


def test_simulation_without_recording_has_no_trajectory():
    """Test that disabling recording removes the trajectory."""
    simulation = Simulation(_compiled(_growth()), record=False).prepare().apply(0.1)
    with pytest.raises(SimulationError, match='record=True'):
        _ = simulation.trajectory_


def test_trajectory_unknown_name_raises_error():
    """Test that a trajectory names the available variables."""
    trajectory = _growth().prepare().simulate(horizon=0.1)
    with pytest.raises(KeyError, match=r'a\.x, g\.r'):
        trajectory.get_values('b.x')


def test_simulation_same_random_state_is_reproducible():
    """Test that a fixed random state reproduces a stochastic run."""
    first = _epidemic().set_params(random_state=0).prepare().simulate(_horizon(20, 0.5))
    second = _epidemic().set_params(random_state=0).prepare().simulate(_horizon(20, 0.5))
    assert np.array_equal(first.states, second.states)


def test_simulation_agent_constants_follow_drive_data():
    """Test that a driven agent group constant is read by the rules of the run."""
    saving = Interaction(
        'saving',
        laws=lambda s: [DynamicLaw(target=s.get_value('savers'), update=_save)],
    )
    system = System(
        components=[Element('savers', states={'savings': 0.0, 'rate': 1.0}, constants={'n_members': 3}), saving],
    )
    trajectory = system.prepare().simulate(2, {'savers.rate': ([0.0], [5.0])})
    assert trajectory.get_agents('savers', 2).values['savings'].tolist() == [10.0, 10.0, 10.0]


def test_simulation_extend_runs_in_two_parts():
    """Test that an extended run appends frames that follow a driven constant change."""
    drive = {'growth.r': ([0.0, 5.0], [1.0, 0.0])}
    simulation = Simulation(_compiled(_logistic()), drive=drive).prepare().apply(np.arange(6.0))
    trajectory = simulation.extend(np.arange(6.0, 11.0)).trajectory_
    reference = _logistic().prepare().simulate(np.arange(6.0)).get_values('rabbits.x')
    assert trajectory.times.tolist() == [float(time) for time in range(11)]
    assert trajectory.get_values('rabbits.x')[:6] == pytest.approx(reference)
    assert np.all(trajectory.get_values('rabbits.x')[5:] == trajectory.get_values('rabbits.x')[5])


def test_simulation_extend_backwards_raises_error():
    """Test that extending to an earlier time raises a named error that names the current time."""
    simulation = Simulation(_compiled(_logistic())).prepare().apply(np.arange(6.0))
    with pytest.raises(SimulationError, match=r'current time 5\.0'):
        simulation.extend(3)


def test_simulation_extend_before_run_raises_error():
    """Test that extending a simulation that has not run raises a named error."""
    with pytest.raises(SimulationError, match='has not been run'):
        Simulation(_compiled(_logistic())).extend(3)


@pytest.mark.parametrize(('horizon', 'frames', 'spacing'), [(1, 101, 0.01), (1000, 1001, 1.0), (15, 751, 0.02)])
def test_simulation_horizon_number_takes_default_frames(horizon, frames, spacing):
    """Test that default frames are 0.01 apart for short runs and grow in 1, 2, 5 steps to at most 1000 frames."""
    counter = FrameCounterObserver()
    Simulation(_compiled(_growth(r=0.0)), observers=[counter]).prepare().apply(horizon)
    assert len(counter.times_) == frames
    np.testing.assert_allclose(np.diff(counter.times_), spacing)
    assert counter.times_[-1] == horizon


def test_trajectory_lists_its_names():
    """Test that a trajectory lists the names of its states, constants, reporters, and observables."""
    trajectory = _ising(shape=8, random_state=0).prepare().simulate(np.arange(3.0))
    names = trajectory.names
    assert 'energy' in names
    assert all(name in names for name in trajectory.problem.states.names)


def test_trajectory_gives_agent_locations_over_frames():
    """Test that the locations of a group of agents come as one array per frame."""
    trajectory = _boids(random_state=0).prepare().simulate(horizon=3)
    locations = trajectory.get_agent_locations('flock')
    assert len(locations) == len(trajectory.times)
    np.testing.assert_allclose(locations[-1], trajectory.get_agents('flock', len(trajectory.times) - 1).locations)


def test_start_data_replace_the_values_of_components():
    """Test that a run starts from start data by state name, and a simulation rejects unknown initial names."""
    growth = Interaction('growth', constants={'r': 0.0}, laws=partial(_get_growth_laws, 'rabbits'))
    system = System(components=[Element('rabbits', states={'x': 10.0}), growth])
    trajectory = system.prepare({'rabbits.x': 20.0}).simulate(np.arange(2.0))
    assert trajectory.get_values('rabbits.x')[0] == pytest.approx(20.0)
    with pytest.raises(ValidationError, match=r'foxes\.x'):
        Simulation(_compiled(system), initial_state={'foxes.x': 1.0}).prepare().apply(1.0)


def test_simulate_drives_a_bounded_control():
    """Test that a driven control takes its value at every frame, which laws read and trajectories record."""
    data = {'heater.power': ([0.0, 1.0], [0.0, 1.0])}
    heater = HeaterElement('heater')
    system = System(components=[heater, Interaction('heating', laws=_heating)])
    trajectory = system.prepare().simulate(_horizon(3, 0.5), data)
    np.testing.assert_array_equal(trajectory.get_values('heater.power'), [0, 0, 1, 1, 1, 1, 1])
    assert trajectory.get_values('heater.T')[2] == pytest.approx(0.0)
    assert trajectory.get_values('heater.T')[-1] == pytest.approx(1 - np.exp(-2.0), rel=1e-3)


def test_correlated_noise_repeats_with_same_seed():
    """Test that two runs of a correlated Wiener processes with random state 0 on the Numba backend are equal."""
    system = _correlated([[1.0, 0.5], [0.5, 1.0]])
    runs = [
        system.set_params(backend=NumbaBackend()).set_params(random_state=0).prepare().simulate(_horizon(2, 0.1)).states
        for _ in range(2)
    ]
    np.testing.assert_array_equal(*runs)


def test_perfect_correlation_keeps_states_equal():
    """Test that processes of correlation 1 keep two states with unit noise equal at every frame."""
    system = _correlated([[1.0, 1.0], [1.0, 1.0]]).set_params(random_state=0)
    trajectory = system.prepare().simulate(_horizon(2, 0.1))
    np.testing.assert_allclose(trajectory.get_values('a.n'), trajectory.get_values('b.n'), atol=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_unnamed_noise_reproduces_stored_trajectory(backend):
    """Test that geometric Brownian motion with random state 0 repeats the stored trajectory on both backends."""
    system = _asset(backend=backend(), random_state=0).prepare()
    trajectory = system.simulate(_horizon(0.5, 0.05))
    np.testing.assert_array_equal(trajectory.get_values('asset.price'), STORED_GEOMETRIC_BROWNIAN_MOTION)


class _ReleaseCountingSolver(RungeKuttaSolver):
    """RK4 solver that counts the final runs that release it."""

    def _prepare(self, context):
        """Fit the solver and start with no release."""
        super()._prepare(context)
        self.releases_ = 0

    def _release(self):
        """Count the release."""
        self.releases_ += 1


def test_simulation_releases_the_solver_at_the_last_frame():
    """Test that a run fits the solver once and releases it with the run of its last frame."""
    simulation = Simulation(_compiled(_growth()), solver=_ReleaseCountingSolver()).prepare().apply(_horizon(1, 0.1))
    assert simulation.stepper_.releases_ == 1
    assert simulation.trajectory_.times.size == 11


def test_simulation_prepare_compiles_and_chooses_the_solver_without_running():
    """Test that preparing a simulation takes no input, compiles the system, and runs nothing."""
    simulation = Simulation(_compiled(_growth())).prepare()
    assert simulation.problem_.states.names == ['a.x']
    assert simulation.stepper_ is not None
    assert not hasattr(simulation, 'time_')
    with pytest.raises(SimulationError, match='not run'):
        simulation.extend(1)


def test_simulation_run_takes_the_horizon():
    """Test that running a simulation takes one input, the horizon, and returns the simulation."""
    assert list(inspect.signature(Simulation.prepare).parameters) == ['self', 'context']
    assert list(inspect.signature(Simulation.apply).parameters) == ['self', 'horizon', 'final']
    simulation = Simulation(_compiled(_growth())).prepare()
    with pytest.raises(ValidationError, match='horizon'):
        simulation.apply()
    assert simulation.apply([1.0, 2.0]) is simulation
    assert simulation.time_ == 2.0


def test_drive_shaped_constant_of_wrong_shape_raises_error():
    """Test that a matrix constant driven with the transposed shape names the constant and both shapes."""
    data = {'input.W': ([0.0], [np.ones((2, 4))])}
    with pytest.raises(ValidationError, match=r'(?s)input\.W = .* of shape \(4, 2\).* has shape \(2, 4\)'):
        _weighted(np.ones((4, 2)), [1.0, 2.0]).prepare().simulate(_horizon(0.1, 0.1), data)


def test_trajectory_values_shaped_constant_has_its_shape():
    """Test that a matrix constant is read from a trajectory with its shape after a change as a whole."""
    weights = np.arange(8.0).reshape(4, 2)
    data = {'input.W': ([0.0, 0.2], [weights, 2 * weights])}
    values = _weighted(weights, [1.0, 2.0]).prepare().simulate(_horizon(0.3, 0.1), data).get_values('input.W')
    assert values.shape[1:] == (4, 2)
    np.testing.assert_array_equal(values[-1], 2 * weights)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_trajectory_values_adaptive_shaped_constant_of_an_interaction(backend):
    """Test that an adaptive matrix constant of an interaction is recorded with its shape at every frame."""
    weights = np.arange(8.0).reshape(4, 2)
    system = _weighted(weights, [1.0, 2.0]).set_params(backend=backend())
    trajectory = system.prepare().simulate(_horizon(1, 0.1))
    assert trajectory.get_values('input.W').shape == (11, 4, 2)
    np.testing.assert_allclose(trajectory.get_values('hidden.x')[-1], weights @ [1.0, 2.0], atol=1e-12)


class PersonElement(Element):
    """Person whose health is one of three labels."""

    def __init__(
        self,
        label: str,
        *,
        health: Annotated[object, HEALTH] = 'susceptible',
    ) -> None:
        super().__init__(label)
        self.health = health


class ProgressionInteraction(Interaction):
    """Progression of the health of its target to the next label."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        step: object = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.step = step

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the progression of the health."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.health'),
                update=s.get_value(f'{self.target}.health') + s.get_value('step'),
            ),
        ]


def test_checked_mode_catches_values_outside_alphabet():
    """Test that checked mode names the state when a law leaves the alphabet."""
    system = System(
        components=[PersonElement('ann', health='recovered'), ProgressionInteraction('p', target='ann')],
    )
    with pytest.raises(ValidationError, match=r'ann\.health took the values 3\.0 at t = 1\.0, outside its domain'):
        system.prepare().simulate(1, checked=True)
    assert system.prepare().simulate(horizon=1).get_values('ann.health').shape == (2,)


def test_categorical_values_round_trip_as_labels():
    """Test that categorical states take labels as values and return them as labels."""
    system = System(
        components=[PersonElement('ann', health='infected'), ProgressionInteraction('p', target='ann')],
    )
    assert system.prepare().simulate(horizon=1).get_values('ann.health').tolist() == ['infected', 'recovered']


def test_categorical_rejects_an_unknown_label():
    """Test that an initial value outside the alphabet is rejected."""
    system = System(
        components=[PersonElement('ann', health='dead'), ProgressionInteraction('p', target='ann')],
    )
    with pytest.raises(ValidationError, match=r"ann\.health = 'dead' is not in its domain"):
        system.prepare()


@pytest.mark.benchmark
def test_large_game_of_life_runs_in_real_time(tmp_path):
    """Test that a 1000 x 1000 Game of Life on Numba sustains 30 steps per second while streaming images."""
    observer = RerunObserver('life', save_path=tmp_path / 'life.rrd')
    simulation = Simulation(
        _compiled(_life((1000, 1000), backend=NumbaBackend(), random_state=0)),
        record=False,
        observers=[observer],
    ).prepare()
    simulation.apply(2)
    simulation.observers = [RerunObserver('life', save_path=tmp_path / 'paced.rrd')]
    simulation.clock = RealTimeClock(30.0)
    start = time.perf_counter()
    simulation.apply(90)
    assert 90 / (time.perf_counter() - start) >= 29.0
    assert simulation.problem_.lattice[0].fused
    assert simulation.observers[0].logged_frames_ == 91


# Default and given solvers of a simulation, moved from the tests of `skcomplex.engine.solvers._defaults`.


def test_simulation_without_a_solver_runs_the_default_solver():
    """Test that a simulation without a solver runs the default solver of the system's form."""
    system = _growth()
    simulation = Simulation(_compiled(system)).prepare().apply(0.1)
    assert type(simulation.stepper_) is DEFAULT_SOLVERS[simulation.problem_.form] is ScipyODESolver


def test_simulation_runs_a_copy_of_the_solver_passed():
    """Test that a simulation runs a copy of the solver it is given and never prepares the solver of the user."""
    system = _growth()
    solver = ScipyODESolver(method='RK45')
    stepper = Simulation(_compiled(system), solver=solver).prepare().apply(0.1).stepper_
    assert stepper is not solver
    assert stepper.method == 'RK45'
    assert not hasattr(solver, 'problem_')


def _get_degree(node):
    """Return the weight of a node for a new link, its degree plus one, so a lone first node can be chosen."""
    return neighbors(1) + 1


class AttachmentInteraction(Interaction):
    """Interaction that adds one node per step, linked to a node drawn by preferential attachment."""

    def __init__(self, label, *, group: str = 'nodes', space: CellSpace | None = None):
        super().__init__(label, space=space)
        self.group = group

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind=None)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the request of a new node with one link as the law."""
        super()._prepare(context)
        request = {'edges': 1, 'one': True, 'toward': _get_degree}
        self.laws_ = [UpdateTerm(None, 1.0, request='add-node', request_params=request)]


@pytest.mark.slow
def test_run_grows_a_network_from_one_node_in_one_continuous_run():
    """Test that a network of one node grows to 500 by preferential attachment, and observers see each frame once."""
    nodes = Element('nodes', states={'k': 0.0}, space=NetworkSpace(nx.empty_graph(1)))
    system = System(components=[nodes, AttachmentInteraction('attach')], random_state=0).prepare()
    observer = FrameCounterObserver()
    trajectory = system.simulate(499, observers=[observer])
    sizes = [trajectory.get_network(frame).nodes.size for frame in range(len(trajectory.times))]
    grown = trajectory.get_network(-1).get_graph()
    assert observer.times_ == list(map(float, range(500)))
    assert sizes == list(range(1, 501))
    assert nx.is_tree(grown)
    assert max(degree for _, degree in grown.degree()) >= 15


def test_run_grows_a_network_and_keeps_recording_its_observables():
    """Test that a network that grows past the rows of its groups keeps every observable of the run once."""
    nodes = Element('nodes', states={'k': 0.0}, space=NetworkSpace(nx.empty_graph(1)))
    system = System(components=[nodes, AttachmentInteraction('attach')]).prepare()
    largest = Observable('largest', group='nodes', variable='k', kind='max')
    trajectory = system.set_params(random_state=0, observables=[largest]).prepare().simulate(horizon=20)
    assert trajectory.get_values('largest').tolist() == [0.0] * 21


def _get_growing():
    """Return a network of two nodes that age by one at every step and gain one node per step, and its links."""
    space = NetworkSpace(nx.path_graph(2))
    nodes = Element('nodes', states={'age': 0.0}, space=space)
    links = Element('links', constants={'w': 1.0}, space=space.get_cells('edges'))
    aging = Interaction(
        'aging',
        laws=lambda s: [DynamicLaw(target=s.get_value('nodes.age'), update=s.get_value('nodes.age') + 1)],
    )
    return System(components=[nodes, links, aging, AttachmentInteraction('attach')])


@pytest.mark.slow
def test_run_grows_a_group_without_a_capacity_and_the_same_seed_repeats_the_run():
    """Test that groups grow with the network without a capacity, and the same seed repeats the run."""
    grown = _get_growing().set_params(random_state=np.random.default_rng(5)).prepare().simulate(horizon=100)
    again = _get_growing().set_params(random_state=np.random.default_rng(5)).prepare().simulate(horizon=100)
    for other in (again,):
        for frame in (10, 50, 100):
            network, expected = grown.get_network(frame), other.get_network(frame)
            np.testing.assert_array_equal(network.nodes, expected.nodes)
            np.testing.assert_array_equal(network.sources, expected.sources)
            np.testing.assert_array_equal(network.targets, expected.targets)
        np.testing.assert_array_equal(grown.get_values('nodes.age')[:, :102], other.get_values('nodes.age')[:, :102])
    assert grown.get_network(-1).nodes.size == 102
