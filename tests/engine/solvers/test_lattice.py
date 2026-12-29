"""Test the `LatticeSolver` class."""

import math
import time
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import cos, var

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.laws.utils import neighbors, relax, where
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.problems._monte_carlo_kernel import _Sampler
from skcomplex.engine.solvers import LatticeSolver, MetropolisSolver
from skcomplex.errors import SolverError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Period, check_random_state

from ...conftest import _horizon, _ising

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
ELEMENTARY = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
LIFE = {(0, 3): 1, (1, 2): 1, (1, 3): 1}


class AngleElement(Element):
    """Planar spins at the angles `theta`, of period `2 pi`."""

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.theta = theta


def _cells(space, laws, label='cells', constants=None, **values):
    """Return cells at the sites of a lattice whose laws are a function of the namespace of the role `target`."""
    rule = Interaction('rule', laws=laws)
    return System(components=[Element(label, states=values, constants=constants, space=space), rule])


def _symbolic(s, label):
    """Return the element `label` of a view with its states as symbols, which the rules inside a relaxation read."""
    return Interaction._get_symbolic(s.get_value(label), s.get_value('time'))


def _copy(s, schedule=None, label='cells'):
    """Return the rule that copies the value of the left neighbour."""
    return [
        UpdateTerm(
            s.get_value(f'{label}.value'),
            lambda left, **kwargs: left,
            neighborhood=Neighborhood('lattice', {'offsets': ((-1,),)}),
            schedule=schedule,
        ),
    ]


def _shift(schedule):
    """Return a ring of six cells whose rule copies the left neighbour on a schedule."""
    return _cells(LatticeSpace(6), lambda s: _copy(s, schedule, 'ring'), label='ring', value=[1, 2, 3, 4, 5, 6])


def _rule_30(n_steps, size):
    """Return the space-time diagram of rule 30 computed with `left xor (centre or right)`."""
    row = np.zeros(size, dtype=int)
    row[size // 2] = 1
    rows = [row]
    for _ in range(n_steps):
        row = np.roll(row, 1) ^ (row | np.roll(row, -1))
        rows.append(row)
    return np.asarray(rows)


def _elementary(rule, n_cells):
    """Return a ring of cells `cells.alive` from a single live cell, updated by the elementary rule of a number."""
    table = {
        (left, centre, right): (rule >> (4 * left + 2 * centre + right)) & 1
        for left in (0, 1)
        for centre in (0, 1)
        for right in (0, 1)
    }
    alive = np.zeros(n_cells)
    alive[n_cells // 2] = 1.0
    return _cells(
        LatticeSpace(n_cells),
        lambda s: [
            DynamicLaw(
                target=s.get_value('cells.alive'),
                update=table,
                update_params={'neighborhood': ELEMENTARY, 'rule': 'table'},
                label='rule',
            ),
        ],
        alive=alive,
    )


def _life(shape, initial=None, random_state=None):
    """Return the cells `cells.alive` of Conway's Game of Life on a torus, given or alive with probability 0.3."""
    alive = check_random_state(random_state).random(shape) < 0.3 if initial is None else np.asarray(initial)
    system = _cells(
        LatticeSpace(shape),
        lambda s: [
            DynamicLaw(
                target=s.get_value('cells.alive'),
                update=LIFE,
                update_params={'neighborhood': MOORE, 'rule': 'outer-totalistic'},
                label='rule',
            ),
        ],
        alive=alive.astype(float).ravel(),
    )
    return system.set_params(random_state=random_state)


def _fire(shape, *, boundary='periodic', growth=0.05, lightning=1e-4, random_state=None):
    """Return the Drossel-Schwabl forest `forest.cover` of empty sites, trees, and fires, half covered by trees."""

    def burn(cover, *around, random, **kwargs):
        """Return the covers after trees catch fire, fires burn out, and trees grow."""
        ignites = np.any(np.stack(around) == 2, axis=0) | (random < lightning)
        tree = np.where(ignites, 2.0, 1.0)
        return np.where(cover == 2, 0.0, np.where(cover == 1, tree, np.where(random < growth, 1.0, 0.0)))

    def laws(s):
        """Return the stochastic rule of the fires, active at burning sites."""
        cover = s.get_value('forest.cover')
        activity = where(cover == 2, 1, 0)
        return [
            DynamicLaw(
                target=cover,
                update=burn,
                update_params={'neighborhood': NEAREST, 'stochastic': True, 'activity': activity},
                label='fire',
            ),
        ]

    cover = (check_random_state(random_state).random(shape) < 0.5).astype(float)
    system = _cells(LatticeSpace(shape, boundary=boundary), laws, label='forest', cover=cover.ravel())
    return system.set_params(random_state=random_state)


def _xy_laws(s):
    """Return the energy `-J sum_j cos(theta - theta_j)` of every planar spin over the temperature."""
    theta = s.get_value('spins.theta')
    return [
        StaticLaw(
            objective=-s.get_value('J')
            * neighbors(cos(theta - s.get_value('spins.other').theta))
            / s.get_value('temperature'),
            over=theta,
        ),
    ]


def _xy(shape, random_state=None):
    """Return the planar spins `spins.theta` of the XY system on a torus at random angles, rotated by Monte Carlo."""
    angles = check_random_state(random_state).uniform(0, 2 * np.pi, size=(shape, shape))
    sampling = Interaction(
        'sampling',
        constants={'J': 1.0, 'temperature': 1.0},
        laws=_xy_laws,
    )
    return System(
        components=[AngleElement('spins', theta=angles.ravel(), space=LatticeSpace((shape, shape))), sampling],
        solver=MetropolisSolver(moves={'spins.theta': 'rotate'}, width=1.0),
        random_state=random_state,
    )


def test_moore_neighbourhood_wraps_on_torus():
    """Test that the Moore neighbours of a corner of a periodic 10 x 10 lattice wrap across both edges."""
    neighbours = (
        LatticeSpace((10, 10))
        .prepare()
        ._get_neighbors(0, Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}).prepare())
    )
    assert sorted(neighbours.tolist()) == [1, 9, 10, 11, 19, 90, 91, 99]


def test_fixed_and_reflecting_edges():
    """Test that fixed edges read the fill value and reflecting edges read the mirror image."""
    fixed_space = LatticeSpace((5,), boundary='fixed').prepare()
    assert fixed_space._get_neighbors(
        0,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}).prepare(),
    ).tolist() == [0, 1]
    reflecting_space = LatticeSpace((5,), boundary='reflecting').prepare()
    assert reflecting_space._get_neighbors(
        0,
        Neighborhood('lattice', {'offsets': ((-2,), (-1,), (0,), (1,), (2,))}).prepare(),
    )[:2].tolist() == [
        1,
        0,
    ]

    fixed = _cells(LatticeSpace(3, boundary='fixed', fill=9), _copy, value=[1, 2, 3])
    assert fixed.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [9, 1, 2]
    mirror = _cells(LatticeSpace(3, boundary='reflecting'), _copy, value=[1, 2, 3])
    assert mirror.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [1, 1, 2]


def test_neighborhoods_are_ordered():
    """Test the order and the sizes of the built-in neighbourhoods."""
    assert Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev', 'center': True})._get_offsets(2)[0] == (0, 0)
    assert len(Neighborhood('radius', {'radius': 2, 'metric': 'chebyshev'})._get_offsets(2)) == 24
    assert len(Neighborhood('radius', {'radius': 2, 'metric': 'manhattan'})._get_offsets(2)) == 12
    assert len(Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})._get_offsets(3)) == 26
    with pytest.raises(ValidationError, match='different numbers of dimensions'):
        Neighborhood('lattice', {'offsets': ((0, 1), (1,))}).prepare()


def test_rule_30_matches_published_pattern():
    """Test that rule 30 from a single live cell reproduces its space-time diagram for 15 steps."""
    trajectory = _elementary(30, 41).prepare().simulate(horizon=np.arange(16.0))
    assert np.array_equal(trajectory.get_lattice('cells.alive').astype(int), _rule_30(15, 41))


def test_glider_moves_diagonally():
    """Test that a glider on a periodic 20 x 20 lattice has the same shape one cell further after 4 steps."""
    glider = np.zeros((20, 20))
    glider[1, 2] = glider[2, 3] = glider[3, 1] = glider[3, 2] = glider[3, 3] = 1
    trajectory = _life((20, 20), initial=glider, random_state=0).prepare().simulate(horizon=np.arange(5.0))
    cells = trajectory.get_lattice('cells.alive')
    assert np.array_equal(cells[-1], np.roll(glider, (1, 1), axis=(0, 1)))
    assert not np.array_equal(cells[2], cells[0])


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_lookup_rules_agree_across_backends(backend):
    """Test that the fused and the NumPy lookup rules give the same Game of Life."""
    trajectory = _life((30, 30), random_state=0).set_params(backend=backend()).prepare().simulate(np.arange(21.0))
    reference = _life((30, 30), random_state=0).set_params(backend=NumpyBackend()).prepare().simulate(np.arange(21.0))
    assert np.array_equal(trajectory.states, reference.states)


def test_table_and_totalistic_rules():
    """Test that tables, totalistic, and outer totalistic rules give their documented next values."""
    three = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
    ring = _cells(
        LatticeSpace(5),
        lambda s: [
            DynamicLaw(
                target=s.get_value('ring.bit'),
                update={1: 1, 3: 1},
                update_params={'neighborhood': three, 'rule': 'totalistic'},
            ),
        ],
        label='ring',
        bit=[0, 1, 0, 0, 0],
    )
    assert ring.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [1, 1, 1, 0, 0]
    swap = {(0,): 1, (1,): 0}
    flip = _cells(
        LatticeSpace(3),
        lambda s: [
            DynamicLaw(
                target=s.get_value('ring.bit'),
                update=swap,
                update_params={'neighborhood': Neighborhood('lattice', {'offsets': ((0,),)}), 'rule': 'table'},
            ),
        ],
        label='ring',
        bit=[0, 1, 0],
    )
    assert flip.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [1, 0, 1]

    def odd(center, total):
        """Return the parity of a cell and the sum of its neighbours."""
        return (center + total) % 2

    count = _cells(
        LatticeSpace(4),
        lambda s: [
            DynamicLaw(
                target=s.get_value('ring.bit'),
                update=odd,
                update_params={
                    'neighborhood': Neighborhood('lattice', {'offsets': ((-1,), (1,))}),
                    'rule': 'outer-totalistic',
                },
            ),
        ],
        label='ring',
        bit=[1, 0, 0, 0],
    )
    assert count.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [1, 1, 0, 1]


def test_synchronous_rule_shifts_whole_configuration():
    """Test that one synchronous step of a rule that copies the left neighbour shifts every cell by one."""
    assert _shift('synchronous').prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [6, 1, 2, 3, 4, 5]


@pytest.mark.parametrize('schedule', ['random-sequential', 'random-site'])
def test_asynchronous_schedules_are_reproducible(schedule):
    """Test that asynchronous schedules copy values from neighbours and repeat with the same seed."""
    first = _shift(schedule).set_params(random_state=3).prepare().simulate(horizon=np.arange(3.0)).states[-1]
    second = _shift(schedule).set_params(random_state=3).prepare().simulate(horizon=np.arange(3.0)).states[-1]
    assert first.tolist() == second.tolist()
    assert set(first) <= {1, 2, 3, 4, 5, 6}
    assert first.tolist() != [5, 6, 1, 2, 3, 4]


@pytest.mark.parametrize('schedule', ['random-sequential', 'checkerboard'])
def test_schedules_by_label_run_as_the_schedule_of_the_law(schedule):
    """Test that a schedule the solver gives the label of a dynamic law runs as the same schedule on the law."""

    def copy(s):
        offsets = Neighborhood('lattice', {'offsets': ((-1,),)})
        update = {'neighborhood': offsets}
        return [
            DynamicLaw(
                target=s.get_value('ring.value'),
                update=lambda left, **kwargs: left,
                update_params=update,
                label='copy',
            ),
        ]

    ring = _cells(LatticeSpace(6), copy, label='ring', value=[1, 2, 3, 4, 5, 6])
    ring.set_params(solver=LatticeSolver(schedules={'copy': schedule}), random_state=3)
    expected = _shift(schedule).set_params(random_state=3).prepare().simulate(horizon=np.arange(3.0)).states[-1]
    assert ring.prepare().simulate(horizon=np.arange(3.0)).states[-1].tolist() == expected.tolist()


def test_checkerboard_schedule_updates_sublattices_in_turn():
    """Test that a checkerboard update of the copy rule on a ring moves even sites first, then odd sites."""
    assert _shift('checkerboard').prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [6, 6, 2, 2, 4, 4]


def test_checkerboard_needs_bipartite_neighbourhood():
    """Test that a checkerboard schedule on a Moore neighbourhood is rejected."""
    moore = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})

    def laws(s):
        """Return a rule that keeps the first neighbour, on a checkerboard."""
        return [
            UpdateTerm(
                s.get_value('cells.alive'),
                lambda *values, **kwargs: values[0],
                neighborhood=moore,
                schedule='checkerboard',
            ),
        ]

    system = _cells(LatticeSpace((4, 4)), laws, alive=0.0)
    with pytest.raises(ValidationError, match='random-sequential'):
        system.prepare()


def test_unknown_schedule_is_rejected():
    """Test that an unknown schedule names the known ones."""
    with pytest.raises(ValidationError, match='synchronous'):
        UpdateTerm(
            var('x'),
            lambda *values, **kwargs: values[0],
            neighborhood=Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
            schedule='parallel',
        )._check()


def test_forest_fire_is_reproducible():
    """Test that two forest fires with the same seed give identical lattices at every step."""
    first = _fire((30, 30), random_state=7).prepare().simulate(horizon=np.arange(31.0)).states
    second = _fire((30, 30), random_state=7).prepare().simulate(horizon=np.arange(31.0)).states
    third = _fire((30, 30), random_state=8).prepare().simulate(horizon=np.arange(31.0)).states
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)


def test_rule_reads_constants_by_keyword():
    """Test that a function rule receives the constants it names, which change live."""

    def grow(s):
        """Return the rule that adds the rate to the value."""
        return [
            DynamicLaw(
                target=s.get_value('cells.value'),
                update=lambda value, *, rate, **kwargs: value + rate,
                update_params={'neighborhood': Neighborhood('lattice', {'offsets': ((0,),)})},
            ),
        ]

    trajectory = (
        _cells(LatticeSpace(2), grow, value=[0.0, 0.0], constants={'rate': [1.0, 1.0]})
        .prepare()
        .simulate(np.arange(4.0), data={'cells.rate': (np.array([0.0, 2.0]), np.array([[1.0, 1.0], [5.0, 5.0]]))})
    )
    assert trajectory.states[2].tolist() == [2.0, 2.0]
    assert trajectory.constants[-1].tolist() == [5.0, 5.0]
    assert trajectory.states[-1].tolist() == [7.0, 7.0]


def test_rule_reads_the_start_time_of_its_step():
    """Test that a lattice rule reads the time at the start of its step, as a map does."""

    def laws(s):
        """Return the rule that sets every cell to the time it reads."""
        return [
            DynamicLaw(
                target=s.get_value('cells.value'),
                update=lambda value, time, **kwargs: value * 0 + time,
                update_params={'neighborhood': Neighborhood('lattice', {'offsets': ((0,),)})},
            ),
        ]

    trajectory = _cells(LatticeSpace(2), laws, value=[-1.0, -1.0]).prepare().simulate(horizon=np.arange(4.0))
    assert [state.tolist() for state in trajectory.states] == [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]


def test_relaxation_records_avalanches():
    """Test that a relaxation records the size, duration, and area of a toppling avalanche."""
    three = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})

    def laws(s):
        """Return the relaxation of the pile after one grain falls on its middle site."""
        height = _symbolic(s, 'pile').height
        topple = DynamicLaw(
            target=height,
            update=lambda left, height, right, **kwargs: height - 2 * (height >= 2) + (left >= 2) + (right >= 2),
            update_params={'neighborhood': three},
        )
        drop = DynamicLaw(
            target=height,
            update=lambda z, **kwargs: z + (np.arange(z.size) == 2),
            update_params={'arrays': True},
        )
        value = relax(
            height,
            topple,
            lambda heights: bool((heights < 2).all()),
            drive=drop,
            activity=lambda heights: heights >= 2,
        )
        return [DynamicLaw(target=height, update=value)]

    pile = _cells(LatticeSpace(5, boundary='fixed'), laws, label='pile', height=[1, 1, 1, 1, 1])
    trajectory = pile.prepare().simulate(horizon=np.arange(2.0))
    (record,) = trajectory.events
    assert (record.label, record.time) == ('rule', 0.0)
    assert (record.size, record.duration, record.area) == (9, 5, 5)
    assert record.profile == (1, 2, 3, 2, 1)
    assert np.all(trajectory.states[-1] < 2)


@pytest.mark.slow
def test_relaxation_profiles_of_a_sandpile():
    """Test that every avalanche of a sandpile has a profile of positive counts that sums to its size."""
    trajectory = _pile(None, []).set_params(random_state=0).prepare().simulate(horizon=_horizon(5000, 5000))
    assert trajectory.events
    for event in trajectory.events:
        assert len(event.profile) == event.duration
        assert min(event.profile) > 0
        assert sum(event.profile) == event.size


def test_activity_of_two_fires_that_never_touch_gives_two_events():
    """Test that fires on the two sides of an empty column are two events whose sizes add up to the trees."""
    cover = np.ones((5, 9))
    cover[:, 4] = 0.0
    cover[2, 0] = cover[2, 8] = 2.0
    forest = _fire((5, 9), boundary='fixed', growth=0.0, lightning=0.0, random_state=0).prepare()
    trajectory = forest.prepare({'forest.cover': cover.ravel()}).simulate(horizon=np.arange(21.0))
    assert [event.label for event in trajectory.events] == ['fire', 'fire']
    assert sum(event.size for event in trajectory.events) == 40
    assert [event.area for event in trajectory.events] == [20, 20]


def _burn(cover, *around, random, **kwargs):
    """Return the covers of a forest after fires spread, burn out, and trees grow on a few empty sites."""
    burning = np.any(np.stack(around) == 2, axis=0) | (random < 1e-4)
    return np.where(cover == 2, 0.0, np.where(cover == 1, np.where(burning, 2.0, 1.0), 1.0 * (random < 0.05)))


def _forest(activity):
    """Return a forest of 100 x 100 sites whose rule of fires has an activity or none."""

    def laws(s):
        """Return the rule of the fires."""
        cover = s.get_value('forest.cover')
        value = where(cover == 2, 1, 0) if activity else None
        return [
            DynamicLaw(
                target=cover,
                update=_burn,
                update_params={'neighborhood': NEAREST, 'stochastic': True, 'activity': value},
                label='fire',
            ),
        ]

    cover = (np.random.default_rng(0).random(10_000) < 0.5).astype(float)
    return _cells(LatticeSpace((100, 100)), laws, label='forest', cover=cover)


@pytest.mark.benchmark
def test_activity_of_a_forest_costs_less_than_its_rule():
    """Test that recording the fires of a forest of 100 x 100 sites for 500 steps takes less than its rule."""
    timings = {}
    for activity in (False, True):
        system = _forest(activity).prepare()
        start = time.perf_counter()
        system.set_params(random_state=0).prepare().simulate(horizon=_horizon(500, 500))
        timings[activity] = time.perf_counter() - start
    assert timings[True] < 2 * timings[False]


def test_relaxation_without_end_raises():
    """Test that a relaxation that never becomes stable raises an error after its largest number of iterations."""

    def laws(s):
        """Return a relaxation that grows every value and is never stable."""
        value = _symbolic(s, 'cells').value
        grow = DynamicLaw(
            target=value,
            update=lambda value, **kwargs: value + 1,
            update_params={'neighborhood': Neighborhood('lattice', {'offsets': ((0,),)})},
        )
        return [DynamicLaw(target=value, update=relax(value, grow, lambda _: False, max_iter=10))]

    with pytest.raises(SolverError, match='not stable after 10 iterations'):
        _cells(LatticeSpace(2), laws, value=0.0).prepare().simulate(horizon=np.arange(2.0))


def test_local_rule_needs_lattice_group():
    """Test that a local rule on a state outside a lattice group is rejected."""
    cells = Element('cells', states={'value': [0.0, 0.0, 0.0]}, constants={'n_members': 3})
    system = System(components=[cells, Interaction('rule', laws=_copy)])
    with pytest.raises(ValidationError, match='DynamicLaw update of rule needs a space among cell complex'):
        system.prepare()


def test_monte_carlo_energy_change_is_symbolic():
    """Test that a flip move of an Ising energy changes the energy by `2 J s sum(neighbours)`."""
    nearest = Neighborhood('lattice', {'offsets': ((-1, 0), (0, -1), (0, 1), (1, 0))})

    def laws(s):
        """Return the Ising energy of a spin over the temperature."""
        spin = s.get_value('spins.spin')
        energy = -s.get_value('spins.J') * spin * sum(neighbors(spin, kind='each', neighborhood=nearest))
        return [StaticLaw(objective=energy / s.get_value('spins.T'), over=spin)]

    spins = Element('spins', states={'spin': 1}, constants={'J': 1.0, 'T': 1.0}, space=LatticeSpace((4, 4)))
    solver = MetropolisSolver(moves={'spins.spin': 'flip'})
    system = System(
        components=[spins, Interaction('ising', laws=laws)],
        solver=solver,
    )
    problem = system.prepare()._problem
    sampling = problem.lattice[0]
    change = sampling.delta(0.0, np.ones(3), *np.ones((4, 3)), -np.ones(3), 1.0, 1.0)[0]
    assert np.allclose(change, 8.0)
    assert isinstance(sampling.sampler, _Sampler)
    assert sampling.sampler.kind == 'metropolis'


@pytest.mark.parametrize('sampler', ['metropolis', 'glauber', 'heat-bath'])
def test_samplers_order_cold_ising(sampler):
    """Test that every sampler keeps a cold Ising lattice ordered and disorders a hot one."""
    cold = (
        _ising(shape=16, temperature=0.5, initial='up', sampler=sampler, random_state=0)
        .prepare()
        .simulate(horizon=_horizon(200, 50))
    )
    hot = (
        _ising(shape=16, temperature=10.0, initial='up', sampler=sampler, random_state=0)
        .prepare()
        .simulate(horizon=_horizon(200, 50))
    )
    assert abs(cold.states[-1].mean()) > 0.95
    assert abs(hot.states[-1].mean()) < 0.3


def test_temperature_changes_live():
    """Test that raising the temperature of an ordered lattice during a run disorders it."""
    trajectory = (
        _ising(shape=16, temperature=0.5, initial='up', random_state=0)
        .prepare()
        .simulate(
            _horizon(200, 50),
            data={'sampling.temperature': (np.array([0.0, 100.0]), np.array([0.5, 20.0]))},
        )
    )
    magnetization = np.abs(trajectory.get_values('spins.spin').mean(axis=1))
    assert magnetization[2] > 0.95
    assert magnetization[-1] < 0.3


def test_monte_carlo_wraps_angles_after_every_sweep():
    """Test that Monte Carlo rotations of the XY system keep every angle in (-π, π]."""
    values = _xy(16, random_state=0).prepare().simulate(horizon=50).get_values('spins.theta')
    assert np.all((values > -np.pi) & (values <= np.pi))


def _pile(activity, evaluated):
    """Return a 32 x 32 sandpile whose relaxation declares an activity or none, counting the sites it topples."""

    def topple(height, *around, **kwargs):
        evaluated.append(np.size(height))
        return height - 4 * (height >= 4) + sum(item >= 4 for item in around)

    def drop(heights, *, random, **kwargs):
        following = heights.copy()
        following[tuple(random.integers(size) for size in heights.shape)] += 1
        return following

    def laws(s):
        """Return the relaxation of the pile after one grain falls on a random site."""
        height = _symbolic(s, 'pile').height
        cross = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
        rules = DynamicLaw(target=height, update=topple, update_params={'neighborhood': cross})
        drive = DynamicLaw(target=height, update=drop, update_params={'arrays': True, 'stochastic': True})
        value = relax(height, rules, lambda heights: bool((heights < 4).all()), drive=drive, activity=activity)
        return [DynamicLaw(target=height, update=value, label='avalanche')]

    heights = np.random.default_rng(0).integers(0, 4, size=(32, 32)).astype(float)
    return _cells(LatticeSpace((32, 32), boundary='fixed'), laws, label='pile', height=heights)


@pytest.mark.slow
def test_relaxation_over_active_sites_matches_the_full_update():
    """Test that relaxing only active sites and their neighbours gives the heights and durations of full updates."""
    sparse_sites, full_sites = [], []
    sparse = (
        _pile(lambda heights: heights >= 4, sparse_sites)
        .set_params(random_state=0)
        .prepare()
        .simulate(horizon=_horizon(5000, 5000))
    )
    full = _pile(None, full_sites).set_params(random_state=0).prepare().simulate(horizon=_horizon(5000, 5000))
    np.testing.assert_array_equal(sparse.get_values('pile.height')[-1], full.get_values('pile.height')[-1])
    assert [event.duration for event in sparse.events] == [event.duration for event in full.events]
    assert [event.time for event in sparse.events] == [event.time for event in full.events]
    assert sum(sparse_sites) < sum(full_sites) / 10
