"""Test the lowering of member offset reads along the order of a group."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import Expression, sin

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import shift_member, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine._utils import symbol
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.compile._members import MemberLowering
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role

from ...conftest import _horizon


def _departure_rate(n: Expression, b: Expression) -> Expression:
    """Return the zero-range rate `u(n) = 1 + b / n` of a site with `n` particles."""
    return where(n > 0, 1 + b / where(n > 0, n, 1), 0)


class ZeroRangeHopInteraction(Interaction):
    """Hop of one particle along a link, forward at the rate `p u(n)` and back at the rate `q u(n')`."""

    def __init__(self, label: str, *, link: tuple[Role, ...], p: float = 1.0, q: float = 0.0, b: float = 4.0) -> None:
        super().__init__(label)
        self.link = link
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops forward from the first site of the link and back from the second."""
        super()._prepare(context)
        first, second = (context.get_value(f'{label}.n') for label in self.link)
        b = context.get_value('b')
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('p') * _departure_rate(first, b),
                        'change': {first: -1, second: 1},
                    },
                },
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('q') * _departure_rate(second, b),
                        'change': {second: -1, first: 1},
                    },
                },
            ),
        ]


class ZeroRangeHopsInteraction(Interaction):
    """Hops of one particle from every site of a ring to the right at the rate `p u(n)` and back at `q u(n')`."""

    def __init__(self, label: str, *, sites: Role, p: float = 1.0, q: float = 0.0, b: float = 4.0) -> None:
        super().__init__(label)
        self.sites = sites
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops of a particle to the site on the right and back."""
        super()._prepare(context)
        n = context.get_value(f'{self.sites}.n')
        right = shift_member(n, 1)
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('p') * _departure_rate(n, context.get_value('b')),
                        'change': {n: -1, right: 1},
                    },
                },
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('q') * _departure_rate(right, context.get_value('b')),
                        'change': {right: -1, n: 1},
                    },
                },
            ),
        ]


def _zero_range_process(n_sites: int, random_state: int) -> System:
    """Return the zero-range process of three particles per site, scattered at random on a ring, run on Numba."""
    sites = np.random.default_rng(random_state).integers(0, n_sites, 3 * n_sites)
    occupations = np.bincount(sites, minlength=n_sites).astype(float)
    return System(
        components=[
            Element('sites', states={'n': occupations}, space=LatticeSpace(n_sites)),
            ZeroRangeHopsInteraction('hops', sites='sites'),
        ],
        backend=NumbaBackend(),
    )


class LookAheadInteraction(Interaction):
    """Update of every car to the position of the car a number of places ahead."""

    def __init__(
        self,
        label: str,
        *,
        cars: Role,
        offset: int = 1,
        boundary: str = 'periodic',
        fill: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.cars = cars
        self.offset = offset
        self.boundary = boundary
        self.fill = fill

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the read position."""
        super()._prepare(context)
        value = shift_member(context.get_value(f'{self.cars}.x'), self.offset, boundary=self.boundary, fill=self.fill)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.cars}.ahead'), update=value)]


class RingInteraction(Interaction):
    """Coupling of every member of a ring to the members on either side."""

    def __init__(
        self,
        label: str,
        *,
        cars: Role,
    ) -> None:
        super().__init__(label)
        self.cars = cars

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of a member from its neighbours on the ring."""
        super()._prepare(context)
        x = context.get_value(f'{self.cars}.x')
        self.laws_ = [DynamicLaw(target=x, rate=sin(shift_member(x, 1) - x) + 0.5 * sin(shift_member(x, -2) - x))]


def _ahead(backend, **settings):
    """Return the read positions of a group of four cars after one update."""
    system = System(
        components=[
            Element('cars', states={'ahead': 0.0}, constants={'x': [10.0, 11.0, 12.0, 13.0], 'n_members': 4}),
            LookAheadInteraction('look', cars='cars', **settings),
        ],
        backend=backend,
    )
    problem = system.prepare()._problem
    state = problem.update(0.0, problem.initial_state, problem.initial_constants)
    return problem.states.read(state, 'cars.ahead').tolist()


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
@pytest.mark.parametrize(
    ('settings', 'expected'),
    [
        ({}, [11.0, 12.0, 13.0, 10.0]),
        ({'boundary': 'fixed', 'fill': -1.0}, [11.0, 12.0, 13.0, -1.0]),
        ({'boundary': 'reflecting'}, [11.0, 12.0, 13.0, 13.0]),
        ({'offset': -1}, [13.0, 10.0, 11.0, 12.0]),
    ],
)
def test_shift_member_reads_the_member_along_the_group_order(backend, settings, expected):
    """Test that member `i` reads member `i + offset`, wrapped, mirrored, or filled past the ends."""
    assert _ahead(backend(), **settings) == expected


def test_shift_member_runs_the_same_on_both_backends():
    """Test that a ring of 1000 members with offset reads has the same trajectory on NumPy and Numba."""
    x = np.random.default_rng(0).uniform(0, 2 * np.pi, 1000)
    trajectories = []
    for backend in (NumpyBackend(), NumbaBackend()):
        system = System(
            components=[
                Element('cars', states={'x': x}, constants={'n_members': 1000}),
                RingInteraction('ring', cars='cars'),
            ],
            solver=RungeKuttaSolver(dt=0.01),
            backend=backend,
        )
        trajectory = system.prepare().simulate(horizon=_horizon(2, 0.5))
        assert trajectory.problem.backend == backend._get_name()
        trajectories.append(trajectory.get_values('cars.x'))
    np.testing.assert_allclose(trajectories[1], trajectories[0], rtol=1e-10)


def test_shift_member_of_a_single_element_raises_error():
    """Test that an offset read of a single element's state names the component and the state."""
    system = System(
        components=[
            Element('car', states={'ahead': 0.0}, constants={'x': 1.0}),
            LookAheadInteraction('look', cars='car'),
        ],
    )
    with pytest.raises(ValidationError, match=r'look reads car\.x at a member offset'):
        system.prepare()


class ShiftedGapInteraction(Interaction):
    """Update of every car to the position ahead plus a gap, a constant of the interaction."""

    def __init__(
        self,
        label: str,
        *,
        cars: Role,
        gap: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.cars = cars
        self.gap = gap

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the read position."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.cars}.ahead'),
                update=shift_member(s.get_value(f'{self.cars}.x') + s.get_value('gap'), 1),
            ),
        ]


def test_shift_member_reads_a_constant_of_an_interaction_as_it_is():
    """Test that a constant of an interaction read at a member offset is the same at every member."""
    system = System(
        components=[
            Element('cars', states={'ahead': 0.0}, constants={'x': [1.0, 2.0, 3.0], 'n_members': 3}),
            ShiftedGapInteraction('gap', cars='cars', gap=0.5),
        ],
    )
    problem = system.prepare()._problem
    state = problem.update(0.0, problem.initial_state, problem.initial_constants)
    assert problem.states.read(state, 'cars.ahead').tolist() == [2.5, 3.5, 1.5]


def test_shift_member_rejects_unknown_boundary():
    """Test that the boundary of an offset read is periodic, reflecting, or fixed."""
    with pytest.raises(ValidationError, match="'open'"):
        shift_member(symbol('x'), 1, boundary='open')


class HopInteraction(Interaction):
    """Hop of one particle from every site to the next one along the group order, at a rate equal to the occupation."""

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        boundary: str = 'periodic',
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.boundary = boundary

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hop to the next site."""
        super()._prepare(context)
        n = context.get_value(f'{self.sites}.n')
        self.laws_ = [
            DynamicLaw(
                jumps={'jump': {'frequency': n, 'change': {n: -1, shift_member(n, 1, boundary=self.boundary): 1}}},
            ),
        ]


def _hopping(occupations, boundary='periodic'):
    """Return a group of sites whose particles hop to the next site."""
    sites = Element(
        'sites',
        states={'n': np.asarray(occupations, dtype=float)},
        constants={'n_members': len(occupations)},
    )
    return System(components=[sites, HopInteraction('hop', sites='sites', boundary=boundary)])


@pytest.mark.parametrize('backend', [pytest.param(NumpyBackend, marks=pytest.mark.slow), NumbaBackend])
def test_jump_at_member_offset_conserves_particles_on_a_ring(backend):
    """Test that a hop to the next member of a ring keeps every particle and moves one per event."""
    system = _hopping(np.full(50, 3.0)).set_params(backend=backend()).prepare()
    problem = system._problem
    assert problem.jumps[0].size == 50
    np.testing.assert_array_equal(problem.stoichiometry, np.roll(np.eye(50), 1, axis=1) - np.eye(50))
    for seed in range(3):
        trajectory = system.set_params(random_state=seed).prepare().simulate(horizon=np.arange(21.0))
        totals = np.asarray(trajectory.get_values('sites.n')).sum(axis=1)
        assert (totals == 150).all()


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_jump_at_member_offset_leaves_past_a_fixed_end(backend):
    """Test that the hop of the last member past a fixed end removes the particle and changes no other member."""
    system = _hopping([0.0, 0.0, 0.0, 0.0, 1.0], boundary='fixed').set_params(backend=backend()).prepare()
    problem = system._problem
    assert problem.stoichiometry[4].tolist() == [0.0, 0.0, 0.0, 0.0, -1.0]
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=_horizon(100, 10))
    assert np.asarray(trajectory.get_values('sites.n'))[-1].tolist() == [0.0] * 5


@pytest.mark.slow
@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_jump_at_member_offset_matches_per_link_interactions(backend):
    """Test that a zero-range process of offset jumps and one of per-link interactions have one mean profile."""
    occupations = np.zeros(20)
    occupations[0] = 40.0
    sites = Element('sites', states={'n': occupations}, space=LatticeSpace(20))
    links = [
        ZeroRangeHopInteraction(f'hop_{index}', link=[f'sites[{index}]', f'sites[{(index + 1) % 20}]'], q=0.5)
        for index in range(20)
    ]
    systems = [
        System(components=[sites, ZeroRangeHopsInteraction('hops', sites='sites', q=0.5)]),
        System(components=[sites, *links]),
    ]
    profiles = []
    for system in systems:
        prepared = system.set_params(backend=backend(), random_state=np.random.default_rng(0)).prepare()
        finals = [
            np.asarray(
                prepared.simulate(horizon=_horizon(2, 2)).get_values('sites.n'),
            )[-1]
            for seed in range(200)
        ]
        profiles.append((np.mean(finals, axis=0), np.std(finals, axis=0) / np.sqrt(200)))
    (first, first_error), (second, second_error) = profiles
    assert (np.abs(first - second) <= 4 * np.hypot(first_error, second_error) + 1e-12).all()


@pytest.mark.benchmark
def test_jump_at_member_offset_compiles_many_sites_fast():
    """Test that a zero-range process of 1000 sites compiles one group law and runs until 5 within 10 seconds."""
    start = time.perf_counter()
    trajectory = _zero_range_process(1000, 0).prepare().simulate(horizon=5)
    assert time.perf_counter() - start < 10
    assert len(trajectory.problem.interactions) == 1
    assert [channels.size for channels in trajectory.problem.jumps] == [1000, 1000]


def test_member_lowering_shift_arguments():
    """Test `MemberLowering._shift_arguments` on a small case."""
    assert (
        str(MemberLowering._shift_arguments(shift_member(symbol('x'), -2, boundary='fixed', fill=1.0)))
        == "(x, -2, 'fixed', 1.0)"
    )
