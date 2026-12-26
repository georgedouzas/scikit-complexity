"""Test the coarse-graining of agents into fields, and of members into densities over the values of a state."""

import math
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.analysis import coarse_grain, spectrum
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import moment
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.errors import AnalysisError
from skcomplex.systems import System
from skcomplex.types import Observable

from ..conftest import DrawingInteraction, _ising

CLASSES = np.arange(9.0)


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount, or one per site of a space."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[npt.ArrayLike, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


def density(s):
    """Return the density of a distribution."""
    return moment(s.x, 0, CLASSES)


def mean_class(s):
    """Return the mean class of a distribution."""
    return moment(s.x, 1, CLASSES, normalized=True)


def _run_and_tumble_step(agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
    """Run an agent one step along its direction on the periodic square, then tumble it at random."""
    speed, width = float(system.get_parameter('speed')), float(system.get_parameter('width'))
    theta = float(agent.get_value('theta'))
    position = np.asarray(agent.location, dtype=float) + speed * np.array([math.cos(theta), math.sin(theta)])
    agent.move_to(tuple(float(item) for item in np.mod(position, width)))
    if system.random_state.random() < -math.expm1(-float(system.get_parameter('tumble_rate'))):
        agent.set_value('theta', float(system.random_state.uniform(0.0, 2 * math.pi)))


def _run_and_tumble_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the run and tumble of every agent."""
    return [DynamicLaw(target=s.target, update=_run_and_tumble_step)]


def _run_and_tumble(
    *,
    n_agents: int = 100,
    speed: float = 0.1,
    tumble_rate: float = 0.1,
    size: float = 10.0,
    random_state: int | None = None,
) -> System:
    """Return the run-and-tumble agents `bacteria` on a periodic square, at uniform positions and directions."""
    rng = np.random.default_rng(random_state)
    positions, angles = rng.uniform(0.0, size, (n_agents, 2)), rng.uniform(0.0, 2 * math.pi, n_agents)
    bacteria = Element(
        'bacteria',
        values={'x': positions[:, 0], 'y': positions[:, 1], 'theta': angles},
        n_members=n_agents,
        space=ContinuousSpace(extent=(size, size), boundary='periodic'),
    )
    run = DrawingInteraction(
        'run',
        roles={'target': 'bacteria'},
        params={'speed': speed, 'tumble_rate': tumble_rate, 'width': size},
        laws=_run_and_tumble_laws,
    )
    return System(elements=[bacteria], interactions=[run], random_state=random_state)


def _coarse_grain(positions: object, shape: list[int], **settings: object) -> np.ndarray:
    """Return the field of agents coarse-grained on a grid."""
    return coarse_grain(positions, shape=shape, **settings).field


def test_coarse_grain_density():
    """Test that 10,000 agents coarse-grained on a 32 by 32 grid sum to 10,000 and have a structure factor."""
    rng = np.random.default_rng(6)
    density = _coarse_grain(rng.random((10_000, 2)) * 5, [32, 32], box=[5.0, 5.0])
    assert density.sum() == 10_000
    assert spectrum(density, kind='structure-factor').power.size > 0
    polarization = _coarse_grain(rng.random((100, 2)), [4, 4], box=[1.0, 1.0], values=np.ones((100, 2)))
    assert polarization.shape == (4, 4, 2)
    with pytest.raises(AnalysisError, match='one entry per dimension'):
        coarse_grain(np.zeros((3, 2)), shape=[4], box=[1.0, 1.0])


def test_coarse_grain_agents_of_a_trajectory():
    """Test that the walkers of a trajectory give one grid per frame in the box of their space."""
    trajectory = _run_and_tumble(n_agents=50, random_state=0).prepare().simulate(horizon=3)
    field = _coarse_grain(trajectory, [5, 5])
    assert field.shape == (4, 5, 5)
    assert np.all(field.sum(axis=(1, 2)) == 50)
    with pytest.raises(AnalysisError, match='needs the sides of the box'):
        coarse_grain(np.zeros((3, 2)), shape=[5, 5])


def test_density_over_a_state():
    """Test that the wealth of 1,000 traders over 20 values gives the fractions nearest every value, summing to 1."""
    wealth = np.random.default_rng(0).exponential(5.0, size=1000)
    values = np.linspace(0.0, 19.0, 20)
    densities = coarse_grain(wealth, over=values).field
    nearest = np.argmin(np.abs(wealth[:, None] - values[None, :]), axis=1)
    np.testing.assert_allclose(densities, np.bincount(nearest, minlength=20) / 1000)
    assert densities.sum() == pytest.approx(1.0)


def test_density_over_a_state_bins_to_the_nearest_value():
    """Test that values between two given values count at the nearest one, and values outside at the closest end."""
    densities = coarse_grain([-1.0, 0.4, 0.6, 1.5, 9.0], over=[0.0, 1.0, 2.0]).field
    np.testing.assert_allclose(densities, [0.4, 0.4, 0.2])


def test_density_over_a_state_starts_a_distribution():
    """Test that the densities of 1,000 traders start a distribution of density 1 whose mean is the traders' mean."""
    wealth = np.random.default_rng(0).integers(0, 9, size=1000).astype(float)
    densities = coarse_grain(wealth, over=CLASSES).field
    distribution = AmountElement('wealth', x=densities, space=LatticeSpace(9, boundary='fixed'))
    system = System(elements=[distribution])
    observables = [
        Observable('density', density, group='wealth'),
        Observable('mean', mean_class, group='wealth'),
    ]
    trajectory = system.set_params(observables=observables).prepare().simulate(horizon=np.arange(1.0))
    assert trajectory.get_values('density')[0] == pytest.approx(1.0)
    assert trajectory.get_values('mean')[0] == pytest.approx(wealth.mean())


def test_density_over_a_state_of_a_trajectory():
    """Test that the members of a group of a trajectory give one density per frame over the values of a state."""
    wealth = np.random.default_rng(1).integers(0, 9, size=50).astype(float)
    traders = Element('traders', values={'wealth': wealth}, n_members=50)
    hold = Interaction(
        'hold',
        roles={'target': 'traders'},
        laws=lambda s: [DynamicLaw(target=s.target.wealth.diff(s.t), rate=0)],
    )
    trajectory = System(elements=[traders], interactions=[hold]).prepare().simulate(horizon=np.arange(3.0))
    analysis = coarse_grain(trajectory, over=CLASSES, state='traders.wealth')
    assert analysis.field.shape == (3, 9)
    np.testing.assert_allclose(analysis.field.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'over': [1.0, 0.0]}, 'increasing vector'),
        ({'over': [0.0, 1.0], 'values': [1.0]}, 'takes no `values`'),
        ({'state': 'traders.wealth'}, 'Set `over`'),
    ],
)
def test_density_over_a_state_rejects_bad_settings(settings, message):
    """Test that the analysis rejects values that are not increasing, weights, and a state without values."""
    with pytest.raises(AnalysisError, match=message):
        coarse_grain(np.zeros((3, 2)), **settings)


def test_coarse_grain_takes_the_majority_of_every_block():
    """Test that 3 by 3 blocks of a 9 by 9 spin lattice hold the sign of the sum of their spins."""
    spins = np.random.default_rng(0).choice([-1.0, 1.0], size=(9, 9))
    field = coarse_grain(spins, blocks=3).field
    expected = np.sign(spins.reshape(3, 3, 3, 3).sum(axis=(1, 3)))
    assert field.shape == (3, 3)
    np.testing.assert_array_equal(field, expected)


def test_coarse_grain_takes_the_mean_of_every_block():
    """Test that the mean method gives the mean of every block, one side per axis."""
    lattice = np.arange(24.0).reshape(4, 6)
    field = coarse_grain(lattice, blocks=(2, 3), method='mean').field
    np.testing.assert_allclose(field, [[4.0, 7.0], [16.0, 19.0]])


def test_coarse_grain_breaks_ties_of_blocks_by_its_tie_rule():
    """Test that a block of two up and two down spins takes the tie value, or one of both spins at random."""
    spins = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert coarse_grain(spins, blocks=2, tie=0.0).field.tolist() == [[0.0]]
    assert coarse_grain(spins, blocks=2, random_state=0).field.item() in {-1.0, 1.0}


def test_coarse_grain_needs_blocks_that_divide_the_lattice():
    """Test that blocks that do not divide a side raise an error naming the sides and the blocks."""
    with pytest.raises(AnalysisError, match=r'blocks=3 for a lattice of sides \(10, 10\)'):
        coarse_grain(np.ones((10, 10)), blocks=3)


def test_coarse_grain_gives_the_blocks_of_every_frame_of_a_trajectory():
    """Test that a trajectory of an Ising lattice gives one lattice of block spins per frame."""
    trajectory = _ising(shape=8, temperature=2.0, random_state=0).prepare().simulate(horizon=2)
    field = coarse_grain(trajectory, blocks=2).field
    assert field.shape == (3, 4, 4)
    assert set(np.unique(field)) <= {-1.0, 1.0}
