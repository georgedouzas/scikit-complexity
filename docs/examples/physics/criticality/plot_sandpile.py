"""
# Bak-Tang-Wiesenfeld sandpile

Grains drop one at a time on random sites, and a site holding four grains topples, sending one grain to each
neighbour, which may topple in turn. Grains that fall off the open edges are lost. Without any tuning the pile
organizes itself into a critical state whose avalanches come in all sizes, from a single toppling to sweeps across
the whole lattice. The view shows the heights of a 48 x 48 pile, from zero (dark) to three grains (bright).
"""

# %%
# The example builds `SandpileSystem` from random stable heights. One unit of time is one dropped grain
# followed by the full avalanche it triggers. The observer saves every 50th grain with the default blueprint, whose
# primary view is the image of the heights.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg

from shared.checks import check_system, expect_error
from shared.physics.criticality import AvalancheInteraction
from skcomplex.core.analysis import FitLawResult, distribution, events, fit_law
from skcomplex.core.analysis.types import DataSource
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

KINDS = ('toppling', 'green', 'mean-size')


MAX_GREEN_SITES = 10_000


THRESHOLD = 4


@dataclass(frozen=True)
class AbelianSandpileResult:
    """Toppling matrix, lattice Green function, or mean avalanche size of an abelian sandpile.

    Args:
        kind:
            The kind of the result, `'toppling'`, `'green'`, or `'mean-size'`.

        shape:
            The shape of the lattice of the sandpile.

        toppling:
            The sparse toppling matrix `Delta` in the row-major order of the sites, for `'toppling'`.

        green:
            The inverse of the toppling matrix, whose entry `(i, j)` is the mean number of topplings at `j` after one
            grain falls on `i`, for `'green'`.

        mean_size:
            The mean number of topplings of an avalanche per grain, `(1 / N) sum_ij G_ij`, for `'mean-size'`.
    """

    kind: str
    shape: tuple[int, ...]
    toppling: scipy.sparse.csr_array | None = None
    green: Array | None = None
    mean_size: float | None = None


def abelian_sandpile(system: object, *, kind: str = 'toppling') -> AbelianSandpileResult:
    """Return the toppling matrix, the Green function, or Dhar's mean avalanche size of a sandpile.

    The Bak-Tang-Wiesenfeld sandpile is abelian: the order in which sites topple does not change the final heights, so
    its toppling matrix `Delta`, the threshold on the diagonal and minus one for every pair of neighbouring sites, holds
    its statistics. A grain that falls on site `i` makes `G_ij = (Delta^-1)_ij` topplings at site `j` on average, so
    Dhar's mean avalanche size is `(1 / N) sum_ij G_ij`, which grows as `L^2` with the side `L` of the lattice. The
    open edges make the matrix invertible, since an edge site loses the grains its missing neighbours would receive.
    It gives the avalanches of a sandpile, the relaxation of a stressed fault, and the spread of overloads.

    Args:
        system:
            The `SandpileSystem`, prepared or not, with fixed neighbours.

        kind:
            What to return. `'toppling'` gives the sparse toppling matrix. `'green'` gives its dense inverse, the
            lattice Green function, for lattices of at most `MAX_GREEN_SITES` sites. `'mean-size'` gives the mean
            avalanche size from one sparse linear solve, without the inverse.

    Returns:
        result:
            The toppling matrix, the Green function, or the mean avalanche size.

    Raises:
        AnalysisError:
            The kind is unknown, the system is no `SandpileSystem`, it has random neighbours, or the lattice is too
            large for the dense Green function.

    See Also:
        crackling_noise: Measures the scaling of the avalanches of a run.
    """
    if kind not in KINDS:
        error_msg = f'abelian_sandpile has kind={kind!r}. Use one of {", ".join(KINDS)}.'
        raise AnalysisError(error_msg)
    if not isinstance(system, SandpileSystem):
        error_msg = (
            f'abelian_sandpile reads a SandpileSystem, whose toppling matrix is fixed, but it was given '
            f'{type(system).__name__}.'
        )
        raise AnalysisError(error_msg)
    if system.neighbors == 'random':
        error_msg = (
            'abelian_sandpile reads a sandpile with fixed neighbours. Random neighbours change at every toppling, so '
            'the pile has no toppling matrix.'
        )
        raise AnalysisError(error_msg)
    shape = tuple(int(size) for size in system.shape)
    sites = int(np.prod(shape))
    nodes = [tuple(reversed(index)) for index in np.ndindex(*shape)]
    adjacency = nx.to_scipy_sparse_array(nx.grid_graph(dim=shape), nodelist=nodes, format='csr')
    toppling = scipy.sparse.csr_array(THRESHOLD * scipy.sparse.eye_array(sites, format='csr') - adjacency)
    if kind == 'toppling':
        return AbelianSandpileResult(kind, shape, toppling=toppling)
    if kind == 'green':
        if sites > MAX_GREEN_SITES:
            error_msg = (
                f'The lattice has {sites} sites, more than the {MAX_GREEN_SITES} whose dense Green function fits in '
                "memory. Use kind='mean-size', which solves the toppling matrix without its inverse."
            )
            raise AnalysisError(error_msg)
        return AbelianSandpileResult(kind, shape, green=scipy.linalg.inv(toppling.toarray()))
    solution = scipy.sparse.linalg.spsolve(scipy.sparse.csc_array(toppling), np.ones(sites))
    return AbelianSandpileResult(kind, shape, mean_size=float(np.mean(solution)))


MIN_POINTS = 2


SHAPE_GRID = 50


@dataclass(frozen=True)
class CracklingNoiseResult:
    """Crackling-noise scaling of avalanches.

    The avalanches are those of an activity series or the relaxations of a lattice.

    Args:
        labels:
            The label of the series.

        sizes:
            The sum of the values of every avalanche.

        durations:
            The number of samples of every avalanche.

        shapes:
            The profile of every avalanche, of a series or of records.

        exponent:
            The exponent `gamma` of the mean size against the duration.

        predicted:
            The exponent `(tau_T - 1) / (tau_S - 1)`, or `nan` without both exponents.

        mean_shapes:
            The mean shape of every chosen duration, scaled to unit mean height, on a grid of 0 to 1.

        shape_spread:
            The mean over the inner 80 percent of the scaled time of the relative difference between the largest and
            the smallest mean shape of the chosen durations, `nan` with fewer than 2 of them.
    """

    labels: list[str]
    sizes: Array
    durations: Array
    shapes: list[Array]
    exponent: float
    predicted: float
    mean_shapes: dict[int, Array]
    shape_spread: float


def crackling_noise(
    source: DataSource,
    *,
    variables: Sequence[str] | None = None,
    threshold: float = 0.0,
    durations: Sequence[int] = (),
    min_count: int = 10,
    min_duration: int = 1,
    size_exponent: float | None = None,
    duration_exponent: float | None = None,
) -> CracklingNoiseResult:
    """Return the crackling-noise scaling of avalanches.

    The avalanches are those of an activity series or the relaxations of a lattice.

    It finds the avalanches as the events of kind `'excursions'`, then fits the exponent `gamma` of the mean size
    against the duration, `<S>(T) ~ T^gamma`, predicts it as `(tau_T - 1) / (tau_S - 1)` from the exponents of the
    size and duration laws, such as those `fit_law(..., kind='power')` fits, and collapses the mean shapes of the chosen
    `durations`, which agree after scaling at a critical point.

    Args:
        source:
            The trajectory, an array that holds the activity series, or records of avalanches.

        variables:
            The one variable of a trajectory to read, or `None` for the only scalar series.

        threshold:
            The activity an avalanche exceeds at every step, subtracted from its profile.

        durations:
            The durations whose mean shapes are compared.

        min_count:
            The fewest avalanches of a duration used in the fit of the mean size.

        min_duration:
            The shortest duration used in the fit of the mean size.

        size_exponent:
            The exponent `tau_S` of the power law of the sizes, or `None` to leave out the prediction.

        duration_exponent:
            The exponent `tau_T` of the power law of the durations, or `None` to leave out the prediction.

    Returns:
        result:
            The avalanches, the exponent of the mean size and its prediction, and the mean shapes.

    Raises:
        AnalysisError:
            The fewest avalanches of a duration is not positive, or fewer than 2 durations have that many avalanches.
    """
    if min_count < 1:
        error_msg = f'crackling_noise has min_count={min_count!r}. Use a positive value.'
        raise AnalysisError(error_msg)
    found = events(source, kind='excursions', kind_params={'threshold': threshold}, variables=variables)
    sizes = np.asarray(found.sizes, dtype=float)
    lasting = np.asarray(found.durations, dtype=float)
    shapes = list(found.shapes or [])
    distinct, counts = np.unique(lasting, return_counts=True)
    kept = distinct[(counts >= min_count) & (distinct >= max(min_duration, 1))]
    if kept.size < MIN_POINTS:
        error_msg = (
            f'Fewer than {MIN_POINTS} durations have {min_count} avalanches. Give more avalanches or lower '
            '`min_count`.'
        )
        raise AnalysisError(error_msg)
    means = np.asarray([sizes[lasting == duration].mean() for duration in kept])
    predicted = float('nan')
    if size_exponent is not None and duration_exponent is not None:
        predicted = float((duration_exponent - 1) / (size_exponent - 1))
    mean_shapes = {
        int(duration): _mean_shape([shape for shape in shapes if shape.size == duration])
        for duration in durations
        if any(shape.size == duration for shape in shapes)
    }
    shape_spread = float('nan')
    if len(mean_shapes) >= MIN_POINTS:
        stacked = np.asarray(list(mean_shapes.values()))
        inner = slice(SHAPE_GRID // 10, SHAPE_GRID - SHAPE_GRID // 10)
        spread = (stacked.max(axis=0) - stacked.min(axis=0))[inner] / stacked.mean(axis=0)[inner]
        shape_spread = float(np.mean(spread))
    return CracklingNoiseResult(
        found.labels,
        sizes,
        lasting,
        shapes,
        float(np.polyfit(np.log(kept), np.log(means), 1)[0]),
        predicted,
        mean_shapes,
        shape_spread,
    )


def _mean_shape(shapes: list[Array]) -> Array:
    """Return the mean profile of avalanches of one duration over the mean height.

    The profile lies on a grid of 0 to 1.
    """
    profiles = np.asarray(shapes, dtype=float)
    grid = np.linspace(0, 1, SHAPE_GRID)
    steps = np.linspace(0, 1, profiles.shape[1])
    mean = profiles.mean(axis=0)
    return np.interp(grid, steps, mean / mean.mean())


SANDPILE_NEIGHBORS = ('fixed', 'random')


class SandpileSystem(BaseSystem):
    """The Bak-Tang-Wiesenfeld sandpile on a lattice with open edges.

    The pile starts from random stable heights.

    Its avalanches are recorded as `avalanche` events with their sizes, the number of topplings, their durations, their
    areas, and their profiles, the toppling sites of every round. With `neighbors='random'` a toppling site sends each
    of its four grains to a site drawn uniformly among all sites at every toppling, and the grain stays in the pile
    with the probability `conservation` and leaves it otherwise, the mean-field sandpile R2-MF of Jensen. Without the
    loss a pile with random neighbours has no edge to lose grains through, so it never stabilises. The system has the
    heights `pile.height`.

    Args:
        shape:
            The number of rows and columns.

        neighbors:
            `'fixed'` for the four neighbours of the lattice, or `'random'` for sites drawn afresh at every toppling.

        conservation:
            The probability that a grain sent to a random site stays in the pile, in `(0, 1)`, unused with fixed
            neighbours.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial heights.

        observables:
            The observables compiled with the problem and recorded at every frame.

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

    Raises:
        ValidationError:
            The neighbours are unknown, or random neighbours have a conservation outside `(0, 1)`.

    References:
        - Bak, Tang, and Wiesenfeld 1987
        - Charbonneau 2017
    """

    _topics = ('lattice', 'avalanches', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        neighbors: str = 'fixed',
        conservation: float = 0.99,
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
            label,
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
        self.shape = shape
        self.neighbors = neighbors
        self.conservation = conservation

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The neighbours are unknown, or random neighbours have a conservation outside `(0, 1)`.
        """
        super()._check()
        if self.neighbors not in SANDPILE_NEIGHBORS:
            error_msg = (
                f'The neighbors of {self._get_owner()} are {self.neighbors!r}. Use one of '
                f'{", ".join(SANDPILE_NEIGHBORS)}.'
            )
            raise ValidationError(error_msg)
        if self.neighbors == 'random' and not 0 < self.conservation < 1:
            error_msg = (
                f'The conservation of {self._get_owner()} is {self.conservation!r}, the probability to keep grains '
                'sent to random neighbours. A pile with no loss never stabilises, so give a conservation in (0, 1), '
                'such as 0.99.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Bak-Tang-Wiesenfeld sandpile, which starts from random stable heights."""
        heights = check_random_state(self.random_state).integers(0, 4, size=tuple(self.shape)).astype(float)
        space = LatticeSpace(tuple(self.shape), boundary='fixed')
        return System(
            self.label,
            elements=[Element('pile', values={'height': heights.ravel()}, space=space)],
            interactions=[
                AvalancheInteraction(
                    'avalanche',
                    target='pile',
                    neighbors=self.neighbors,
                    conservation=self.conservation if self.neighbors == 'random' else 1.0,
                ),
            ],
        )


SYSTEM = 'sandpile'

system = SandpileSystem(shape=(48, 48), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 50.0)

# %%
# Self-organized criticality
# --------------------------
# The mean height should rise from its random start to a plateau near `2.1` grains and stay there, the critical
# state. Each avalanche is recorded as an event with its number of topplings. In the critical state the density of
# sizes should follow a power law `P(s) ~ s^-tau` with `tau` near `1.2` on the square lattice over two decades, up
# to a cutoff set by the size of the lattice where it falls off steeply.

heights = trajectory.get_values('pile.height').mean(axis=1)
found = events(
    [record for record in trajectory.events if record.time > 5000 and record.size > 0],
    kind='excursions',
)
histogram = distribution(found.sizes, kind='histogram', kind_params={'bins': 20, 'log': True})
edges, density = histogram.edges, histogram.density
centers = np.sqrt(edges[1:] * edges[:-1])
shown = density > 0

fig, (pile, laws) = plt.subplots(1, 2, figsize=(10, 4))
pile.plot(np.arange(len(heights)) * 50, heights)
pile.set_xlabel('grains dropped')
pile.set_ylabel('mean height')
pile.set_title('The pile drives itself to the critical state')
laws.loglog(centers[shown], density[shown], 'o', label=f'{len(found.sizes)} avalanches')
guide = np.logspace(0, 2.5, 50)
reference = density[shown][0] * (centers[shown][0] / guide) ** 1.2
laws.loglog(guide, reference, color='black', label='s^-1.2')
laws.set_xlabel('avalanche size s (topplings)')
laws.set_ylabel('probability density')
laws.set_title('Avalanches of all sizes')
laws.legend()
fig.tight_layout()
plt.show()

# %%
# Dhar's mean avalanche size
# --------------------------
# The sandpile is abelian, so its toppling matrix gives its statistics exactly. A grain that falls on a random site
# makes on average `(1 / N) sum_ij G_ij` topplings, where `G` is the inverse of the toppling matrix, the lattice Green
# function. The topplings per grain of the simulated pile after its transient should agree with that mean size, which
# grows as the squared side of the lattice.

dropped = trajectory.times[-1] - 5000
simulated = sum(record.size for record in trajectory.events if record.time >= 5000) / dropped
sides = np.array([8, 16, 32, 48, 64])
means = [abelian_sandpile(SandpileSystem(shape=(side, side)), kind='mean-size').mean_size for side in sides]

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(sides, means, 'o-', label='mean size from the toppling matrix')
ax.loglog([48], [simulated], 's', color='black', label='simulated 48 x 48 pile')
ax.set_xlabel('side of the lattice')
ax.set_ylabel('topplings per grain')
ax.set_title('The mean avalanche size grows as the squared side')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must: the toppling matrix and its Green function are those of
# the lattice, the mean avalanche size grows as the squared side and agrees with a simulated pile, the pile stays
# stable with avalanche sizes on a power law, a pile with random neighbours needs a loss and then has mean-field
# avalanches, and the crackling-noise analysis finds the excursions, the scaling of the mean size with the
# duration, and the collapse of the avalanche shapes. The power law and the stability are read from the run above.


def _exponent(values, minimum) -> FitLawResult:
    """Return the discrete power law fitted above a fixed lower cutoff."""
    return fit_law(values, kind='power', kind_params={'minimum': minimum, 'discrete': True, 'n_resamples': 0})


def _galton_watson(rng, trees):
    """Return the activity of critical Galton-Watson trees with Poisson offspring of mean 1, one generation a step.

    The trees follow one another, each followed by a silent step, so that every tree is one avalanche.
    """
    alive, active = np.arange(trees), np.ones(trees, dtype=np.int64)
    durations = np.zeros(trees, dtype=np.int64)
    history = []
    while alive.size and len(history) < 5000:
        history.append((alive, active))
        durations[alive] += 1
        active = rng.poisson(active)
        alive, active = alive[active > 0], active[active > 0]
    starts = np.concatenate([[0], np.cumsum(durations + 1)[:-1]])
    activity = np.zeros(int(np.sum(durations + 1)))
    for generation, (ids, members) in enumerate(history):
        activity[starts[ids] + generation] = members
    return activity


check_system(SandpileSystem(shape=(48, 48), random_state=0))
toppling = abelian_sandpile(SandpileSystem(shape=(3, 3))).toppling.toarray()
assert toppling.shape == (9, 9)
assert np.diag(toppling).tolist() == [4.0] * 9
assert int((toppling == -1).sum()) == 24
assert toppling[4, [1, 3, 5, 7]].tolist() == [-1.0] * 4
green = abelian_sandpile(SandpileSystem(shape=(8, 8)), kind='green').green
np.testing.assert_allclose(green, green.T)
assert (green > 0).all()
np.testing.assert_allclose(abelian_sandpile(SandpileSystem(shape=(8, 8))).toppling @ green, np.eye(64), atol=1e-10)
small = abelian_sandpile(SandpileSystem(shape=(32, 32)), kind='mean-size').mean_size
large = abelian_sandpile(SandpileSystem(shape=(64, 64)), kind='mean-size').mean_size
assert abs(large / small - 4) <= 0.4
pile = SandpileSystem(shape=(16, 16), random_state=0).prepare()
grains, transient = 40_000, 4_000
found = pile.simulate(horizon=np.arange(0.0, 2 * transient + 1.5 * grains, transient + grains)).events
topplings = sum(event.size for event in found if event.time >= transient) / grains
assert abs(topplings / abelian_sandpile(pile, kind='mean-size').mean_size - 1) <= 0.05
with expect_error(AnalysisError, 'change at every toppling'):
    abelian_sandpile(SandpileSystem(neighbors='random'))
with expect_error(AnalysisError, 'SandpileSystem'):
    abelian_sandpile(System(elements=[Element('pile', values={'height': 0.0})]))
with expect_error(AnalysisError, 'toppling, green, mean-size'):
    abelian_sandpile(SandpileSystem(), kind='inverse')
with expect_error(AnalysisError, "kind='mean-size'"):
    abelian_sandpile(SandpileSystem(shape=(128, 128)), kind='green')
sizes = np.asarray([event.size for event in trajectory.events if event.time > 8_000])
assert (trajectory.get_values('pile.height') < 4).all()
assert sizes.max() > 1000
assert {event.label for event in trajectory.events} == {'avalanche'}
histogram = distribution(sizes, kind='histogram', kind_params={'bins': 20, 'log': True})
centers = np.sqrt(histogram.edges[1:] * histogram.edges[:-1])
decades = (centers >= 1) & (centers <= 100) & (histogram.density > 0)
assert 1.0 <= -np.polyfit(np.log(centers[decades]), np.log(histogram.density[decades]), 1)[0] <= 1.3
random_pile = SandpileSystem(shape=(32, 32), neighbors='random', conservation=0.999, random_state=0).prepare()
run = random_pile.simulate(horizon=np.arange(41) * 1000.0)
sizes = np.asarray([event.size for event in run.events if event.time > 10_000])
fitted = fit_law(sizes, kind='power', kind_params={'minimum': 1, 'maximum': 300, 'discrete': True, 'n_resamples': 0})
assert run.get_lattice('pile.height').max() < 4
assert abs(fitted.exponent - 1.5) <= 0.15
with expect_error(ValidationError, 'never stabilises'):
    SandpileSystem(neighbors='random', conservation=1.0).prepare()
with expect_error(ValidationError, 'The neighbors of'):
    SandpileSystem(neighbors='ring').prepare()
activity = _galton_watson(np.random.default_rng(0), 1000)
crackling = crackling_noise(activity, min_count=1)
excursions = events(activity, kind='excursions')
np.testing.assert_array_equal(crackling.sizes, excursions.sizes)
np.testing.assert_array_equal(crackling.durations, excursions.durations)
found = events(_galton_watson(np.random.default_rng(1), 100_000), kind='excursions')
crackling = crackling_noise(
    _galton_watson(np.random.default_rng(2), 1_000_000),
    durations=(20, 40, 80),
    min_duration=10,
    size_exponent=_exponent(found.sizes, 10).exponent,
    duration_exponent=_exponent(found.durations, 10).exponent,
)
assert abs(crackling.exponent - 2) <= 0.1
assert abs(crackling.exponent - crackling.predicted) <= 0.15
assert crackling.shape_spread < 0.1
assert sorted(crackling.mean_shapes) == [20, 40, 80]
with expect_error(AnalysisError, 'Fewer than 2 durations'):
    crackling_noise([0, 1, 0, 1, 0, 1, 0])
with expect_error(AnalysisError, 'min_count=0'):
    crackling_noise([0, 1, 0, 1], min_count=0)
run = SandpileSystem(shape=(48, 48), random_state=0).prepare().simulate(horizon=np.array([0.0, 30_000.0]))
crackling = crackling_noise(run.events, durations=(10, 20, 40), min_duration=5)
assert sorted(crackling.mean_shapes) == [10, 20, 40]
for shape in crackling.mean_shapes.values():
    middle = shape[20:30].mean()
    assert middle > shape[:5].mean()
    assert middle > shape[-5:].mean()
assert 1.5 < crackling.exponent < 2.1
