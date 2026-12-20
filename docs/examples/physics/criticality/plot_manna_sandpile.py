"""
# Manna sandpile

Grains drop one at a time on random sites, and a site holding two or more grains topples, sending two grains each to
a randomly chosen neighbour. Grains that fall off the open edges are lost. The randomness of the toppling puts the
Manna system in another universality class than the deterministic Bak-Tang-Wiesenfeld pile, but it organizes itself
into a critical state in the same way, with avalanches of all sizes. The view shows the heights of a 32 x 32 pile,
empty (dark) or holding one grain (bright), between avalanches.
"""

# %%
# The example builds `MannaSandpileSystem` from random stable heights. One unit of time is one dropped grain
# followed by the full avalanche it triggers. The observer saves every 30th grain with the default blueprint, whose
# primary view is the image of the heights.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system, expect_error
from shared.physics.avalanches import TopplingInteraction
from shared.physics.criticality import AvalancheInteraction
from skcomplex.core.analysis import distribution, events
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

MANNA_THRESHOLD = 2


class MannaSandpileSystem(BaseSystem):
    """The Manna sandpile.

    It is a stochastic sandpile of another universality class than Bak-Tang-Wiesenfeld.

    The pile starts from random stable heights of 0 or 1 grain, and its avalanches are recorded as `avalanche` events
    with their sizes, durations, and areas. The system has the heights `pile.height`.

    Args:
        shape:
            The number of rows and columns.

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

    References:
        - Manna 1991
        - Jensen 2023
    """

    _topics = ('lattice', 'avalanches', 'power law', 'stochastic')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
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

    def _build_system(self) -> System:
        """Return the Manna sandpile, a stochastic sandpile of another universality class than Bak-Tang-Wiesenfeld."""
        heights = (
            check_random_state(self.random_state).integers(0, MANNA_THRESHOLD, size=tuple(self.shape)).astype(float)
        )
        space = LatticeSpace(tuple(self.shape), boundary='fixed')
        return System(
            self.label,
            elements=[Element('pile', values={'height': heights.ravel()}, space=space)],
            interactions=[
                AvalancheInteraction('avalanche', target='pile', threshold=MANNA_THRESHOLD, relaxation='random'),
            ],
        )


SYSTEM = 'manna_sandpile'

system = MannaSandpileSystem(shape=(32, 32), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 30.0)

# %%
# Self-organized criticality
# --------------------------
# The density of grains should rise from its random start to a plateau near the critical density `0.68` of the
# two-dimensional Manna class and stay there. Each avalanche is recorded as an event with its number of topplings.
# In the critical state the density of sizes should follow a power law `P(s) ~ s^-tau` with `tau` near `1.27`, the
# Manna exponent, over two decades, up to a cutoff set by the size of the lattice where it falls off steeply.

heights = trajectory.get_values('pile.height').mean(axis=1)
found = events(
    [record for record in trajectory.events if record.time > 3000 and record.size > 0],
    kind='excursions',
)
histogram = distribution(found.sizes, kind='histogram', kind_params={'bins': 20, 'log': True})
edges, density = histogram.edges, histogram.density
centers = np.sqrt(edges[1:] * edges[:-1])
shown = density > 0

fig, (pile, laws) = plt.subplots(1, 2, figsize=(10, 4))
pile.plot(np.arange(len(heights)) * 30, heights)
pile.set_xlabel('grains dropped')
pile.axhline(0.68, color='gray', linestyle='--', label='critical density 0.68')
pile.legend()
pile.set_ylabel('grains per site')
pile.set_title('The pile drives itself to the critical state')
laws.loglog(centers[shown], density[shown], 'o', label=f'{len(found.sizes)} avalanches')
guide = np.logspace(0, 2.5, 50)
reference = density[shown][0] * (centers[shown][0] / guide) ** 1.27
laws.loglog(guide, reference, color='black', label='s^-1.27')
laws.set_xlabel('avalanche size s (topplings)')
laws.set_ylabel('probability density')
laws.set_title('Avalanches of all sizes')
laws.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Manna pile stays stable between grains and fills
# to a critical density. The checks of the shared toppling interaction follow: a sandpile with a dropped grain
# has avalanche sizes on a power law, the relaxations keep or pass on the grains as they should, random parcels
# and random neighbours settle the pile, invalid settings are refused, and a renamed target relaxes alike.


class _SiteElement(Element):
    """Sites with a height, one per site of a space."""

    def __init__(self, label: str, *, height: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.height = height


class _PileInteraction(TopplingInteraction):
    """Cascade that binds its sites as `pile`."""

    def __init__(self, label: str, *, pile: Role, **arguments: object) -> None:
        super().__init__(label, target=pile, **arguments)
        self.pile = pile

    def _get_role(self, role: str) -> str:
        """Return `pile` for the target."""
        return 'pile' if role == 'target' else role


def _drop(values, *, random, **kwargs):
    """Return the heights with one grain dropped on a random site."""
    following = values.copy()
    following[tuple(random.integers(size) for size in values.shape)] += 1
    return following


def _cascade(space, heights, threshold, until, seed=0, **arguments):
    """Return the trajectory of a cascade over the sites of a space, run for some steps."""
    sites = System(
        elements=[_SiteElement('sites', height=heights, space=space)],
        interactions=[TopplingInteraction('cascade', target='sites', state='height', threshold=threshold, **arguments)],
        random_state=seed,
    )
    return sites.prepare().simulate(horizon=np.arange(0.0, until + until / 2, until))


check_system(MannaSandpileSystem(shape=(32, 32), random_state=0))
run = MannaSandpileSystem(shape=(16, 16), random_state=0).prepare().simulate(horizon=np.arange(31) * 100.0)
heights = run.get_lattice('pile.height')
assert heights.max() < 2
assert run.events
assert 0.55 < heights[-1].mean() < 0.75
side, runs = 50, 100
start = np.random.default_rng(0).integers(0, 4, size=(side, side)).astype(float)
run = _cascade(LatticeSpace((side, side), boundary='fixed'), start, 4, 12000, share=1, drive=_drop)
sizes = np.array([event.size for event in run.events if event.time > 4000])
edges = np.logspace(0, 2.5, 11)
counts, _ = np.histogram(sizes, bins=edges)
centers, density = np.sqrt(edges[1:] * edges[:-1]), counts / np.diff(edges) / sizes.size
logarithms = np.log10(density)
slope, intercept = np.polyfit(np.log10(centers), logarithms, 1)
residuals = logarithms - (slope * np.log10(centers) + intercept)
assert np.all(counts > 0)
assert -1.5 < slope < -0.9
assert 1 - residuals.var() / logarithms.var() > 0.95
assert all(event.label == 'cascade' for event in run.events)
ring = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
run = _cascade(LatticeSpace(5), [0.0, 1.0, 3.0, 1.0, 0.0], 2, 1, share=1, neighborhood=ring)
assert run.states[-1].tolist() == [1.0] * 5
(event,) = run.events
assert (event.size, event.duration) == (4, 3)
run = _cascade(
    NetworkSpace(nx.path_graph(3)),
    [0.0, 1.2, 0.1],
    1.0,
    1,
    share=0.5,
    neighborhood=Neighborhood('adjacency', {'center': True}),
    relaxation='reset',
)
assert np.allclose(run.states[-1], [0.6, 0.0, 0.7])
(event,) = run.events
assert event.size == 1
start = np.zeros((9, 9))
start[4, 4] = 2.0
single = 0
for seed in range(runs):
    run = _cascade(LatticeSpace((9, 9), boundary='fixed'), start.ravel(), 2, 1, seed, share=1, relaxation='random')
    following = run.states[-1].reshape(9, 9)
    (event,) = run.events
    assert following.sum() == 2.0
    if event.size == 1:
        single += 1
        assert following[4, 4] == 0.0
        assert sorted(following[[3, 5, 4, 4], [4, 4, 3, 5]].tolist()) == [0.0, 0.0, 1.0, 1.0]
assert abs(single / runs - 3 / 4) <= 3 * np.sqrt(3 / 16 / runs)
run = _cascade(
    LatticeSpace((20, 20), boundary='fixed'),
    np.zeros(400),
    2,
    3000,
    share=1,
    relaxation='random',
    drive=_drop,
)
heights = run.get_values('sites.height')
assert heights.max() < 2
assert 0.5 < heights[-1].mean() < 1.0
assert max(event.size for event in run.events) > 50
start = np.zeros(81)
start[40] = 4.0
kept = []
for seed in range(runs):
    run = _cascade(
        LatticeSpace((9, 9), boundary='fixed'),
        start,
        4,
        1,
        seed,
        share=1,
        neighbors='random',
        conservation=0.5,
    )
    assert len(run.events) == 1
    assert run.states[-1].max() < 4
    kept.append(run.states[-1].sum())
assert abs(np.mean(kept) - 2) <= 3 * np.sqrt(1 / runs)
for conservation, total in ((1.0, 4.0), (0.0, 0.0)):
    final = _cascade(
        LatticeSpace((9, 9), boundary='fixed'),
        start,
        4,
        1,
        share=1,
        neighbors='random',
        conservation=conservation,
    ).states[-1]
    assert final.sum() == total
for arguments, match in (
    ({'relaxation': 'flip'}, 'relaxation'),
    ({'drive': 1.0}, 'callable'),
    ({'neighborhood': Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})}, 'leaves out the member'),
    ({'relaxation': 'random', 'neighborhood': Neighborhood('adjacency', {'center': True})}, 'lattice neighbourhood'),
    ({'relaxation': 'random', 'threshold': 3.0, 'share': 2.0}, 'divides the threshold'),
    ({'neighbors': 'ring'}, 'Unknown neighbors'),
    ({'neighbors': 'random', 'relaxation': 'reset', 'share': 0.5}, "relaxation 'reset'"),
    ({'neighbors': 'random', 'threshold': 4.0, 'share': 1.0, 'conservation': 1.5}, r'in \[0, 1\]'),
):
    with expect_error(ValidationError, match):
        TopplingInteraction('cascade', target='sites', **arguments).prepare()
start = np.zeros((9, 9))
start[4, 4] = 5.0
lattice = [_SiteElement('sites', height=start, space=LatticeSpace((9, 9)))]
finals = []
for cascade in (
    TopplingInteraction('cascade', target='sites', state='height', threshold=4, share=1),
    _PileInteraction('cascade', pile='sites', state='height', threshold=4, share=1),
):
    finals.append(
        System(elements=lattice, interactions=[cascade], random_state=0)
        .prepare()
        .simulate(horizon=np.arange(2.0))
        .states[-1],
    )
np.testing.assert_array_equal(finals[1], finals[0])
assert finals[0].max() < 4.0
