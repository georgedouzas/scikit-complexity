"""
# Self-organized branching process

Avalanches spread down a binary tree: every active site wakes two sites below it with the probability `p`. Energy enters
with every avalanche and leaves through the sites that reach the bottom, and this balance tunes `p` to the critical
value `1 / 2` without any adjustment from outside, a mean-field picture of self-organized criticality.
"""

# %%
# The tree has ten generations, and the branching probability starts at 0.3. One step is one generation of an
# avalanche. The default blueprint shows `p`, the active sites, and the generation.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from skcomplex.analysis import distribution
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import draw, either, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class BranchingInteraction(Interaction):
    """Branching of an avalanche down a binary tree, with the branching probability tuned by the dissipation.

    Every step, each of the `z` active sites of generation `g` makes two active sites of the next generation with the
    probability `p`. The avalanche ends at the last generation or with no active site. Then the `z` sites of the last
    generation leave, `sigma` takes their number, `p` changes by `(1 - z) / N` with `N = 2^(generations + 1) - 1`
    sites, and a new avalanche starts from one site. Every avalanche is recorded as an `avalanche` event, whose profile
    holds the active sites of every generation before the last.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the tree, whose values are the probability `p`, the active sites `z`, the generation `g`, and
            the dissipation `sigma` of the last avalanche that ended.

        generations:
            The number of generations of the tree, at least 1.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, generations: int = 10) -> None:
        super().__init__(label)
        self.target = target
        self.generations = generations

    def _get_ends(self, tree: SimpleNamespace) -> Expression:
        """Return whether the avalanche of a tree ends this step.

        It ends at the last generation or with no active site.
        """
        return either(tree.g >= self.generations, tree.z == 0)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the active sites, the generation, and the branching probability of the next step.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        tree = context.target
        ends = self._get_ends(tree)
        sites = 2 ** (self.generations + 1) - 1
        dissipated = where(tree.g >= self.generations, tree.z, 0)
        self.laws_ = [
            DynamicLaw(
                target=tree.z,
                update=where(ends, 1, 2 * draw('children', 'binom', n=tree.z, p=tree.p)),
                update_params={'activity': where(tree.g < self.generations, tree.z, 0)},
                label='avalanche',
            ),
            DynamicLaw(target=tree.g, update=where(ends, 0, tree.g + 1)),
            DynamicLaw(target=tree.p, update=where(ends, tree.p + (1 - dissipated) / sites, tree.p)),
            DynamicLaw(target=tree.sigma, update=where(ends, dissipated, tree.sigma)),
        ]


class SelfOrganizedBranchingSystem(BaseSystem):
    """The self-organized branching process of Zapperi, Lauritsen, and Stanley.

    It is a mean-field sandpile.

    An avalanche starts from one active site at the top of a binary tree of `generations` generations. Every active site
    relaxes with the probability `p` into two active sites of the next generation, and stays still otherwise, so every
    generation has `2 Binomial(z, p)` active sites. The `sigma` active sites that reach the last generation leave the
    system as dissipation. After every avalanche one unit of energy has entered and `sigma` have left, so the
    probability changes by `(1 - sigma) / N` with `N = 2^(generations + 1) - 1` sites. A supercritical `p` makes large
    dissipating avalanches that lower it, and a subcritical one lets energy accumulate, so `p` organizes itself to the
    critical value `p_c = 1 / 2`, where the branching ratio `2 p` is 1. The process advances one generation per step, so
    a step is a time of the avalanche and avalanches follow each other without pause. Every avalanche is recorded as an
    `avalanche` event, whose profile holds the active sites of every generation before the last and whose size is
    their sum. The system has the probability `tree.p`, the active sites `tree.z`, the generation `tree.g`, and the
    dissipation `tree.sigma` of the last avalanche that ended.

    Args:
        p:
            The initial branching probability.

        generations:
            The number of generations of the tree, at least 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Zapperi, Lauritsen, and Stanley 1995
        - Jensen 2023
    """

    _topics = ('branching process', 'avalanches', 'mean field', 'self-organized criticality', 'stochastic')

    def __init__(
        self,
        *,
        p: float = 0.3,
        generations: int = 10,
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
        self.p = p
        self.generations = generations

    def _build_system(self) -> System:
        """Return the tree of the self-organized branching process."""
        return System(
            self.label,
            elements=[Element('tree', values={'p': self.p, 'z': 1, 'g': 0, 'sigma': 0})],
            interactions=[BranchingInteraction('branching', target='tree', generations=self.generations)],
        )


SYSTEM = 'self_organized_branching'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=125)
trajectory = SelfOrganizedBranchingSystem(random_state=0).prepare().simulate(observers=[observer], horizon=30000)

# %%
# Approach to the critical point
# ------------------------------
# Started below or above `1 / 2`, the branching probability should drift to it and then fluctuate around it.

fig, ax = plt.subplots(figsize=(6, 4))
for start in (0.3, 0.7):
    run = SelfOrganizedBranchingSystem(p=start, random_state=0).prepare().simulate(horizon=30000)
    ax.plot(np.asarray(run.times), np.ravel(run.get_values('tree.p')), label=f'p(0) = {start}')
ax.axhline(0.5, linestyle='--', color='black')
ax.set_xlabel('generations')
ax.set_ylabel('branching probability p')
ax.set_title('Self-organization to p = 1/2')
ax.legend()
plt.show()

# %%
# Sizes of avalanches
# -------------------
# Every avalanche is an `avalanche` event of the run, whose profile holds the active sites of every generation and
# whose size is their sum. Once `p` is near `1 / 2` the process is a critical branching process, so the sizes should
# follow the mean-field power law `S^(-3/2)` up to the cutoff that the ten generations set.

sizes = np.asarray([event.size for event in trajectory.events if event.time > 10000])
histogram = distribution(sizes, kind='histogram', kind_params={'bins': 15, 'log': True})
centers = np.sqrt(histogram.edges[1:] * histogram.edges[:-1])
shown = histogram.density > 0

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(centers[shown], histogram.density[shown], 'o', label='simulation')
ax.loglog(
    centers[shown],
    histogram.density[shown][0] * (centers[shown] / centers[shown][0]) ** -1.5,
    '--',
    label='S^(-3/2)',
)
ax.set_xlabel('size of an avalanche')
ax.set_ylabel('density')
ax.set_title('Critical avalanches of the branching process')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must: the branching probability organizes itself to
# `p_c = 1 / 2` from below and from above, every avalanche starts from one site and sums its profile, and the
# avalanches of the second half of a run dissipate one unit of energy on average.

check_system(SelfOrganizedBranchingSystem(random_state=0))
for start in (0.3, 0.7):
    p = np.asarray(
        SelfOrganizedBranchingSystem(p=start, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(30001))
        .get_values('tree.p'),
    )
    assert abs(p[-10000:].mean() - 0.5) <= 0.02
run = SelfOrganizedBranchingSystem(p=0.5, generations=10, random_state=0).prepare().simulate(horizon=1000)
assert run.events
for event in run.events:
    assert event.label == 'avalanche'
    assert event.profile[0] == 1
    assert len(event.profile) <= 10
    assert sum(event.profile) == event.size
run = SelfOrganizedBranchingSystem(p=0.3, random_state=0).prepare().simulate(horizon=100_000)
sigma, generation = run.get_values('tree.sigma'), run.get_values('tree.g')
ended = np.flatnonzero(generation == 0)
ended = ended[ended > generation.size // 2]
assert math.isclose(sigma[ended].mean(), 1, rel_tol=0.1)
