"""
# Galam majority

People meet in random groups of three, and every group adopts the opinion of its majority. Each round amplifies the
larger camp, so a minority of 40% shrinks round after round until everyone holds the majority view.
"""

# %%
# Three hundred people hold opinion 1 with probability 0.4, 34% of them in this draw. The default blueprint shows the
# share of opinion 1, the mean of the opinions, falling to zero within four rounds, with the spread of opinions
# vanishing as consensus forms.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system, expect_error
from shared.social.opinion_dynamics import get_shares
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, reduction, where
from skcomplex.components.spaces import CellSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

GROUPS = ('partition', 'sample')


class CitizenElement(Element):
    """Agent of the Galam majority system, who holds a binary opinion.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, 0 or 1.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.opinion = opinion


class DiscussionsInteraction(Interaction):
    """Discussions of the Galam system.

    They split the citizens into random groups that adopt their majority opinion, drawn again at every step. A tie in a
    group of even size goes to opinion 0, the status quo.

    Args:
        label:
            The label of the interaction.

        group:
            The label of the group the laws read at the positions of a cell.

        size:
            The number of citizens of every random group of the discussions, such as 3, the last group holding the
            remainder.
    """

    def __init__(self, label: str, *, group: str, size: int = 3) -> None:
        super().__init__(label)
        self.group = group
        self.size = size

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return CellSpace(kind='partition', params={'size': self.size})

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of every citizen to 1 when most members of its group hold 1, and to 0 otherwise.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        majority = where(
            reduction(
                context.get_value(f'{self.group}.opinion', at='members'),
                kind='mean',
                over=context.get_value(self.group, at='members'),
            )
            > 1 / 2,
            1,
            0,
        )
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.group}.opinion', at='member'), update=majority)]


class SampledDiscussionsInteraction(Interaction):
    """Discussions of the Galam system in groups sampled with replacement.

    Every citizen draws its own group of citizens uniformly with replacement, possibly itself, and adopts the majority
    opinion of the group, drawn again at every step. Every draw holds opinion 1 with the share `p` of the group, so the
    share of the next step is binomial around the mean-field recursion `R(p)`, such as `3 p^2 - 2 p^3` for groups of
    three. A tie in a group of even size goes to opinion 0, the status quo.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of citizens.

        size:
            The number of citizens each citizen draws.
    """

    def __init__(self, label: str, *, target: Role, size: int = 3) -> None:
        super().__init__(label)
        self.target = target
        self.size = size

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of every citizen to 1 when most of its sampled group holds 1, and to 0 otherwise.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        share = reduction(context.get_value(f'{self.target}.opinion'), kind='mean', over=context.get_value(self.target))
        votes = sum(where(draw(f'pick_{index}', 'uniform') < share, 1, 0) for index in range(self.size))
        self.laws_ = [
            DynamicLaw(target=context.get_value(f'{self.target}.opinion'), update=where(votes > self.size / 2, 1, 0)),
        ]


class GalamMajoritySystem(BaseSystem):
    """The Galam majority system.

    Random groups adopt their majority until one opinion wins. With `groups='partition'`, the agents split into
    disjoint groups at every step. With `groups='sample'`, every agent draws its own group with replacement, possibly
    itself, so the number of agents with opinion 1 is binomial around the mean-field recursion. The system has the
    group `citizens`.

    Args:
        n_agents:
            The number of agents.

        group_size:
            The number of agents in each discussion group.

        groups:
            How the groups form, `'partition'` for disjoint random groups or `'sample'` for a group per agent drawn
            with replacement.

        share:
            The share of agents with opinion 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Galam 2002
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('opinion', 'agents', 'majority', 'consensus')

    def __init__(
        self,
        *,
        n_agents: int = 300,
        group_size: int = 3,
        groups: str = 'partition',
        share: float = 0.4,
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
        self.n_agents = n_agents
        self.group_size = group_size
        self.groups = groups
        self.share = share

    def _check(self) -> None:
        """Raise an error for groups that are neither `'partition'` nor `'sample'`.

        Raises:
            ValidationError:
                The groups are unknown.
        """
        super()._check()
        if self.groups not in GROUPS:
            error_msg = f'{type(self).__name__} has no groups {self.groups!r}. Use one of {", ".join(GROUPS)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        citizens = CitizenElement(
            'citizens',
            opinion=get_shares(self.n_agents, self.share, self.random_state),
            n_members=self.n_agents,
        )
        return System(self.label, components=[citizens, self._get_discussions()])

    def _get_discussions(self) -> Interaction:
        """Return the discussions of the groups the system forms.

        Returns:
            discussions:
                The interaction that sets every agent to the majority of its group.
        """
        if self.groups == 'partition':
            return DiscussionsInteraction('talks', group='citizens', size=self.group_size)
        return SampledDiscussionsInteraction('talks', target='citizens', size=self.group_size)


SYSTEM = 'galam_majority'

system = GalamMajoritySystem(share=0.4, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=10)

# %%
# One round of discussions
# ------------------------
# In groups of three, a camp holding the share `p` keeps the groups where it has two or three members, so after one
# round its share should be `p^3 + 3 p^2 (1 - p)`, a map with the unstable fixed point 1/2 that drives every other
# share to 0 or 1.


def after_one_round(share, seed):
    """Return the share of opinion 1 after one round of discussions in a large population."""
    run = GalamMajoritySystem(n_agents=3000, share=share, random_state=seed).prepare().simulate(horizon=1)
    return run.get_values('citizens.opinion')[1].mean()


shares = np.linspace(0.05, 0.95, 10)
simulated = [np.mean([after_one_round(share, seed) for seed in range(2)]) for share in shares]
grid = np.linspace(0, 1, 200)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(grid, grid**3 + 3 * grid**2 * (1 - grid), color='black', label='p^3 + 3 p^2 (1 - p)')
ax.plot(grid, grid, color='grey', linestyle=':', label='no change')
ax.plot(shares, simulated, 'o', label='simulated, 3000 people')
ax.set_xlabel('share of opinion 1 before a round')
ax.set_ylabel('share after the round')
ax.set_title('Majority rule amplifies the larger camp')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a minority of 40 percent vanishes, and sampled groups
# follow the mean field recursion.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


check_system(GalamMajoritySystem(share=0.4, random_state=0))

# A minority of 40% disappears after a few rounds of discussion in groups of three.
trajectory = _run(GalamMajoritySystem(n_agents=300, share=0.4, random_state=0), 10)
assert trajectory.get_values('citizens.opinion')[-1].sum() == 0

# Groups of three sampled with replacement move the share to about `3 p^2 - 2 p^3`.
trajectory = _run(GalamMajoritySystem(n_agents=20000, groups='sample', share=0.4, random_state=0), 1)
before, after = trajectory.get_values('citizens.opinion').mean(axis=1)
assert abs(after - (3 * before**2 - 2 * before**3)) <= 0.015

# Sampled groups drive a minority of 40% to extinction.
trajectory = _run(GalamMajoritySystem(n_agents=300, groups='sample', share=0.4, random_state=0), 20)
assert trajectory.get_values('citizens.opinion')[-1].sum() == 0

# An unknown way of forming groups raises a validation error naming both ways.
with expect_error(ValidationError, 'partition, sample'):
    GalamMajoritySystem(groups='pairs', random_state=0).prepare()
