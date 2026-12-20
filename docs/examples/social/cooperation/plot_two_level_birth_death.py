"""
# Two-level birth-death process

A finite process underlies the two-level replicator equation. It holds groups of twenty defectors and altruistic
punishers, where individuals reproduce by their payoffs and replace random group members, and groups fight random other
groups, the winner's copy replacing the loser. Conflicts between groups favour the punishers that individual selection
removes.
"""

# %%
# Fifty groups start with uniformly drawn numbers of punishers, with individual selection `w = 0.1` and conflicts at
# the rate `Lambda = 0.2` per group. The default blueprint shows the number of punishers of every group.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

PAIR = 2


class PunisherGroupView(AgentViewProtocol, Protocol):
    """View of a group of the two-level birth-death process.

    Its states are attributes.
    """

    punishers: float


class PunisherGroupElement(Element):
    """Group of defectors and altruistic punishers of a fixed size.

    It is held by its number of punishers.

    Args:
        label:
            The label of the group or the population of groups.

        punishers:
            The number of altruistic punishers of the group.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        punishers: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.punishers = punishers


class TwoLevelBirthDeathInteraction(Interaction):
    """Two-level birth-death process of Luo and coauthors.

    Groups have pairwise conflicts between them. Within a group of `n` members with `i` punishers, a punisher reproduces
    at the rate `1 + w pi_P(i / n)` and a defector at `1 + w pi_D(i / n)`, and the offspring replaces a random member of
    the group, the parent included. Every group fights a randomly drawn other group at the rate `Lambda`, wins with the
    probability `rho = 1/2 + (z - u) / 2` of the fractions of punishers, and the winner's copy replaces the loser. The
    events of every step of one unit of time are drawn exactly, by the Gillespie algorithm.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the population of groups.

        members:
            The number `n` of members of every group.

        selection:
            The intensity `w` of individual-level selection.

        conflict_rate:
            The rate `Lambda` at which a group fights another group.

        benefit:
            The benefit `b` of the donation game.

        cost:
            The cost `c` of cooperating.

        punishment:
            The punishment `p` of a defector by every punisher it meets.

        interaction_cost:
            The cost `k` a punisher pays per defector it meets.

        fixed_cost:
            The fixed cost `q` of being able to punish.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        members: Annotated[int, NN] = 20,
        selection: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        conflict_rate: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        benefit: float = 2.0,
        cost: float = 1.0,
        punishment: float = 0.5,
        interaction_cost: float = 0.5,
        fixed_cost: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.members = members
        self.selection = selection
        self.conflict_rate = conflict_rate
        self.benefit = benefit
        self.cost = cost
        self.punishment = punishment
        self.interaction_cost = interaction_cost
        self.fixed_cost = fixed_cost

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the birth-death rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._compete)]

    def _get_birth_rates(self, punishers: Array) -> tuple[Array, Array]:
        """Return the rates at which the punishers and the defectors reproduce.

        They are given for every group.
        """
        members = float(self.members)
        z = punishers / members
        payoff_punisher = (self.benefit + self.interaction_cost) * z - (
            self.cost + self.fixed_cost + self.interaction_cost
        )
        payoff_defector = (self.benefit - self.punishment) * z
        punisher_births = punishers * np.maximum(1 + self.selection * payoff_punisher, 0.0)
        defector_births = (members - punishers) * np.maximum(1 + self.selection * payoff_defector, 0.0)
        return punisher_births, defector_births

    def _compete(self, system: SystemView) -> None:
        """Draw the births, deaths, and conflicts of one unit of time.

        Args:
            system:
                The system.
        """
        groups = cast(list[PunisherGroupView], system.get_agents(self.target))
        size = len(groups)
        if size < PAIR:
            return
        rng = system.random_state
        members = float(self.members)
        punishers = np.array([group.punishers for group in groups])
        time = 0.0
        while True:
            punisher_births, defector_births = self._get_birth_rates(punishers)
            rates = np.concatenate([punisher_births, defector_births, np.full(size, float(self.conflict_rate))])
            total = rates.sum()
            time += rng.exponential(1 / total)
            if time > 1.0:
                break
            event = int(np.searchsorted(np.cumsum(rates), rng.random() * total, side='right'))
            group, kind = event % size, event // size
            if kind == 0:
                punishers[group] += rng.random() >= punishers[group] / members
            elif kind == 1:
                punishers[group] -= rng.random() < punishers[group] / members
            else:
                other = int(rng.integers(size - 1))
                other += other >= group
                victory = 0.5 + (punishers[group] - punishers[other]) / (2 * members)
                winner, loser = (group, other) if rng.random() < victory else (other, group)
                punishers[loser] = punishers[winner]
        for group_view, value in zip(groups, punishers.tolist(), strict=True):
            group_view.punishers = value


class TwoLevelBirthDeathSystem(BaseSystem):
    """The finite two-level birth-death process of defectors and altruistic punishers.

    The punishers and defectors live in competing groups. The population has `m` groups of `n` members. Within groups,
    punishers and defectors reproduce at the rates `1 + w pi_P(z)` and `1 + w pi_D(z)` of the fraction `z` of punishers,
    with `pi_P = (b + k) z - (c + q + k)` and `pi_D = (b - p) z`, and the offspring replaces a random member of the
    group. Every group fights a random other group at the rate `Lambda` and wins with the probability
    `1/2 + (z - u) / 2`, and the winner's copy replaces the loser (Cooney 2024, arXiv 2405.18419 section 3.1 and
    appendix A.1). With many large groups, the density of the fractions of punishers follows `TwoLevelReplicatorSystem`
    with `lambda = Lambda / w`, so between-group conflict sustains the punishers above `lambda* = c + q - p` and the
    defectors take over without it. The groups start with uniformly drawn numbers of punishers.

    The system has the group `groups`.

    Args:
        groups:
            The number `m` of groups.

        members:
            The number `n` of members of every group.

        selection:
            The intensity `w` of individual-level selection.

        conflict_rate:
            The rate `Lambda` at which a group fights another group.

        benefit:
            The benefit `b` of the donation game.

        cost:
            The cost `c` of cooperating.

        punishment:
            The punishment `p` of a defector by every punisher it meets.

        interaction_cost:
            The cost `k` a punisher pays per defector it meets.

        fixed_cost:
            The fixed cost `q` of being able to punish.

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
        - Cooney 2024
        - Luo 2014
    """

    _topics = ('agents', 'multilevel selection', 'punishment', 'birth-death', 'gillespie')

    def __init__(
        self,
        *,
        groups: int = 50,
        members: int = 20,
        selection: float = 0.1,
        conflict_rate: float = 0.2,
        benefit: float = 2.0,
        cost: float = 1.0,
        punishment: float = 0.5,
        interaction_cost: float = 0.5,
        fixed_cost: float = 0.0,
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
        self.groups = groups
        self.members = members
        self.selection = selection
        self.conflict_rate = conflict_rate
        self.benefit = benefit
        self.cost = cost
        self.punishment = punishment
        self.interaction_cost = interaction_cost
        self.fixed_cost = fixed_cost

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        population = PunisherGroupElement(
            'groups',
            punishers=rng.integers(self.members + 1, size=self.groups).astype(float),
            n_members=self.groups,
        )
        competition = TwoLevelBirthDeathInteraction(
            'competition',
            target='groups',
            members=self.members,
            selection=self.selection,
            conflict_rate=self.conflict_rate,
            benefit=self.benefit,
            cost=self.cost,
            punishment=self.punishment,
            interaction_cost=self.interaction_cost,
            fixed_cost=self.fixed_cost,
        )
        return System(self.label, elements=[population], interactions=[competition])


SYSTEM = 'two_level_birth_death'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = TwoLevelBirthDeathSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# With and without conflicts between groups
# -----------------------------------------
# With conflicts the groups of punishers should take over the population, and without them defectors should gain,
# while drift fixes every group at all punishers or all defectors.

peaceful = TwoLevelBirthDeathSystem(conflict_rate=0.0, random_state=0).prepare().simulate(horizon=100)
fig, (means, final) = plt.subplots(1, 2, figsize=(10, 4))
for name, run in (('conflicts', trajectory), ('no conflicts', peaceful)):
    share = [np.mean(run.get_agents('groups', frame).values['punishers']) / 20 for frame in range(101)]
    means.plot(run.times, share, label=name)
    final.hist(run.get_agents('groups', 100).values['punishers'], bins=np.arange(22) - 0.5, alpha=0.6, label=name)
means.set_xlabel('time')
means.set_ylabel('mean fraction of punishers')
means.set_title('Group conflicts sustain punishers')
means.legend()
final.set_xlabel('punishers in a group')
final.set_ylabel('groups')
final.set_title('Groups at the end')
final.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, conflicts between groups raise the punishers while their
# absence lets the defectors gain, and every group keeps its size.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the run of a system with the seed 0, unless it holds a seed, until a time and every `dt` if given."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _punishers(trajectory, frame=-1):
    """Return the mean fraction of punishers of the groups at a frame."""
    return float(np.mean(_values(trajectory, 'groups', 'punishers', frame)) / 20)


check_system(TwoLevelBirthDeathSystem(random_state=0))
fighting = _run(TwoLevelBirthDeathSystem(random_state=0), 100)
assert _punishers(fighting) > 0.9
calm = _run(TwoLevelBirthDeathSystem(conflict_rate=0.0, random_state=0), 100)
assert _punishers(calm) < _punishers(calm, 0)
short = _run(TwoLevelBirthDeathSystem(random_state=0), 20)
for frame in range(21):
    punishers = _values(short, 'groups', 'punishers', frame)
    assert np.all((punishers >= 0) & (punishers <= 20))
