"""
# Deffuant bounded confidence

Pairs of people meet at random and move their opinions towards each other, but only when the opinions already lie
within a confidence bound. Opinions that start spread uniformly settle into a few separate clusters, about
`1 / (2 d)` of them for the bound `d`, which no longer talk to each other.
"""

# %%
# Two hundred people start with uniform opinions and a confidence bound of 0.2. The system's blueprint shows the
# histogram of the opinions, which collapses into two or three peaks.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.special import expit

from shared.checks import check_system, expect_error
from shared.social.opinion_dynamics import MeetingsInteraction, NeighborhoodsInteraction, RandomPairsInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import calibrate
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class DiscussantView(AgentViewProtocol, Protocol):
    """View of an agent of the Deffuant bounded confidence system, with its `opinion`."""

    opinion: float


class DiscussantElement(Element):
    """Agent of the Deffuant system, with a continuous opinion.

    The encounters hold the confidence bound and the convergence.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, between 0 and 1.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('histograms', {'color_by': 'opinion', 'color_range': (0.0, 1.0), 'histogram_first': True})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class EncountersInteraction(RandomPairsInteraction):
    """Random binary encounters of the Deffuant system.

    There are as many per step as there are agents. In every encounter two random agents move towards each other by the
    convergence fraction of their difference when a Bernoulli outcome, drawn by the name `outcome`, is 1. Without a
    steepness the outcome is 1 when their opinions differ by less than the confidence bound. With a steepness `rho` it
    is 1 with the probability `1 / (1 + exp(-rho * (confidence - |x_u - x_v|)))` of Lenti et al. (2023), which
    approaches the threshold as `rho` grows. Runs record and replay the outcomes.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of discussants.

        phase:
            The phase of the step the encounters run in, or `None` for the default phase.

        steepness:
            The steepness `rho` of the probability of a compromise, or `None` for the deterministic threshold.

        confidence:
            The largest opinion difference at which two agents still compromise.

        convergence:
            The fraction of the opinion difference by which each agent of a compromising pair moves.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str | None = None,
        steepness: float | None = None,
        confidence: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        convergence: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label, target=target, phase=phase)
        self.steepness = steepness
        self.confidence = confidence
        self.convergence = convergence

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Move the opinions of a pair towards each other when their drawn outcome is 1.

        Args:
            members:
                The two discussants of the encounter.

            system:
                The system view of the rule.
        """
        first, second = cast(list[DiscussantView], members)
        difference = second.opinion - first.opinion
        gap = system.get_parameter('confidence') - abs(difference)
        probability = float(gap > 0) if self.steepness is None else float(expit(self.steepness * gap))
        if system.draw('outcome', 'bernoulli', p=probability):
            convergence = system.get_parameter('convergence')
            first.opinion += convergence * difference
            second.opinion -= convergence * difference


class DeffuantSystem(BaseSystem):
    """The Deffuant bounded confidence system.

    Its opinions settle into about `1 / (2 * confidence)` clusters. The system has the group `people`.

    Args:
        n_agents:
            The number of agents.

        confidence:
            The largest opinion difference at which two agents compromise.

        convergence:
            The fraction of the difference by which each agent of a compromising pair moves.

        steepness:
            The steepness of the probability that a pair compromises, after Lenti et al. (2023), or `None` for the
            deterministic threshold of the confidence.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Deffuant et al. 2000
        - Castellano, Fortunato, and Loreto 2009
        - Gros 2015
        - Lenti et al. 2023
    """

    _topics = ('opinion', 'agents', 'bounded confidence', 'clusters')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        confidence: float = 0.2,
        convergence: float = 0.5,
        steepness: float | None = None,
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
        self.confidence = confidence
        self.convergence = convergence
        self.steepness = steepness

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        opinions = check_random_state(self.random_state).random(self.n_agents)
        people = DiscussantElement('people', opinion=opinions, n_members=self.n_agents)
        encounters = EncountersInteraction(
            'meetings',
            target='people',
            steepness=self.steepness,
            confidence=self.confidence,
            convergence=self.convergence,
        )
        return System(self.label, elements=[people], interactions=[encounters])


SYSTEM = 'deffuant'

system = DeffuantSystem(confidence=0.2, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=50, observers=[observer])

# %%
# Number of clusters against the bound
# ------------------------------------
# Opinions within 0.01 of each other at the end belong to one cluster. Clusters of fewer than five people are left out,
# since a few stragglers stay between the large clusters. The number of large clusters should follow `1 / (2 d)`,
# rounded down, as the bound shrinks.


def clusters(confidence, seed):
    """Return the number of clusters of at least five people at the end of a run."""
    run = DeffuantSystem(confidence=confidence, random_state=seed).prepare().simulate(horizon=50)
    opinions = np.sort(run.get_agents('people', len(run.times) - 1).values['opinion'])
    groups = np.split(opinions, np.flatnonzero(np.diff(opinions) > 0.01) + 1)
    return sum(len(group) >= 5 for group in groups)


bounds = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
counts = np.array([[clusters(bound, seed) for seed in range(3)] for bound in bounds])
fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(bounds, counts.mean(axis=1), yerr=counts.std(axis=1), marker='o', capsize=3, label='simulated')
grid = np.linspace(0.08, 0.42, 200)
ax.plot(grid, np.floor(1 / (2 * grid)), color='black', linestyle='--', label='floor(1 / (2 d))')
ax.set_xlabel('confidence bound d')
ax.set_ylabel('clusters of at least five people')
ax.set_title('Narrow bounds split opinions into more clusters')
ax.legend()
plt.show()

# %%
# Calibrating the bound from the encounters
# -----------------------------------------
# With a steepness, every encounter compromises with the probability `1 / (1 + exp(-rho (d - |x_u - x_v|)))` of
# Lenti et al., drawn by a named draw that a run records. Replaying the recorded outcomes under another bound scores
# them by their exact log-probability, so `calibrate` with `loss='events'` fits the bound to one run of 100 people
# over 50 steps. The log-likelihood should peak at the true bound 0.25, and the estimate should lie within 0.02 of it.

recorded = (
    DeffuantSystem(n_agents=100, confidence=0.25, steepness=50.0, random_state=0)
    .prepare()
    .simulate(record_draws=True, horizon=50)
)
fit = calibrate(
    DeffuantSystem(n_agents=100, steepness=50.0, random_state=0),
    recorded,
    {'confidence': (0.05, 0.5)},
    loss='events',
    random_state=0,
)
grid = np.linspace(0.15, 0.35, 21)
scores = [
    DeffuantSystem(n_agents=100, confidence=bound, steepness=50.0, random_state=0)
    .prepare()
    .simulate(replay=recorded, horizon=50)
    .log_probability
    for bound in grid
]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, scores, marker='o', label='log-likelihood of the encounters')
ax.axvline(0.25, color='black', linestyle='--', label='true bound')
ax.axvline(fit.estimates['confidence'], color='tab:red', label=f'estimate {fit.estimates["confidence"]:.3f}')
ax.set_xlabel('confidence bound d')
ax.set_ylabel('log-likelihood')
ax.set_title('The recorded encounters pin down the bound')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the opinions split into clusters of the confidence,
# compromises keep the mean, recorded runs replay, and the random meetings draw their pairs and neighbourhoods.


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


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _clusters(opinions, gap):
    """Return the sizes of the groups of sorted opinions separated by more than a gap."""
    ordered = np.sort(opinions)
    labels = np.concatenate([[0], np.cumsum(np.diff(ordered) > gap)])
    return np.bincount(labels)


class _CountingPairsInteraction(RandomPairsInteraction):
    """Random pairs that count the encounters of every agent in its opinion."""

    def _act_on(self, members, system):
        """Count one encounter for every member of a pair of distinct agents."""
        assert len({member.id for member in members}) == len(members) == 2
        for member in members:
            member.opinion += 1.0


class _CountingNeighborsInteraction(NeighborhoodsInteraction):
    """Neighbourhoods that record in the opinion of every agent the number of its neighbours."""

    def _act_on(self, members, system):
        """Set the opinion of the first member to the number of the others."""
        members[0].opinion = float(len(members) - 1)


check_system(DeffuantSystem(confidence=0.2, random_state=0))

# Deffuant opinions with confidence 0.2 converge to about `1 / (2 * 0.2)` clusters.
for seed in [0, 1, 2]:
    trajectory = _run(DeffuantSystem(n_agents=500, confidence=0.2, random_state=seed), 100)
    opinions = _values(trajectory, 'people', 'opinion')
    sizes = _clusters(opinions, 0.05)
    major = sizes[sizes >= 0.05 * len(opinions)]
    assert len(major) in {2, 3}
    assert 2 <= len(sizes) <= 4
    initial = _clusters(_values(trajectory, 'people', 'opinion', 0), 0.05)
    assert len(initial) == 1

# Compromises keep the mean opinion of the Deffuant system.
trajectory = _run(DeffuantSystem(n_agents=100, random_state=0), 20)
first, last = _values(trajectory, 'people', 'opinion', 0), _values(trajectory, 'people', 'opinion')
assert math.isclose(last.mean(), first.mean(), rel_tol=1e-6, abs_tol=1e-12)

# Steepness 1e4 gives the opinions of the deterministic threshold from the same seed.
threshold = _run(DeffuantSystem(confidence=0.2, random_state=0), 50)
steep = _run(DeffuantSystem(confidence=0.2, steepness=1e4, random_state=0), 50)
np.testing.assert_allclose(_values(steep, 'people', 'opinion'), _values(threshold, 'people', 'opinion'), atol=1e-6)

# A recorded run holds one Bernoulli outcome per encounter with its compromise probability.
trajectory = (
    DeffuantSystem(n_agents=50, steepness=20.0, random_state=0).prepare().simulate(record_draws=True, horizon=10)
)
record = trajectory.draws.draws['meetings.outcome']
assert record.distribution == 'bernoulli'
assert record.values.size == 50 * 10
assert set(np.unique(record.values)) <= {0.0, 1.0}
assert np.all((record.arguments['p'] > 0) & (record.arguments['p'] < 1))
assert np.bincount(record.steps).tolist() == [0] + [50] * 10

# Replaying a recorded run with another confidence keeps the recorded opinions.
recorded = DeffuantSystem(n_agents=50, steepness=20.0, random_state=0).prepare().simulate(record_draws=True, horizon=10)
replayed = (
    DeffuantSystem(n_agents=50, confidence=0.3, steepness=20.0, random_state=0)
    .prepare()
    .simulate(replay=recorded, horizon=10)
)
np.testing.assert_array_equal(_values(replayed, 'people', 'opinion'), _values(recorded, 'people', 'opinion'))
assert not math.isclose(replayed.log_probability, recorded.log_probability, rel_tol=1e-6, abs_tol=1e-12)

# The encounters hold the confidence, and a zero confidence freezes the opinions.
encounters = DeffuantSystem(n_agents=30, random_state=0).prepare().system_
assert encounters.get_params()['meetings__convergence'] == 0.5
opinions = encounters.set_params(meetings__confidence=0.0).prepare().simulate(horizon=3).get_values('people.opinion')
assert np.allclose(opinions[-1], opinions[0])

# A step draws as many pairs of distinct agents as there are agents.
people = DiscussantElement('people', opinion=0.0, n_members=10)
system = System(
    elements=[people],
    interactions=[_CountingPairsInteraction('meetings', target='people')],
    random_state=0,
)
trajectory = system.prepare().simulate(horizon=3)
assert trajectory.get_agents('people', 3).values['opinion'].sum() == 3 * 2 * 10

# Every agent of a path meets the agents on the nodes next to it.
people = DiscussantElement('people', opinion=0.0, n_members=4)
system = System(
    elements=[people],
    interactions=[_CountingNeighborsInteraction('meetings', target='people')],
    space=NetworkSpace(nx.path_graph(4)),
    random_state=0,
)
trajectory = system.prepare().simulate(horizon=1)
assert sorted(trajectory.get_agents('people', 1).values['opinion'].tolist()) == [1.0, 1.0, 2.0, 2.0]

# Meetings without their own `_act_on` name the missing action.
people = DiscussantElement('people', opinion=0.0, n_members=2)
system = System(
    elements=[people],
    interactions=[MeetingsInteraction('meetings', target='people')],
    random_state=0,
).prepare()
with expect_error(ValidationError, 'has no action'):
    system.simulate(horizon=1)
