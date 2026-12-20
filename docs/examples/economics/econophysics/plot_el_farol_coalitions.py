"""
# El Farol with coalitions

Patrons decide whether to go to the El Farol bar by predicting the attendance from the last few weeks. In Collins'
version they can form coalitions that use the best predictor of all their members, splitting after crowded nights and
merging after pleasant ones. Better predictors do not help: coalitions go together, crowd the bar together, and enjoy
fewer nights than lone patrons.
"""

# %%
# A hundred patrons with ten strategies of memory five go when they predict at most 60 patrons, for 500 nights. The
# default blueprint shows the attendance, the number of coalitions, and the mean return.

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.policy import PolicyRuleInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


class CoalitionPatronView(AgentViewProtocol, Protocol):
    """Patron as the bar sees it: its coalition, its attendance, and its return."""

    coalition: float
    attends: float
    score: float


class CoalitionPatronElement(Element):
    """Patron of the El Farol bar who belongs to a coalition.

    It keeps a smoothed return of its nights.

    Args:
        label:
            The label of the agent or group.

        coalition:
            The label of the coalition of the patron.

        attends:
            1 when the patron went to the bar on the last night, 0 otherwise.

        score:
            The exponentially smoothed share of good nights, a night at the bar that was not overcrowded or a night
            away from an overcrowded bar.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'coalition'})

    def __init__(
        self,
        label: str,
        *,
        coalition: Annotated[object, NN] = 0.0,
        attends: Annotated[object, RealSet.closed(0, 1)] = 0.0,
        score: Annotated[object, RealSet.closed(0, 1)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.coalition = coalition
        self.attends = attends
        self.score = score


class CoalitionBarInteraction(PolicyRuleInteraction[SystemView]):
    """El Farol bar of Rand and Wilensky with coalitions of patrons.

    The patrons share strategies within coalitions that split and merge. A strategy `s` in `[-1, 1]^(m + 1)` predicts
    the attendance `n s_1 + sum_j s_(j + 1) h_j` from the last `m` attendances `h`, and its error is the total absolute
    error of its predictions over the last `m` nights. Every night every coalition uses the strategy of the lowest error
    among the strategies of its members, and every member goes when the prediction is at most the capacity. Every
    member's return moves by `smoothing` towards 1 after a good night and towards 0 after a bad one. With coalitions,
    after every night (Collins 2019, Section 3.2), every coalition in random order that attended an overcrowded night
    within the memory, when the smallest excess `x` of those nights is below its size `N`, splits off a random subgroup
    of at most `N - x` members that holds the owner of its best strategy. Then, at most once per coalition and night,
    two coalitions that attended an uncrowded night merge unless their joint size would have overcrowded an uncrowded
    night either attended within the memory. A merged coalition keeps the longer history.

    Args:
        label:
            The label of the bar.

        phase:
            The phase the bar acts in, or `None` for the default phase.

        patrons:
            The path of the group of patrons.

        strategies:
            The strategies of every patron, `strategies[i][k]` the `m + 1` weights of strategy `k` of patron `i`.

        capacity:
            The attendance above which the bar is overcrowded.

        smoothing:
            The weight `lambda` of the last night in the return.

        coalitions:
            Whether patrons form coalitions.
    """

    _draws = True

    _reports: ClassVar[tuple[str, ...]] = ('attendance', 'coalitions', 'mean_score', 'splits', 'joins')

    def __init__(
        self,
        label: str,
        *,
        phase: str | None = None,
        patrons: Role,
        strategies: tuple[tuple[tuple[float, ...], ...], ...] = (),
        capacity: Annotated[float, RealSet.open(0, oo)] = 60.0,
        smoothing: Annotated[float, RealSet.closed(0, 1)] = 0.1,
        coalitions: bool = True,
    ) -> None:
        super().__init__(label, phase=phase)
        self.patrons = patrons
        self.strategies = strategies
        self.capacity = capacity
        self.smoothing = smoothing
        self.coalitions = coalitions

    @staticmethod
    def _get_errors(strategies: Array, history: Array) -> Array:
        """Return the total absolute error over the last `m` nights of every strategy.

        It starts from the newest attendance.
        """
        memory = strategies.shape[-1] - 1
        size = len(strategies)
        features = np.array([[size, *history[night + 1 : night + 1 + memory]] for night in range(memory)])
        predictions = strategies @ features.T
        return np.abs(predictions - history[:memory]).sum(axis=-1)

    def _split(
        self,
        system: SystemView,
        labels: Array,
        best: dict[int, int],
        records: dict[int, list[tuple[float, float]]],
    ) -> int:
        """Split off subgroups of the coalitions that attended overcrowded nights.

        It returns the number of splits.
        """
        rng, capacity, splits = system.random_state, system.get_parameter('capacity'), 0
        for label in rng.permutation(np.unique(labels)):
            members = np.flatnonzero(labels == label)
            excesses = [attendance - capacity for attendance, _ in records.get(int(label), []) if attendance > capacity]
            if len(members) <= 1 or not excesses or min(excesses) >= len(members):
                continue
            largest = int(len(members) - min(excesses))
            size = int(rng.integers(1, min(largest, len(members) - 1) + 1))
            others = rng.permutation(members[members != best[int(label)]])[: size - 1]
            new = int(labels.max()) + 1
            labels[[best[int(label)], *others]] = new
            records[new] = list(records.get(int(label), []))
            splits += 1
        return splits

    def _join(
        self,
        system: SystemView,
        labels: Array,
        attended: Array,
        records: dict[int, list[tuple[float, float]]],
    ) -> int:
        """Merge pairs of coalitions that attended an uncrowded night safely.

        Safely means without risking crowding, and it returns the joins.
        """
        capacity, joins = system.get_parameter('capacity'), 0
        present = [int(label) for label in system.random_state.permutation(np.unique(labels[attended]))]
        merged: set[int] = set()
        for first in present:
            for second in present:
                if first >= second or first in merged or second in merged:
                    continue
                sizes = {label: int(np.sum(labels == label)) for label in (first, second)}
                safe = all(
                    attendance + sizes[second if label == first else first] <= capacity
                    for label in (first, second)
                    for attendance, _ in records.get(label, [])
                    if attendance <= capacity
                )
                if safe:
                    keep = max((first, second), key=lambda label: len(records.get(label, [])))
                    labels[labels == (second if keep == first else first)] = keep
                    merged.update((first, second))
                    joins += 1
        return joins

    def _act(self, system: SystemView) -> None:
        """Decide the night, score the patrons, and let the coalitions split and merge.

        Args:
            system:
                The system view of the bar.
        """
        patrons = sorted(cast(list[CoalitionPatronView], system.get_agents('patrons')), key=lambda patron: patron.id)
        strategies = np.asarray(self.strategies, dtype=float)
        memory, size, capacity = strategies.shape[-1] - 1, len(patrons), system.get_parameter('capacity')
        stored = system.storage.get('history')
        history = (
            np.asarray(stored)
            if isinstance(stored, np.ndarray)
            else system.random_state.integers(0, size + 1, 2 * memory)
        )
        records = system.storage.get('records')
        records = records if isinstance(records, dict) else {}
        labels = np.array([int(patron.coalition) for patron in patrons])
        if not self.coalitions:
            labels = np.arange(size)
        errors = self._get_errors(strategies, history.astype(float))
        best: dict[int, int] = {}
        attends = np.zeros(size, dtype=bool)
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            owner, strategy = np.unravel_index(np.argmin(errors[members]), errors[members].shape)
            best[int(label)] = int(members[owner])
            weights = strategies[members[owner], strategy]
            attends[members] = size * weights[0] + weights[1:] @ history[:memory] <= capacity
        attendance = float(attends.sum())
        crowded = attendance > capacity
        good = np.where(attends, not crowded, crowded)
        smoothing = system.get_parameter('smoothing')
        scores = np.array([patron.score for patron in patrons]) * (1 - smoothing) + smoothing * good
        for label in np.unique(labels[attends]):
            records.setdefault(int(label), []).append((attendance, float(np.sum(labels == label))))
        for label in list(records):
            records[label] = records[label][-memory:]
        splits = joins = 0
        if self.coalitions:
            splits = self._split(system, labels, best, records)
            joins = 0 if crowded else self._join(system, labels, attends, records)
        system.storage.update(history=np.concatenate(([attendance], history[:-1])), records=records)
        for patron, label, went, score in zip(patrons, labels, attends, scores, strict=True):
            patron.coalition, patron.attends, patron.score = float(label), float(went), float(score)
        system.report('attendance', attendance)
        system.report('coalitions', float(len(np.unique(labels))))
        system.report('mean_score', float(scores.mean()))
        system.report('splits', float(splits))
        system.report('joins', float(joins))


class ElFarolCoalitionsSystem(BaseSystem):
    """Collins' El Farol bar with strategic group formation.

    Its coalitions share their best strategy. Patrons of Rand and Wilensky's El Farol model predict the attendance with
    linear strategies of the last `memory` attendances and go when they predict room. In Collins' version (Carmichael et
    al. 2019, chapter 9) patrons form coalitions that use the best strategy of all their members, so a larger coalition
    has better predictions but adds more to the crowd. Coalitions split off the members with the best strategy after
    overcrowded nights, the core condition that no subgroup gains by leaving, and coalitions that attended together
    merge when it would not have crowded an earlier good night. Without coalitions the mean attendance stays near the
    capacity and patrons enjoy about half their nights, while coalitions make the attendance swing and lower the returns
    of all, because the patrons are boundedly rational. The return of a patron is exponentially smoothed with the weight
    `smoothing`, which the source leaves open.

    The system has the group `patrons` and the bar `bar`, whose reporters are `bar.attendance`, the number of coalitions
    `bar.coalitions`, the mean return `bar.mean_score`, and the splits `bar.splits` and joins `bar.joins` of the night.

    Args:
        n_agents:
            The number of patrons.

        capacity:
            The attendance above which the bar is overcrowded.

        memory:
            The number of past attendances a strategy reads.

        n_strategies:
            The number of strategies of every patron.

        smoothing:
            The weight of the last night in the return.

        coalitions:
            Whether patrons form coalitions.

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
        - Carmichael et al. 2019 ch. 9
    """

    _topics = ('el farol', 'agents', 'coalitions', 'group formation', 'cooperative game theory', 'bounded rationality')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        capacity: float = 60.0,
        memory: int = 5,
        n_strategies: int = 10,
        smoothing: float = 0.1,
        coalitions: bool = True,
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
        self.capacity = capacity
        self.memory = memory
        self.n_strategies = n_strategies
        self.smoothing = smoothing
        self.coalitions = coalitions

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        strategies = rng.uniform(-1.0, 1.0, (self.n_agents, self.n_strategies, self.memory + 1))
        patrons = CoalitionPatronElement(
            'patrons',
            coalition=np.arange(self.n_agents, dtype=float),
            n_members=self.n_agents,
        )
        bar = CoalitionBarInteraction(
            'bar',
            patrons='patrons',
            strategies=tuple(tuple(map(tuple, rows)) for rows in strategies.tolist()),
            capacity=self.capacity,
            smoothing=self.smoothing,
            coalitions=self.coalitions,
        )
        return System(self.label, elements=[patrons], interactions=[bar])


SYSTEM = 'el_farol_coalitions'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
grouped = ElFarolCoalitionsSystem(random_state=0).prepare().simulate(horizon=500, observers=[observer])
alone = ElFarolCoalitionsSystem(coalitions=False, random_state=0).prepare().simulate(horizon=500)

# %%
# Lone patrons and coalitions
# ---------------------------
# As in Table 1 of Collins, lone patrons should keep the attendance near the capacity and enjoy about half their
# nights, while coalitions make the attendance swing between empty and crowded nights and lower the returns of all.

fig, (attendance, returns) = plt.subplots(1, 2, figsize=(10, 4))
for name, trajectory in (('lone patrons', alone), ('coalitions', grouped)):
    times = np.asarray(trajectory.times)
    attendance.plot(times, trajectory.get_values('bar.attendance'), lw=0.7, label=name)
    returns.plot(times, trajectory.get_values('bar.mean_score'), label=name)
attendance.axhline(60, color='black', linestyle=':', lw=0.8)
attendance.set_xlabel('night')
attendance.set_ylabel('attendance')
attendance.set_title('Attendance')
attendance.legend()
returns.set_xlabel('night')
returns.set_ylabel('mean smoothed return')
returns.set_title('Returns of the patrons')
returns.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the runs above match Table 1 of Collins: attendance near capacity alone,
# lower returns and wilder swings in coalitions.


check_system(ElFarolCoalitionsSystem(random_state=0))

attendance, swings = alone.get_values('bar.attendance')[1:], grouped.get_values('bar.attendance')[1:]
assert 52 < attendance.mean() < 62
assert alone.get_values('bar.mean_score')[-1] > 0.4
assert grouped.get_values('bar.mean_score')[100:].mean() < alone.get_values('bar.mean_score')[100:].mean() - 0.1
assert swings.std() > 2 * attendance.std()
assert grouped.get_values('bar.coalitions')[-1] < 50
