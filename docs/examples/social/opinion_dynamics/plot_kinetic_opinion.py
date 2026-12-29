"""
# Kinetic opinion formation

A population is a distribution over seven opinion levels from -1 to 1. In every encounter an opinion moves one level
toward a close opinion and one level away from a distant one. With a narrow confidence and repulsion, an almost
uniform population polarises into the two extremes and the variance of the opinions grows toward one. With a wide
confidence it reaches a consensus and the variance falls to zero.
"""

# %%
# The population starts almost uniform, with a slight lean toward positive opinions, and is persuaded only by
# opinions at most two levels away. The blueprint shows the variance of the opinions, which grows from 0.44 toward 1.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.kinetics import EncounterInteraction
from shared.social.kinetics import ActivityDensityElement
from skcomplex.components.laws.utils import moment
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, KineticSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


def opinion_grid(levels: int) -> npt.NDArray[np.float64]:
    """Return the opinion of every level, evenly spaced from -1 to 1.

    Args:
        levels:
            The number of opinion levels.

    Returns:
        opinions:
            The opinion of every level.
    """
    return np.linspace(-1.0, 1.0, levels)


def persuasion_table(levels: int, confidence: int, persuasion: object, repulsion: object) -> npt.NDArray[np.object_]:
    """Return the transition table of encounters between opinion levels, `A[h, k, i]`.

    A candidate at level `h` that meets a field particle at level `k` within `confidence` levels moves one level
    toward it with probability `persuasion`. One that meets a field particle further away moves one level away from it
    with probability `repulsion`, unless it holds an extreme opinion already.

    Args:
        levels:
            The number of opinion levels.

        confidence:
            The largest distance in levels at which encounters persuade.

        persuasion:
            The probability of moving toward a close opinion, a number or a constant.

        repulsion:
            The probability of moving away from a distant opinion, a number or a constant.

    Returns:
        table:
            The transition probabilities, which sum to one over the outcomes.
    """
    table = np.zeros((levels, levels, levels), dtype=object)
    for candidate in range(levels):
        for field in range(levels):
            toward = int(np.sign(field - candidate))
            outcome, probability = (
                (candidate + toward, persuasion)
                if abs(field - candidate) <= confidence
                else (candidate - toward, repulsion)
            )
            if toward and 0 <= outcome < levels:
                table[candidate, field, outcome] += probability
            table[candidate, field, candidate] += 1 - table[candidate, field].sum()
    return table


def mean_opinion(s: SimpleNamespace, opinions: npt.NDArray[np.float64]) -> Expression:
    """Return the mean opinion of a distribution over opinion levels.

    Args:
        s:
            The namespace of one member of the distribution.

        opinions:
            The opinion of every level.

    Returns:
        mean:
            The normalized first moment.
    """
    return moment(s.x, 1, opinions, normalized=True)


def opinion_variance(s: SimpleNamespace, opinions: npt.NDArray[np.float64]) -> Expression:
    """Return the variance of the opinions of a distribution.

    It grows as opinions polarise.

    Args:
        s:
            The namespace of one member of the distribution.

        opinions:
            The opinion of every level.

    Returns:
        variance:
            The central second moment.
    """
    return moment(s.x, 2, opinions, central=True)


class OpinionEncountersInteraction(EncounterInteraction):
    """Conservative encounters between opinion levels.

    They persuade close opinions and repel distant ones.

    Args:
        label:
            The label of the interaction.

        candidate:
            The path of the distribution over opinion levels whose members move.

        field:
            The path of the distribution over opinion levels they meet, usually the same distribution.

        levels:
            The number of opinion levels.

        confidence:
            The largest distance in levels at which encounters persuade.

        eta:
            The encounter rate.

        persuasion:
            The probability of moving toward a close opinion.

        repulsion:
            The probability of moving away from a distant opinion.
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: Role,
        field: Role,
        levels: Annotated[int, RealSet.open(0, oo)] = 7,
        confidence: Annotated[int, RealSet.closed_open(0, oo)] = 2,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        persuasion: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        repulsion: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label, candidate=candidate, field=field, rate=self._get_rate, kernel=self._get_kernel)
        self.levels = levels
        self.confidence = confidence
        self.eta = eta
        self.persuasion = persuasion
        self.repulsion = repulsion

    def _get_rate(self, s: SimpleNamespace) -> object:
        """Return the encounter rate."""
        return s.get_value('eta')

    def _get_kernel(self, s: SimpleNamespace) -> object:
        """Return the table of the persuasion and repulsion of the opinion levels."""
        persuasion, repulsion = s.get_value('persuasion'), s.get_value('repulsion')
        return persuasion_table(int(self.levels), int(self.confidence), persuasion, repulsion)


def opinion_observables(levels: int) -> list[Observable]:
    """Return the mean opinion and the variance of the opinions of a distribution.

    The distribution is `opinions`.

    Args:
        levels:
            The number of opinion levels.

    Returns:
        observables:
            The observables, each reading the moments of the distribution.
    """
    opinions = opinion_grid(levels)
    return [
        Observable('mean_opinion', partial(mean_opinion, opinions=opinions), group='opinions'),
        Observable('opinion_variance', partial(opinion_variance, opinions=opinions), group='opinions'),
    ]


class KineticOpinionSystem(BaseSystem):
    """The kinetic system of opinion formation over a discrete grid of opinions.

    The population is a distribution over opinion levels from -1 to 1, a site group on a lattice of the levels, which
    starts almost uniform with a slight lean toward positive opinions. Encounters between levels move an opinion one
    level toward a close opinion and one level away from a distant one, and keep the total density. With a wide
    confidence the opinions reach a consensus around the mean, and with a narrow confidence and repulsion they
    polarise into the two extremes.

    The system has the distribution `opinions` and the encounters `encounters`. Its standard observables are the mean
    opinion and the variance of the opinions.

    Args:
        levels:
            The number of opinion levels.

        confidence:
            The largest distance in levels at which encounters persuade.

        persuasion:
            The probability of moving toward a close opinion.

        repulsion:
            The probability of moving away from a distant opinion.

        eta:
            The encounter rate.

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
        - Bellomo et al. 2017
        - Toscani 2006
        - Deffuant et al. 2000
    """

    _topics = ('opinion', 'kinetic', 'distribution', 'polarization')

    @staticmethod
    def _get_levels_of(system: System) -> int:
        """Return the number of opinion levels of a system, the size of its distribution."""
        return int(np.size(next(item.x for item in system.components[:1] if item.label == 'opinions')))

    def __init__(
        self,
        *,
        levels: int = 7,
        confidence: int = 2,
        persuasion: float = 0.3,
        repulsion: float = 0.1,
        eta: float = 1.0,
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
        self.levels = levels
        self.confidence = confidence
        self.persuasion = persuasion
        self.repulsion = repulsion
        self.eta = eta

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        initial = 1.0 + 0.1 * opinion_grid(self.levels)
        system = System(
            self.label,
            components=[
                ActivityDensityElement(
                    'opinions',
                    x=initial / initial.sum(),
                    space=LatticeSpace(self.levels, boundary='fixed'),
                ),
                OpinionEncountersInteraction(
                    'encounters',
                    candidate='opinions',
                    field='opinions',
                    levels=self.levels,
                    confidence=self.confidence,
                    eta=self.eta,
                    persuasion=self.persuasion,
                    repulsion=self.repulsion,
                ),
            ],
            space=LatticeSpace(self.levels, boundary='fixed'),
        )
        if self.observables:
            return system
        return system.set_params(observables=tuple(opinion_observables(KineticOpinionSystem._get_levels_of(system))))


SYSTEM = 'kinetic_opinion'

# The distribution has no spatial view that shows polarisation, so the primary view is the variance over the run.
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/opinion_variance',
        name='variance of opinions',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = KineticOpinionSystem()
trajectory = system.prepare().simulate(horizon=np.arange(121) * 0.5, observers=[observer])

# %%
# Consensus and polarisation
# --------------------------
# Encounters keep the total density, so every distribution sums to one. A confidence wide enough to reach every
# opinion should gather the population around the mean opinion, and narrower confidences with repulsion should push
# it into the extremes, so the final variance should grow as the confidence shrinks.


def final_distribution(confidence, repulsion):
    """Return the final distribution and variance of the opinions for a confidence and a repulsion."""
    system_system = KineticOpinionSystem(confidence=confidence, repulsion=repulsion)
    run = system_system.prepare().simulate(horizon=np.arange(2) * 60.0)
    return run.get_values('opinions.x')[-1], run.get_values('opinion_variance')[-1]


opinions = opinion_grid(7)
cases = {6: 0.0, 3: 0.1, 2: 0.1, 1: 0.2}
results = {confidence: final_distribution(confidence, repulsion) for confidence, repulsion in cases.items()}
fig, (distribution_axis, variance_axis) = plt.subplots(1, 2, figsize=(10, 4))
for confidence, (distribution, _) in results.items():
    distribution_axis.plot(opinions, distribution, marker='o', label=f'confidence {confidence} levels')
distribution_axis.set_xlabel('opinion')
distribution_axis.set_ylabel('density')
distribution_axis.set_title('Final distributions of opinions')
distribution_axis.legend()
variance_axis.plot(list(results), [variance for _, variance in results.values()], marker='o')
variance_axis.set_xlabel('confidence in levels')
variance_axis.set_ylabel('final variance of opinions')
variance_axis.set_title('Narrow confidence polarises, wide confidence agrees')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a wide confidence leads to consensus and a narrow one with
# repulsion to polarisation.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(KineticOpinionSystem())

# The kinetic system validates and starts with the particle solver.
trajectory = KineticOpinionSystem(solver=KineticSolver()).prepare().simulate(horizon=0)
assert trajectory.times.tolist() == [0.0]

# A wide confidence leads to consensus and a narrow one with repulsion to polarisation.
consensus = KineticOpinionSystem(confidence=6, repulsion=0.0).prepare().simulate(horizon=_horizon(60, 60))
polarised = KineticOpinionSystem(confidence=1, repulsion=0.2).prepare().simulate(horizon=_horizon(60, 60))
assert consensus.get_values('opinion_variance')[-1] < 0.1 < consensus.get_values('opinion_variance')[0]
assert polarised.get_values('opinion_variance')[-1] > 0.9
extremes = np.asarray(polarised.get_values('opinions.x')[-1])[[0, -1]].sum()
assert extremes > 0.9
