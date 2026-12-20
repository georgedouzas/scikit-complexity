"""
# Simon-Yule text growth

A text grows word by word: with a small probability the next word is new, and otherwise it repeats a word already in
the text, chosen in proportion to how often it has been used. The rich get richer, so a few words come to dominate and
the number of distinct words grows in proportion to the length of the text.
"""

# %%
# The example builds `SimonYuleSystem` with the innovation probability 0.1 and 100 words written per step, and
# runs for 100 steps, a text of 10,000 words. The default blueprint shows the number of distinct words, which grows
# linearly.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class GrowingWordView(AgentViewProtocol, Protocol):
    """View of a word of the Simon system, with its count as an attribute."""

    count: float


class GrowingWordElement(Element):
    """Distinct word of the Simon system.

    It holds the number of times it occurs in the text.

    Args:
        label:
            The label of the agent or group.

        count:
            The number of occurrences, one per word or shared.

        n_members:
            The number of words, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        count: Annotated[object, NN] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.count = count


class WritingInteraction(Interaction):
    """Writing of the Simon system, a number of words per step.

    Every next word is new with probability `innovation`, and otherwise repeats a random earlier occurrence, so a word
    is repeated with probability proportional to its count.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of words.

        words_per_step:
            The number of words written per step.

        innovation:
            The probability that the next word of the text is new.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        words_per_step: int = 100,
        innovation: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.words_per_step = words_per_step
        self.innovation = innovation

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the writing as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._write)]

    def _write(self, system: SystemView) -> None:
        """Write the words of one step.

        Args:
            system:
                The system.
        """
        words = cast(list[GrowingWordView], system.get_agents('target'))
        if not words:
            return
        innovation = system.get_parameter('innovation')
        counts = [int(word.count) for word in words]
        tokens = np.repeat(np.arange(len(counts)), counts).tolist()
        for _ in range(self.words_per_step):
            index = (
                len(counts)
                if system.random_state.random() < innovation
                else tokens[int(system.random_state.integers(len(tokens)))]
            )
            if index == len(counts):
                counts.append(0)
            counts[index] += 1
            tokens.append(index)
        for word, count in zip(words, counts, strict=False):
            word.count = float(count)
        for count in counts[len(words) :]:
            system.create('target', count=float(count))


class SimonYuleSystem(BaseSystem):
    """The Simon system of a text that grows from one word.

    Its word counts follow a power law. The count of the word of rank `r` falls as `r^-(1 - innovation)`, so the
    rank-frequency slope is `1 - innovation`, and the share of words that occur `k` times falls as
    `k^-(1 + 1 / (1 - innovation))`. The number of distinct words grows as `innovation` times the length of the text.
    The system has the group `words`.

    Args:
        innovation:
            The probability that the next word is new.

        words_per_step:
            The number of words written per step.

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
        - Simon 1955
        - Yule 1925
        - Thurner, Hanel, and Klimek 2018
    """

    _topics = ('agents', 'growth', 'power law', 'language')

    def __init__(
        self,
        *,
        innovation: float = 0.1,
        words_per_step: int = 100,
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
        self.innovation = innovation
        self.words_per_step = words_per_step

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        words = GrowingWordElement('words', count=1.0, n_members=1)
        return System(
            self.label,
            elements=[words],
            interactions=[
                WritingInteraction(
                    'writing',
                    target='words',
                    words_per_step=self.words_per_step,
                    innovation=self.innovation,
                ),
            ],
        )


SYSTEM = 'simon_yule'

system = SimonYuleSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(101.0))

# %%
# Zipf's law and vocabulary growth
# --------------------------------
# The count of the word of rank `r` should fall as `r^(-1 / (1 - innovation))`, a slope of -1.11 on logarithmic axes,
# away from the first word, which has been repeated since the start, and the number of distinct words should be close
# to `innovation` times the length of the text.

counts = np.sort(trajectory.get_agents('words', len(trajectory.times) - 1).values['count'])[::-1]
ranks = np.arange(1, len(counts) + 1)
lengths = trajectory.times * 100
distinct = [len(trajectory.get_agents('words', frame).ids) for frame in range(len(trajectory.times))]
fig, (zipf, growth) = plt.subplots(1, 2, figsize=(10, 4))
zipf.loglog(ranks, counts, '.', label='simulation')
zipf.loglog(ranks, counts[9] * (ranks / 10) ** (-1 / 0.9), color='black', label='slope -1 / (1 - 0.1)')
zipf.set_xlabel('rank of the word')
zipf.set_ylabel('count')
zipf.set_title('Rank-frequency: Zipf law')
zipf.legend()
growth.plot(lengths, distinct, label='simulation')
growth.plot(lengths, 0.1 * lengths, color='black', linestyle='--', label='0.1 x length')
growth.set_xlabel('length of the text')
growth.set_ylabel('distinct words')
growth.set_title('Vocabulary grows linearly')
growth.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the text has its length and about `innovation` times as many
# distinct words, and the counts of the top words fall with the rank slope `1 - innovation`.


def _configured(system: BaseSystem, **settings: object) -> BaseSystem:
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted and value is not None and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _horizon(until: float, dt: float | None = None) -> float | npt.NDArray[np.float64]:
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system: BaseSystem, until: float, *, dt: float | None = None) -> TrajectoryResult:
    """Return the trajectory of a system prepared and run with a fixed random state."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory: TrajectoryResult, group: str, name: str, frame: int = -1) -> npt.NDArray[np.float64]:
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(SimonYuleSystem(random_state=0))
word_counts = _values(_run(SimonYuleSystem(innovation=0.1), 100), 'words', 'count')
assert word_counts.sum() == 10_001
assert abs(len(word_counts) - 1000) <= 100
assert word_counts.max() > 100 * np.median(word_counts)
top = np.sort(_values(_run(SimonYuleSystem(innovation=0.5, words_per_step=1000), 20), 'words', 'count'))[::-1]
slope = -np.polyfit(np.log(np.arange(1, 101)), np.log(top[:100]), 1)[0]
assert abs(slope - 0.5) <= 0.1
