"""Growth systems: new words and repeated words in a growing text."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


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

    Examples:
        >>> from skcomplex.systems.social.spreading import GrowingWordElement
        >>> group = GrowingWordElement('words', count=1.0, n_members=1)
        >>> group.label, group.count, group.n_members
        ('words', 1.0, 1)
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

    Examples:
        >>> from skcomplex.systems.social.spreading import WritingInteraction
        >>> WritingInteraction('writing', target='words').words_per_step
        100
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

    `simulate()` runs to time 20 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.social.spreading import SimonYuleSystem
        >>> SimonYuleSystem().prepare().system_.elements[0].n_members
        1
    """

    _horizon = 20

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
