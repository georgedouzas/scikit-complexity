"""Mandelbrot's least-effort word frequencies, the minimum of cost over entropy."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, ConstraintLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role


class LanguageElement(Element):
    """Language with the exponent `lambda` of its word frequencies.

    Args:
        label:
            The label of the language.

        exponent:
            The initial guess of the exponent, from which it is solved.

    Examples:
        >>> from skcomplex.systems.social.language import LanguageElement
        >>> LanguageElement('language').exponent
        1.0
    """

    def __init__(self, label: str, exponent: float = 1.0) -> None:
        super().__init__(label)
        self.exponent = exponent


class WordElement(Element):
    """Word with the probability of its use.

    The least effort holds its quenched cost.

    Args:
        label:
            The label of the word or the group.

        probability:
            The initial guess of the probability, which the equation replaces.

        n_members:
            The number of words, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.language import WordElement
        >>> WordElement('word', probability=0.5).probability
        0.5
    """

    _visual = ('histograms', {'color_by': 'probability'})

    def __init__(
        self,
        label: str,
        probability: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.probability = probability


class LeastEffortInteraction(Interaction):
    """Probabilities of words that minimise the ratio of the mean cost to the entropy.

    The mean cost is `C` and the entropy `H`. The probabilities that are stationary for `C / H` on the simplex are
    `p_i = exp(-lambda c_i) / Z`, for which `H = lambda C + ln Z`. The ratio is stationary in `lambda` where
    `H = lambda C`, that is where `ln Z = 0`, which solves the exponent. The sum reduces in log space.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds `exponent`.

        words:
            The path of the group of words, which hold `probability`.

        cost:
            The quenched cost of every word.

    Examples:
        >>> from skcomplex.systems.social.language import LeastEffortInteraction
        >>> LeastEffortInteraction('effort', target='language', words='words').words
        'words'
    """

    _law_classes = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        words: Role,
        cost: Annotated[npt.ArrayLike, PerMember('words')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.words = words
        self.cost = cost

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the equations of the exponent and of the probabilities.

        Args:
            s:
                The namespace of the elements a binding of the roles names, with the cost of every word.
        """
        super()._prepare(s)
        weight = -s.target.exponent * s.words.cost
        log_partition = reduction(weight, kind='logsumexp', over=s.words)
        self.laws_: list[BaseLaw] = [
            ConstraintLaw(log_partition == 0, target=s.target.exponent),
            ConstraintLaw(s.words.probability == exp(weight - log_partition), target=s.words.probability),
        ]


class MandelbrotLeastEffortSystem(BaseSystem):
    """The word frequencies that minimise the mean cost of a language over its entropy.

    They are a power law of rank. A word of rank `i` costs `log(i + 1)`, the length of its code, so the probabilities
    are `(i + 1)^-lambda`, where `lambda` makes them sum to 1 (Giordano 2024 §6, after Mandelbrot 1953). The system has
    the states `language.exponent` and `words.probability`, and the least effort `effort` holds the cost `effort.cost`
    of every word.

    Args:
        n_words:
            The number of words.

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
        - Giordano 2024, arXiv 2407.02181
        - Mandelbrot 1953

    Examples:
        >>> from skcomplex.systems.social.language import MandelbrotLeastEffortSystem
        >>> trajectory = MandelbrotLeastEffortSystem(n_words=50).prepare().simulate(horizon=1.0)
        >>> round(float(trajectory.get_values('words.probability')[0].sum()), 6)
        1.0
    """

    _topics = ('power law', 'least effort', 'entropy', 'static')

    def __init__(
        self,
        *,
        n_words: int = 200,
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
        self.n_words = n_words

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        costs = np.log(np.arange(1, self.n_words + 1) + 1.0)
        words = WordElement('words', n_members=self.n_words)
        effort = LeastEffortInteraction('effort', target='language', words='words', cost=costs)
        return System(
            self.label,
            elements=[words, LanguageElement('language')],
            interactions=[effort],
        )
