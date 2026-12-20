"""
# Mandelbrot least-effort word frequencies

A language minimises the mean cost of its words over its entropy, and a word of rank `i` costs `log(i + 1)`. The minimum
gives the power law of Zipf, `p_i = (i + 1)^-lambda`, whose exponent makes the probabilities sum to 1.
"""

# %%
# The system solves the exponent and the probabilities of 200 words once, from the stationarity of the ratio.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, ConstraintLaw
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role


class LanguageElement(Element):
    """Language with the exponent `lambda` of its word frequencies.

    Args:
        label:
            The label of the language.

        exponent:
            The initial guess of the exponent, from which it is solved.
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


SYSTEM = 'mandelbrot_least_effort'

system = MandelbrotLeastEffortSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.0)
probabilities = trajectory.get_values('words.probability')[0]

# %%
# The exponent against the vocabulary
# -----------------------------------
# A `sweep` varies the number of words. The exponent grows towards 1.73, where the zeta function is 2, the limit
# of an infinite vocabulary.

sizes = [5, 10, 20, 50, 100, 200, 400]
scoring = {'exponent': lambda trajectory: trajectory.get_values('language.exponent')[0]}
result = sweep(MandelbrotLeastEffortSystem(), {'n_words': sizes}, scoring=scoring, horizon=1.0)
exponents = result['score_exponent']
ranks = np.arange(1, probabilities.size + 1)
fig, (law, trend) = plt.subplots(1, 2, figsize=(10, 4))
law.loglog(ranks + 1, probabilities, '.')
law.set_xlabel('rank i + 1')
law.set_ylabel('probability')
law.set_title('A power law of rank')
trend.semilogx(sizes, exponents, 'o-')
trend.axhline(1.7286, color='black', linestyle='--', label='infinite vocabulary')
trend.set_xlabel('number of words')
trend.set_ylabel('exponent lambda')
trend.set_title('The exponent grows with the vocabulary')
trend.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, its frequencies are the power law of the solved exponent, and
# that exponent minimises the mean cost over the entropy.


def _cost_over_entropy(exponent: float, costs: np.ndarray) -> float:
    """Return the mean cost over the entropy of the Boltzmann weights of an exponent."""
    weights = np.exp(-exponent * costs)
    weights = weights / weights.sum()
    return float((weights * costs).sum() / -(weights * np.log(weights)).sum())


check_system(MandelbrotLeastEffortSystem())
prepared = MandelbrotLeastEffortSystem().prepare()
solved = prepared.simulate(horizon=1.0)
exponent = float(solved.get_values('language.exponent')[0])
costs = np.asarray(prepared.system_.get_params()['effort__cost'], dtype=float)
np.testing.assert_allclose(
    solved.get_values('words.probability')[0],
    (np.arange(1, costs.size + 1) + 1.0) ** -exponent,
    atol=1e-9,
)
ratio = _cost_over_entropy(exponent, costs)
assert ratio < _cost_over_entropy(exponent - 0.1, costs)
assert ratio < _cost_over_entropy(exponent + 0.1, costs)
