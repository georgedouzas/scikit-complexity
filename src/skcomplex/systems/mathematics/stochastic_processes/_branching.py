"""Stochastic process systems of branching processes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import numpy as np
from sage.all__sagemath_symbolics import NN

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Call, Observable, Role

OFFSPRING_LAWS = ('poisson', 'geometric')
PROBABILITY_TOLERANCE = 1e-9


class IndividualView(AgentViewProtocol, Protocol):
    """View of an individual of a branching process, with its values as attributes."""

    generation: float


class IndividualElement(Element):
    """Individuals of a branching process, each with its generation `generation`.

    Args:
        label:
            The label of the individuals.

        generation:
            The initial generation, one per individual or shared.

        n_members:
            The number of individuals, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import IndividualElement
        >>> IndividualElement('population', n_members=10).n_members
        10
    """

    _visual = ('agents', {'color_by': 'generation'})

    def __init__(
        self,
        label: str,
        *,
        generation: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.generation = generation


class GenerationElement(Element):
    """The size of the current generation of a branching process, as one count.

    Args:
        label:
            The label of the generation.

        count:
            The initial number of individuals.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import GenerationElement
        >>> GenerationElement('population', count=10.0).count
        10.0
    """

    def __init__(self, label: str, *, count: Annotated[float, NN] = 1.0) -> None:
        super().__init__(label)
        self.count = count


class BranchingInteraction(Interaction):
    """Replacement of every individual by a random number of offspring at every step.

    The offspring belong to the next generation and act from the next step on, so every step is one generation. The
    number of offspring is Poisson or geometric of mean `m`, or drawn from the probabilities `p_k` of `k` offspring.

    Args:
        label:
            The label of the interaction.

        target:
            The individuals that reproduce and die.

        m:
            The mean number of offspring of an individual for a Poisson or geometric law.

        offspring:
            The law of the number of offspring, `'poisson'`, `'geometric'`, or the probabilities of 0, 1, 2, and more
            offspring, which sum to 1.

    Raises:
        ValidationError:
            The offspring law is unknown, or its probabilities are negative or do not sum to 1.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import BranchingInteraction
        >>> BranchingInteraction('reproduction', m=1.5, offspring='geometric').offspring
        'geometric'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'population',
        m: float = 1.0,
        offspring: str | Sequence[float] = 'poisson',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.offspring = offspring

    @staticmethod
    def _check_offspring(offspring: str | Sequence[float]) -> None:
        """Raise an error for an unknown offspring law or invalid probabilities."""
        if isinstance(offspring, str):
            if offspring not in OFFSPRING_LAWS:
                error_msg = (
                    f'Unknown offspring law {offspring!r}. Use one of {", ".join(OFFSPRING_LAWS)}, '
                    'or a sequence of probabilities.'
                )
                raise ValidationError(error_msg)
            return
        probabilities = np.asarray(offspring, dtype=float)
        if probabilities.ndim != 1 or (probabilities < 0).any() or abs(probabilities.sum() - 1) > PROBABILITY_TOLERANCE:
            error_msg = f'The offspring probabilities {list(offspring)} must be nonnegative and sum to 1.'
            raise ValidationError(error_msg)

    @staticmethod
    def _draw_offspring(offspring: str | Sequence[float], m: float, count: int, rng: np.random.Generator) -> int:
        """Return the total number of offspring of `count` individuals.

        The total is a Poisson draw of mean `count m`, a negative binomial draw for geometric offspring, or the sum of a
        multinomial draw over the numbers of offspring of a finite law.
        """
        if count == 0:
            return 0
        if offspring == 'poisson':
            return int(rng.poisson(count * m))
        if offspring == 'geometric':
            return int(rng.negative_binomial(count, 1 / (1 + m)))
        probabilities = np.asarray(offspring, dtype=float)
        return int(rng.multinomial(count, probabilities / probabilities.sum()) @ np.arange(len(probabilities)))

    def _check(self) -> None:
        """Raise an error for an offspring law the interaction cannot take.

        Raises:
            ValidationError:
                The offspring law is unknown, or its probabilities are negative or do not sum to 1.
        """
        super()._check()
        self._check_offspring(self.offspring)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the reproduction of every individual as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._replace)]

    def _replace(self, agent: IndividualView, system: SystemView) -> None:
        """Create the offspring of an individual and remove it."""
        for _ in range(self._draw_offspring(self.offspring, self.m, 1, system.random_state)):
            agent.create(generation=agent.generation + 1)
        agent.remove()


class GenerationInteraction(Interaction):
    """Replacement of the size of a generation by the total offspring of its members.

    The total is drawn at once, as a Poisson draw of mean `n m`, a negative binomial draw for geometric offspring, or
    the sum of a multinomial draw over the numbers of offspring of a finite law, so every step is one generation.

    Args:
        label:
            The label of the interaction.

        target:
            The size of the generation.

        m:
            The mean number of offspring of an individual for a Poisson or geometric law.

        offspring:
            The law of the number of offspring, `'poisson'`, `'geometric'`, or the probabilities of 0, 1, 2, and more
            offspring, which sum to 1.

    Raises:
        ValidationError:
            The offspring law is unknown, or its probabilities are negative or do not sum to 1.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import GenerationInteraction
        >>> GenerationInteraction('reproduction', offspring=[0.25, 0.5, 0.25]).offspring
        [0.25, 0.5, 0.25]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'population',
        m: float = 1.0,
        offspring: str | Sequence[float] = 'poisson',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.offspring = offspring

    def _check(self) -> None:
        """Raise an error for an offspring law the interaction cannot take.

        Raises:
            ValidationError:
                The offspring law is unknown, or its probabilities are negative or do not sum to 1.
        """
        super()._check()
        BranchingInteraction._check_offspring(self.offspring)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw of the size of the next generation as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        count = context.target.count
        self.laws_: list[BaseLaw] = [UpdateLaw(count, Call(self._draw_total, (count,), random=True))]

    def _draw_total(self, t: float, count: float, *, random_state: np.random.Generator) -> float:
        """Return the total number of offspring of `count` individuals."""
        return float(BranchingInteraction._draw_offspring(self.offspring, self.m, int(count), random_state))


class GaltonWatsonSystem(BaseSystem):
    """A Galton-Watson branching process with Poisson, geometric, or finite offspring.

    Every step is one generation.

    The mean size of generation `n` is `n_individuals m^n`, where `m` is the mean number of offspring. The process dies
    out with certainty for `m <= 1`, unless every individual has exactly one offspring, and survives with a positive
    probability for `m > 1`. With `individuals`, the system has the group `population`, whose count is the size of the
    current generation. Without it, the system has the state `population.count` alone, whose next value is drawn as
    the total offspring of the generation, so a large generation costs no more than a small one. The system draws
    nothing when it is prepared, so the `random_state` of `simulate` seeds its runs.

    `simulate()` runs to time 20 by default, in frames at the default spacing of its form.

    Args:
        n_individuals:
            The size of the first generation.

        m:
            The mean number of offspring of an individual for a Poisson or geometric law.

        offspring:
            The law of the number of offspring, `'poisson'`, `'geometric'`, or the probabilities of 0, 1, 2, and more
            offspring, which sum to 1.

        individuals:
            Whether every individual is an agent of the group `population`, or only the size of the generation is
            tracked.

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

    Raises:
        ValidationError:
            The offspring law is unknown, or its probabilities are negative or do not sum to 1.

    References:
        - Watson and Galton 1875
        - Gros 2015
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import GaltonWatsonSystem
        >>> GaltonWatsonSystem(n_individuals=5, m=1.2).prepare().system_.elements[0].n_members
        5
        >>> system = GaltonWatsonSystem(
        ...     n_individuals=5, offspring=[0.0, 0.0, 1.0], individuals=False, random_state=0).prepare()
        >>> system.simulate(horizon=3).get_values('population.count')[-1]
        40.0
    """

    _horizon = 20

    _topics = ('branching process', 'agents', 'extinction', 'criticality')

    def __init__(
        self,
        *,
        n_individuals: int = 10,
        m: float = 1.0,
        offspring: str | Sequence[float] = 'poisson',
        individuals: bool = True,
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
        self.n_individuals = n_individuals
        self.m = m
        self.offspring = offspring
        self.individuals = individuals

    def _build_system(self) -> System:
        """Return the first generation and its reproduction, by individual or by count."""
        if self.individuals:
            element: Element = IndividualElement('population', n_members=self.n_individuals)
            reproduction: Interaction = BranchingInteraction(
                'reproduction',
                target='population',
                m=self.m,
                offspring=self.offspring,
            )
        else:
            element = GenerationElement('population', count=float(self.n_individuals))
            reproduction = GenerationInteraction(
                'reproduction',
                target='population',
                m=self.m,
                offspring=self.offspring,
            )
        return System(self.label, elements=[element], interactions=[reproduction])
