"""The binary perceptron as a constraint satisfaction problem.

Its satisfiability collapses at a critical load.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Any, ClassVar, cast

import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.extras import load_extra
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state

SENSES = ('at-least', 'at-most')

type Cardinality = tuple[Sequence[int], int, str]


class SatisfiabilityInteraction(Interaction):
    """Reveal constraints on the Boolean states of a group and decide them.

    The constraints come step by step, and one incremental solver decides them. Every step adds the next `reveal`
    constraints to one PySAT solver, of the extra `algebra`, which keeps what it learned, and sets the states of the
    members to a satisfying assignment when one exists. The interaction reports `satisfiable`, 1 or 0, and `revealed`,
    the number of active constraints, every step. Its role accepts Boolean states only, so a real state raises
    `RoleElementError`.

    A literal is a member index from 1, negative for its negation. A clause is a tuple of literals that holds when one
    of them holds, and a cardinality constraint is a tuple `(literals, bound, sense)` that holds when at least, for the
    sense `'at-least'`, or at most, for `'at-most'`, `bound` of its literals hold. The clauses are revealed first and
    the cardinality constraints after them, each in the order given.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group.

        state:
            The name of the Boolean state of the members.

        clauses:
            The clauses, each a tuple of literals.

        cardinalities:
            The cardinality constraints, each a tuple `(literals, bound, sense)`.

        reveal:
            The number of constraints revealed per step.

        solver:
            The name of the PySAT solver.

        phase:
            The name of the phase of the step the rule runs in, or `None` for the default phase.

    Raises:
        ValidationError:
            A clause holds no literal or a literal 0, a cardinality constraint is no tuple of three, holds a literal
            0, a bound outside the number of its literals or an unknown sense, or the number revealed per step is not
            positive, raised by `prepare`.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import SatisfiabilityInteraction
        >>> interaction = SatisfiabilityInteraction(
        ...     'sat', target='bits', state='active', clauses=[(1, -2)], cardinalities=[((1, 2, 3), 2, 'at-most')]
        ... )
        >>> interaction.cardinalities[0][2]
        'at-most'
    """

    _reports: ClassVar[tuple[str, ...]] = ('satisfiable', 'revealed')

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Annotated[Role, 'boolean'],
        state: str,
        clauses: Sequence[Sequence[int]] = (),
        cardinalities: Sequence[Cardinality] = (),
        reveal: int = 1,
        solver: str = 'cadical153',
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.clauses = clauses
        self.cardinalities = cardinalities
        self.reveal = reveal
        self.solver = solver
        self.phase = phase

    def _check_clause(self, clause: Sequence[int]) -> None:
        """Raise an error for a clause without literals or with a literal 0.

        Args:
            clause:
                The literals of the clause.

        Raises:
            ValidationError:
                The clause holds no literal or a literal 0.
        """
        if not len(clause) or 0 in clause:
            error_msg = (
                f'The clause {tuple(clause)} in the clauses of {self.label!r} needs literals, member indices from 1, '
                'none of them 0.'
            )
            raise ValidationError(error_msg)

    def _check_cardinality(self, cardinality: object) -> None:
        """Raise an error for a cardinality constraint of the wrong form, a literal 0, a bad bound, or sense.

        Args:
            cardinality:
                The constraint, a tuple `(literals, bound, sense)`.

        Raises:
            ValidationError:
                The constraint is no tuple of three, holds a literal 0, a bound outside the number of its literals,
                or an unknown sense.
        """
        if not isinstance(cardinality, tuple) or len(cardinality) != len(('literals', 'bound', 'sense')):
            error_msg = (
                f'The constraint {cardinality!r} in the cardinalities of {self.label!r} is no tuple '
                '(literals, bound, sense).'
            )
            raise ValidationError(error_msg)
        literals, bound, sense = cardinality
        if sense not in SENSES or 0 in literals or not 0 <= bound <= len(literals):
            error_msg = (
                f'The constraint of {tuple(literals)} in the cardinalities of {self.label!r} has bound {bound} and '
                f'sense {sense!r}. Use literals that are not 0, a bound up to their number, and a sense of '
                f'{", ".join(SENSES)}.'
            )
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a bad clause, a bad cardinality constraint, or a bad number revealed per step.

        Raises:
            ValidationError:
                A clause or a cardinality constraint is invalid, or the number revealed per step is not positive.
        """
        super()._check()
        if self.reveal < 1:
            error_msg = f'The satisfiability {self.label!r} has reveal={self.reveal!r}. Reveal at least 1 per step.'
            raise ValidationError(error_msg)
        for clause in self.clauses:
            self._check_clause(clause)
        for cardinality in self.cardinalities:
            self._check_cardinality(cardinality)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._decide, phase=self.phase)]

    def _get_clauses(self, index: int, pool: object) -> list[list[int]]:
        """Return the clauses of the constraint of an index, a clause before the cardinality constraints.

        A cardinality constraint is encoded with variables of the shared pool.
        """
        if index < len(self.clauses):
            return [list(self.clauses[index])]
        literals, bound, sense = self.cardinalities[index - len(self.clauses)]
        cardinality = load_extra('pysat.card', 'algebra', 'SatisfiabilityInteraction').CardEnc
        encode = cardinality.atleast if sense == 'at-least' else cardinality.atmost
        return [list(clause) for clause in encode(lits=list(literals), bound=bound, vpool=pool).clauses]

    def _decide(self, system: SystemViewProtocol) -> None:
        """Reveal the next constraints, decide them, and set the members to a solution.

        The solution is a satisfying assignment, set when one exists.
        """
        agents = system.get_agents(self.target)
        if 'solver' not in system.storage:
            solvers = load_extra('pysat.solvers', 'algebra', 'SatisfiabilityInteraction')
            formula = load_extra('pysat.formula', 'algebra', 'SatisfiabilityInteraction')
            system.storage.update(
                solver=solvers.Solver(name=self.solver),
                pool=formula.IDPool(start_from=len(agents) + 1),
                revealed=0,
            )
        solver: Any = system.storage['solver']
        pool = system.storage['pool']
        revealed = cast(int, system.storage['revealed'])
        following = min(revealed + self.reveal, len(self.clauses) + len(self.cardinalities))
        clauses = [clause for index in range(revealed, following) for clause in self._get_clauses(index, pool)]
        for clause in clauses:
            solver.add_clause(clause)
        system.storage['revealed'] = following
        satisfiable = solver.solve()
        if satisfiable:
            holding = {literal for literal in solver.get_model() if literal > 0}
            for index, agent in enumerate(agents, start=1):
                setattr(agent, self.state, float(index in holding))
        system.report('satisfiable', float(satisfiable))
        system.report('revealed', float(following))


class BinaryWeightElement(Element):
    """Weight of a binary perceptron.

    The state 1 stands for `+1` and the state 0 for `-1`.

    Args:
        label:
            The label of the weight or the group.

        active:
            Whether the weight is `+1`.

        n_members:
            The number of weights, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import BinaryWeightElement
        >>> BinaryWeightElement('weight', active=1.0).active
        1.0
    """

    def __init__(
        self,
        label: str,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.active = active


class PerceptronSatisfiabilitySystem(BaseSystem):
    """A binary perceptron that must store random patterns.

    The patterns are revealed one per step, as cardinality constraints. A pattern `xi` of output `sigma` holds when
    `sigma sum_i w_i xi_i > 0`, so with an odd number `N` of weights `w_i = +-1`, when at least `(N + 1) / 2` of the
    literals `w_i = sigma xi_i` hold. The patterns are satisfiable up to the critical load `p / N` of about 0.83 in the
    limit of many weights (Bertin 2021 §6.3.3, Ex. 6.4). The patterns are drawn from `random_state`, so a disorder
    average sweeps it with `sweep`. The system has the group `weights` and the reports `decide.satisfiable` and
    `decide.revealed`.

    Args:
        n_weights:
            The number of weights, which is odd.

        load:
            The number of patterns over the number of weights.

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

    Raises:
        ValidationError:
            The number of weights is even, so a pattern can tie.

    References:
        - Bertin 2021
        - Krauth and Mezard 1989

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import PerceptronSatisfiabilitySystem
        >>> PerceptronSatisfiabilitySystem(
        ...     n_weights=3, load=1.0, random_state=0
        ... ).prepare().system_.interactions[0].cardinalities[0][1]
        2
    """

    _topics = ('perceptron', 'satisfiability', 'disorder', 'critical load')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        n_weights: int = 21,
        load: float = 1.5,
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
        self.n_weights = n_weights
        self.load = load

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        if self.n_weights % 2 == 0:
            error_msg = (
                f'perceptron_satisfiability has n_weights={self.n_weights!r}. Use an odd number, so no pattern ties.'
            )
            raise ValidationError(error_msg)
        rng = check_random_state(self.random_state)
        n_patterns = round(self.load * self.n_weights)
        patterns = rng.choice([-1, 1], size=(n_patterns, self.n_weights)) * rng.choice([-1, 1], size=(n_patterns, 1))
        indices = np.arange(1, self.n_weights + 1)
        cardinalities = [
            (tuple((indices * pattern).tolist()), (self.n_weights + 1) // 2, 'at-least') for pattern in patterns
        ]
        weights = BinaryWeightElement('weights', n_members=self.n_weights)
        decide = SatisfiabilityInteraction('decide', target='weights', state='active', cardinalities=cardinalities)
        return System(self.label, elements=[weights], interactions=[decide])
