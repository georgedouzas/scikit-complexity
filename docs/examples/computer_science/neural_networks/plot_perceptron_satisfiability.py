"""
# Binary perceptron satisfiability

A perceptron of `N` weights `+-1` must give the right output on random patterns, revealed one at a time. Each pattern is
a cardinality constraint, and an incremental SAT solver decides whether weights that satisfy them all still exist. The
solutions run out near the critical load `p / N = 0.83`.
"""

# %%
# The system reveals one pattern per step, and logs the weights the solver finds until none exist.

import itertools
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Any, ClassVar, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import RoleElementError, ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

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


SYSTEM = 'perceptron_satisfiability'

system = PerceptronSatisfiabilitySystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=31, observers=[observer])

# %%
# The satisfiable share against the load
# --------------------------------------
# The patterns are quenched, so every `random_state` of the system draws other patterns, and the share of
# satisfiable draws falls ever more sharply as the system grows. `sweep` runs a clone of the system for every seed of
# its patterns.

fig, ax = plt.subplots(figsize=(7, 4))
for n_weights in (15, 21):
    draws = sweep(
        PerceptronSatisfiabilitySystem(n_weights=n_weights, random_state=0),
        {'random_state': list(range(20))},
        scoring={'satisfiable': lambda trajectory: trajectory.get_values('decide.satisfiable')},
        horizon=31,
    )
    shares = draws['score_satisfiable'].mean(axis=0)
    ax.plot(np.arange(1, shares.size) / n_weights, shares[1:], 'o-', markersize=3, label=f'N = {n_weights}')
ax.axvline(0.83, color='black', linestyle='--', label='critical load 0.83')
ax.set_xlabel('load p / N')
ax.set_ylabel('share of satisfiable draws')
ax.set_title('The solutions run out near the critical load')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the satisfiable fraction falls with the load, and wrong
# settings are refused.


STEPS = 26


def _satisfiable_shares(n_weights: int) -> np.ndarray:
    """Return the share of 20 seeds that are satisfiable at every number of patterns."""
    seeds = {'random_state': list(range(20))}
    scoring = {'satisfiable': lambda trajectory: trajectory.get_values('decide.satisfiable')}
    result = sweep(
        PerceptronSatisfiabilitySystem(n_weights=n_weights, random_state=0),
        seeds,
        scoring=scoring,
        horizon=STEPS,
    )
    return result['score_satisfiable'].mean(axis=0)


class WeightElement(Element):
    """Member with a Boolean weight."""

    def __init__(
        self,
        label: str,
        active: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.active = active


def _pattern_constraint(pattern: np.ndarray, output: int) -> tuple[tuple[int, ...], int, str]:
    """Return the constraint that at least a majority of the literals `w_i = output * pattern_i` hold."""
    literals = tuple(int(sign * index) for index, sign in enumerate(pattern * output, start=1))
    return literals, (len(pattern) + 1) // 2, 'at-least'


def _perceptron(size: int, count: int, seed: int) -> tuple[System, np.ndarray, np.ndarray]:
    """Return a perceptron of Boolean weights that reveals random patterns, with the patterns and outputs."""
    rng = np.random.default_rng(seed)
    patterns = rng.choice([-1, 1], (count, size))
    outputs = rng.choice([-1, 1], count)
    constraints = [_pattern_constraint(pattern, int(output)) for pattern, output in zip(patterns, outputs, strict=True)]
    group = WeightElement('weights', n_members=size)
    decide = SatisfiabilityInteraction('decide', target='weights', state='active', cardinalities=constraints)
    return System(elements=[group], interactions=[decide]), patterns, outputs


def _holds(weights: np.ndarray, patterns: np.ndarray, outputs: np.ndarray) -> np.ndarray:
    """Return which patterns the signed weights classify as their outputs."""
    return np.sign(patterns @ weights) == outputs


def _decide(**constraints: object) -> SatisfiabilityInteraction:
    """Return the satisfiability of three Boolean weights with constraints."""
    return SatisfiabilityInteraction('decide', target='weights', state='active', **constraints)


check_system(PerceptronSatisfiabilitySystem(random_state=0))

# The share of satisfiable seeds falls from above 0.9 at the load 0.5 to below 0.1 at the load 1.2.
for n_weights in [15, 21]:
    shares = _satisfiable_shares(n_weights)
    assert shares[round(0.5 * n_weights)] > 0.9
    assert shares[round(1.2 * n_weights)] < 0.1

# An even number of weights, whose patterns can tie, is refused.
with expect_error(ValidationError, 'n_weights'):
    PerceptronSatisfiabilitySystem(n_weights=20, random_state=0).prepare()

# A state that is not Boolean is reported by the role domain check with the role and the state.
group = Element('weights', values={'active': np.zeros(3)}, n_members=3)
decide = SatisfiabilityInteraction('decide', target='weights', state='active', clauses=[(1,)])
system = System(elements=[group], interactions=[decide])
with expect_error(RoleElementError, 'active'):
    system.prepare().simulate(horizon=1)

# A pattern of 21 weights becomes the constraint that at least 11 literals hold.
pattern = np.ones(21, dtype=int)
pattern[3] = -1
literals, bound, sense = _pattern_constraint(pattern, -1)
assert bound == 11
assert sense == 'at-least'
assert literals[0] == -1
assert literals[3] == 4

# The verdict of every step equals enumerating all weights and that assignments satisfy the patterns.
system, patterns, outputs = _perceptron(3, 8, 0)
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=8)
verdicts = trajectory.get_values('decide.satisfiable')
candidates = [np.asarray(item) for item in itertools.product([-1, 1], repeat=3)]
for step in range(1, 9):
    revealed = patterns[:step], outputs[:step]
    expected = any(_holds(candidate, *revealed).all() for candidate in candidates)
    assert bool(verdicts[step]) == expected
    if expected:
        weights = np.asarray(trajectory.get_agents('weights', step).values['active'], dtype=float)
        assert _holds(2 * weights - 1, *revealed).all()

# The mean load at the first unsatisfiable step lies between 0.7 and 1.0 over 20 replicates.
loads = []
for seed in range(20):
    system, _, _ = _perceptron(21, 40, seed)
    verdicts = (
        system.set_params(random_state=seed)
        .prepare()
        .simulate(horizon=40)
        .get_values(
            'decide.satisfiable',
        )
    )
    loads.append(int(np.argmax(verdicts[1:] == 0)) + 1)
assert 0.7 <= np.mean(loads) / 21 <= 1.0

# A bad clause or cardinality constraint raises an error that names the interaction and the keyword.
for constraints, match in [
    ({'clauses': [()]}, "clause .* in the clauses of 'decide'"),
    ({'clauses': [(1, 0)]}, "clause .* in the clauses of 'decide'"),
    ({'cardinalities': [((1, 2), 1)]}, "in the cardinalities of 'decide' is no tuple"),
    ({'cardinalities': [((1, 0), 1, 'at-least')]}, "cardinalities of 'decide' has bound 1"),
    ({'cardinalities': [((1, 2), 3, 'at-least')]}, 'bound 3'),
    ({'cardinalities': [((1, 2), 1, 'exactly')]}, "sense 'exactly'"),
]:
    with expect_error(ValidationError, match):
        _decide(**constraints).prepare()

# The clauses are revealed before the cardinality constraints, which make the problem unsatisfiable.
group = WeightElement('weights', n_members=3)
decide = _decide(clauses=[(1,), (2,)], cardinalities=[((1, 2, 3), 1, 'at-most')])
trajectory = System(elements=[group], interactions=[decide], random_state=0).prepare().simulate(horizon=3)
assert trajectory.get_values('decide.satisfiable')[1:].tolist() == [1.0, 1.0, 0.0]
assert trajectory.get_values('decide.revealed')[1:].tolist() == [1.0, 2.0, 3.0]
