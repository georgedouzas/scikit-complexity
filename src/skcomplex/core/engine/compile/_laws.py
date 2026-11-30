"""Define the laws the compiler lowers to and the groups of law classes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace

import numpy as np
from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement

from ..._tags import LawTags, Tags
from ...components.laws import BaseLaw, EventLaw, ObjectiveLaw, RateLaw
from ...components.laws._local_rule import _LocalRuleLaw
from ...components.laws._rule import _RuleLaw
from ...components.laws.utils._bilinear import bilinears_in, unpack_bilinear
from ...components.types import Target
from ...enums import MoveKind, SamplerKind, ScheduleKind
from ...errors import ValidationError
from ..problems._lowered_kernels import _BoundaryLaw
from ..problems._monte_carlo_kernel import _Move, _Sampler

AGENT_LAWS = (_RuleLaw,)
INFEASIBLE_POLICIES = ('raise', 'zero', 'hold')
RELATIONS = (operator.eq, operator.le, operator.ge)
SENSES = ('max', 'min')
SWEEPS = (ScheduleKind.CHECKERBOARD, ScheduleKind.RANDOM_SEQUENTIAL, ScheduleKind.COLORED, ScheduleKind.AUTO)


@dataclass(frozen=True)
class _SiteObjective:
    """The cost of one site of a lattice.

    It is every term of the total cost that reads the value of the site.
    The expression reads the neighbours of `over` with `neighbors`, and the change of a move is the cost at the
    proposed value less the cost at the current value.
    """

    expression: object
    over: object


@dataclass(frozen=True)
class _SampleLaw(BaseLaw):
    """A law of a Monte Carlo sweep that samples states by proposed moves.

    In each unit of time the law makes one sweep. It proposes moves and accepts them by the change of `objective`, so
    the states follow the distribution of a Markov chain Monte Carlo method.

    Unlike `UpdateLaw`, which sets the next value by a rule, it proposes values and accepts or rejects them. Choose it
    when the states follow a Boltzmann distribution of an energy.

    It appears in many fields. Spins of a magnet in the Ising model, cells in the cellular Potts model, and residents in
    a model of segregation are sampled this way.

    Args:
        objective:
            The local objective of a site and its neighbourhood.

        move:
            The move proposed at a site.

        sampler:
            The acceptance of moves, with its intensity and schedule, or `None` for Metropolis acceptance at the
            parameter `intensity` of the element.

        label:
            The name of the law, or the empty string for a law without one.
    """

    objective: _SiteObjective
    move: _Move
    sampler: _Sampler | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ObjectiveLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice state the moves change."""
        return (self.move.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'sampling',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
                draws=True,
            ),
        )

    def _check(self) -> None:
        """Raise an error for a bad move, sampler, or schedule.

        Raises:
            ValidationError:
                The kind of move is unknown, a function move has no callable function, or the kind of sampler or the
                schedule is unknown.
        """
        super()._check()
        self._check_move()
        self._check_sampler()

    def _check_move(self) -> None:
        """Raise an error for an unknown move, or a function move without a function."""
        if self.move.kind not in MoveKind:
            error_msg = f'Unknown move {self.move.kind!r}. Use one of {", ".join(MoveKind)}.'
            raise ValidationError(error_msg)
        if self.move.kind == 'function' and not callable(self.move.function):
            error_msg = f'A function move proposes values by a callable function, but got {self.move.function!r}.'
            raise ValidationError(error_msg)

    def _check_sampler(self) -> None:
        """Raise an error for an unknown kind of sampler or schedule."""
        if self.sampler is None:
            return
        if self.sampler.kind not in SamplerKind:
            error_msg = f'Unknown sampler {self.sampler.kind!r}. Use one of {", ".join(SamplerKind)}.'
            raise ValidationError(error_msg)
        if self.sampler.schedule not in SWEEPS:
            error_msg = f'Unknown Monte Carlo schedule {self.sampler.schedule!r}. Use one of {", ".join(SWEEPS)}.'
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class _LinearObjective:
    """The objective of a linear program, to make least or greatest.

    Its expression is linear in the variables of the program.
    The compiler builds it from an `ObjectiveLaw` whose value is linear in its targets, and `sense` is `'max'` or
    `'min'`.
    """

    expression: object
    sense: str = 'max'


@dataclass(frozen=True)
class _LinearProgramLaw(BaseLaw):
    """A law that sets algebraic states to the optimum of a linear program.

    A linear program maximizes or minimizes a linear objective under linear constraints. The law sets its variables,
    which are algebraic states, to the optimum at every time. The laws whose variables overlap, from any component, form
    one program: their variables unite, their constraints add, and at most one of them holds objectives. The objectives
    are solved in order, and each optimum is kept within a relative tolerance of `1e-9` while the next one is solved.

    Unlike `ConstraintLaw`, which fixes states by equations, it fixes them by an optimum under inequalities. Choose it
    when a quantity at each time is the best choice under constraints.

    It appears in many fields. Flux balance analysis finds the fluxes of a metabolic network, an economy dispatches
    power plants at least cost, and a planner allocates production under capacity limits.

    Args:
        variables:
            The algebraic states the program sets.

        constraints:
            Sage relations, `==`, `<=`, or `>=`, linear in the variables. A coefficient of a variable reads no state,
            and the other terms may read states, parameters, and the time. A relation in one variable is a bound of
            that variable.

        objectives:
            The objectives, solved in order, or nothing for any feasible point.

        active:
            A condition, or `None` for always. Where it is false the solve is skipped and the variables are zero.

        infeasible:
            `'raise'` to raise `InfeasibleError`, `'zero'` to set the variables and objective values to zero, or
            `'hold'` to keep the last values.

        duals:
            Whether to record the dual of every constraint of the law.

        label:
            The name of the law, or the empty string for a law without one.

    Raises:
        ValidationError:
            A constraint is not a relation, an objective has an unknown sense, or the policy is unknown, raised by
            `_check`.
    """

    variables: Sequence[Expression]
    constraints: Sequence[Expression]
    objectives: Sequence[_LinearObjective] = ()
    _: KW_ONLY
    active: Expression | None = None
    infeasible: str = 'raise'
    duals: bool = False
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ObjectiveLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the algebraic states the program sets."""
        return tuple(self.variables)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags('constraint', 'linear program', time=frozenset({'continuous', 'discrete', 'static'})),
        )

    def _check(self) -> None:
        """Raise an error for no variables, a bad constraint or objective, or a bad policy.

        Raises:
            ValidationError:
                The program has no variables, a constraint is not a relation, an objective has an unknown
                sense, or the policy is unknown.
        """
        super()._check()
        if not len(self.variables):
            error_msg = 'A linear program law sets at least one variable, but it has none.'
            raise ValidationError(error_msg)
        for constraint in self.constraints:
            if not isinstance(constraint, Expression) or constraint.operator() not in RELATIONS:
                error_msg = (
                    f'A constraint of a linear program is a Sage relation `==`, `<=`, or `>=`, not {constraint}.'
                )
                raise ValidationError(error_msg)
        for objective in self.objectives:
            if objective.sense not in SENSES:
                error_msg = f'Unknown sense {objective.sense!r} of an objective. Use one of {", ".join(SENSES)}.'
                raise ValidationError(error_msg)
        if self.infeasible not in INFEASIBLE_POLICIES:
            error_msg = (
                f'Unknown choice {self.infeasible!r} for constraints that cannot all hold. Use one of '
                f'{", ".join(INFEASIBLE_POLICIES)}.'
            )
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class _AlgebraicLaw(_BoundaryLaw):
    """A law that gives an algebraic state its value at every recorded frame.

    An algebraic state is a value that no rate moves and that equations fix at every moment, such as the current through
    a resistor that Ohm's law sets from the voltage. The compiler solves those equations and writes the solution as this
    law. No solver integrates the state, so the law only fills in its value at the frames a run records. It gives the
    currents of a circuit, the torque of a motor, and the flows of a network of pipes.

    Read more in the user guide, under Laws.

    Args:
        target:
            The symbol of the algebraic state.

        value:
            A symbolic expression or a `Call` that gives the value.

        label:
            The name of the law, or the empty string for a law without one.

    See Also:
        EquationBlocksLowering: Solves the equations that give algebraic states.
    """

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ConstraintLaw'


@dataclass(frozen=True)
class _RenewalLaw(BaseLaw):
    """A law that renews states after waiting times drawn anew at every renewal.

    The compiler runs it for a jump that waits on a clock, such as a walker that rests for a random time and then jumps.
    Every member of a group renews on its own clock. A renewal applies its reset to the states all at once, then draws
    the next waiting time from the states after the reset. Rate and noise laws move the states between renewals. It
    models the jumps of walkers, the failures and repairs of machines, and the firing of neurons.

    Read more in the user guide, under Laws.

    Args:
        waiting:
            The waiting time until the next renewal, usually a draw from a distribution with nonnegative support.

        reset:
            A mapping from state symbol to its new value, which may hold draws, or `None` to keep the states.

        label:
            The name of the renewal in the trajectory, or the empty string for the path of the element.

    See Also:
        JumpLaw: Changes states at random times.
    """

    waiting: object
    reset: Mapping[Expression, object] | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'JumpLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the states the renewal resets."""
        return tuple(self.reset or {})

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags('law', law_tags=LawTags('jump', 'renewal', time=frozenset({'continuous'})))

    def _get_value(self, inputs: object) -> object:
        """Return the new values of the states at given values of the symbols of the reset.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            values:
                The new value of every state the reset names.
        """
        return self._evaluate(dict(self.reset or {}), inputs)


@dataclass(frozen=True)
class _BilinearLaw(BaseLaw):
    """A law where members of two densities meet and change class.

    The engine turns a `RateLaw` whose whole rate is a `bilinear` form into this law, so encounters between two
    densities, such as the meeting of agents of two opinions, run as sparse sums over the pairs of classes instead of
    one expression per class. It changes the density of its target, and for a conserved form it also takes the matching
    loss from the first density. It moves opinions in a population, wealth between traders, and particles between energy
    levels.

    Read more in the user guide, under Extend the library.

    Args:
        target:
            The symbol of the density the law changes.

        first:
            The symbol of the first density.

        second:
            The symbol of the second density, or `None` for a linear redistribution of a conserved form.

        rate:
            The signed rate, a number or a parameter expression, or an array `r[h, k]` of them.

        outcomes:
            The array `B[h, k, i]` of the probabilities of the class in the target, or `None` for the class of the first
            density.

        conserved:
            Whether the law also takes the matching loss from the first density.

        label:
            The name of the law, or the empty string for a law without one.

    See Also:
        EncounterKernel: Runs the encounters of a bilinear law.
        RateLaw: The law a bilinear rate comes from.
    """

    target: Expression
    first: Expression
    second: Expression | None
    rate: object
    outcomes: object = None
    _: KW_ONLY
    conserved: bool = False
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'RateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the densities the encounter changes, the first density and the target."""
        return (self.first,) if self.target is self.first else (self.first, self.target)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'rate',
                'bilinear',
                time=frozenset({'continuous'}),
                space=frozenset({'lattice', 'phase space'}),
            ),
        )

    def _get_value(self, inputs: object) -> object:
        """Return the rate and the outcome table at given symbol values.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            values:
                The rate and the outcome table, or `None` for no table.
        """
        outcomes = None if self.outcomes is None else np.asarray(self.outcomes, dtype=object).tolist()
        return self._evaluate((np.asarray(self.rate, dtype=object).tolist(), outcomes), inputs)

    @staticmethod
    def _get_lowered(law: BaseLaw) -> BaseLaw:
        """Return the bilinear law of a rate of a bilinear form, or the law itself.

        Args:
            law:
                A law a component returns.

        Returns:
            law:
                The bilinear law of the form, with the target and the label of the rate law, or the law as it is.

        Raises:
            ValidationError:
                A rate holds a bilinear form next to other terms, or a conserved form changes a target other than its
                first density.
        """
        if not isinstance(law, RateLaw):
            return law
        forms = bilinears_in(law.value)
        if not forms:
            return law
        if not isinstance(law.value, Expression) or len(forms) > 1 or str(forms[0]) != str(law.value):
            error_msg = (
                f'The rate of {law.target} holds a bilinear form next to other terms. Give the form as the whole rate '
                'of its own rate law.'
            )
            raise ValidationError(error_msg)
        first, second, rate, outcomes, conserved = unpack_bilinear(forms[0])
        if conserved and str(first) != str(law.target):
            error_msg = (
                f'The conserved bilinear form of {first} changes {law.target}, but its loss leaves the first density. '
                'Target the first density.'
            )
            raise ValidationError(error_msg)
        target = first if str(first) == str(law.target) else law.target
        return _BilinearLaw(target, first, second, rate, outcomes, conserved=conserved, label=law.label)


@dataclass(frozen=True)
class _FluxLaw(BaseLaw):
    """A flux law the compiler reads from a conservation law of a field.

    A rate `-divergence(flux)` of a state of a finite-volume field becomes this law, which carries the flux of every
    dimension and the scheme of the field, so the finite-volume kernel computes the differences of the flux between
    cells.

    Args:
        target:
            The symbol of the conserved state.

        flux:
            The flux of every dimension.

        limiter:
            The slope limiter of the field.

        riemann:
            The numerical flux of the field.

        speed:
            The wave speed of the Rusanov flux, or `None`.

        label:
            The name of the rate law the flux comes from.
    """

    target: Target
    flux: Sequence[object]
    _: KW_ONLY
    limiter: str | None = 'minmod'
    riemann: str = 'rusanov'
    speed: object = None
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'RateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the conserved state."""
        return (self.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'rate',
                'flux',
                time=frozenset({'continuous'}),
                space=frozenset({'lattice', 'phase space', 'cell complex'}),
            ),
        )

    def _get_value(self, inputs: object) -> object:
        """Return the flux at given values of the symbols it reads.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            flux:
                The components of the flux.
        """
        return [self._evaluate(item, inputs) for item in self.flux]


FORMLESS_LAWS = (_BoundaryLaw, EventLaw, _BilinearLaw, _FluxLaw, _LinearProgramLaw, ObjectiveLaw)


@dataclass(frozen=True)
class _ArrayUpdateLaw(BaseLaw):
    """A law that replaces a whole array state by the output of a function.

    The compiler runs it for an `UpdateLaw` with `arrays=True`, whose value is a NumPy function of the whole array,
    such as `UpdateLaw(s.target.height, drop, arrays=True, stochastic=True)` with
    `def drop(values, *, random, **kwargs): ...`. At every step the function receives the state of every member as one
    array, shaped like the lattice or with one row per member of a group on the edges or hyperedges of a network. A
    state of several values per member has them on a last axis. The function also receives the keywords of every rule
    of an `UpdateLaw`: the parameters of the element, `time`, `space`, `degree`, which is `None`, and `random`, the
    generator when the law is stochastic and `None` otherwise. It topples a sandpile, flips the spins of a lattice, and
    moves the cells of a tissue.

    Read more in the user guide, under Laws.

    Args:
        target:
            The symbol of a lattice state, or the vector of the symbols of its components.

        function:
            The function `f(values, **kwargs)` of the array and the keywords of a rule.

        label:
            The name of the law, or the empty string for a law without one.

        score:
            The function `score(values, **kwargs)` of the array of a state on a `LatticeSpace` and the keywords of a
            rule, with `random` set to `None`, which returns one number per row, and which a run records at every
            frame as `<owner>.score`, or `None` for no record.

        stochastic:
            Whether the function draws numbers, so that it receives the random generator as `random`.

    See Also:
        UpdateLaw: Sets the new value of a state at every step.
    """

    target: Expression | FreeModuleElement
    function: Callable[..., object]
    _: KW_ONLY
    label: str = ''
    score: Callable[..., object] | None = None
    stochastic: bool = False

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice state the update changes, or the symbols of its components."""
        return tuple(self.target) if isinstance(self.target, FreeModuleElement) else (self.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'array',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
            ),
        )

    def _get_law_tags(self) -> LawTags:
        """Return the tags of this array update, a lattice alone with a score."""
        tags = super()._get_law_tags()
        return tags if self.score is None else replace(tags, space=frozenset({'lattice', 'phase space'}))

    def _check(self) -> None:
        """Raise an error for a function that cannot be called."""
        super()._check()
        if not callable(self.function):
            error_msg = f'The function of an array update must be callable, but it is {self.function!r}.'
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class _RelaxationLaw(BaseLaw):
    """A law that drives a lattice once per step and relaxes it until it is stable.

    The compiler runs it for an `UpdateLaw` whose value calls `relax`, such as a sandpile that gets one grain per step
    and then topples until no site holds four grains. The drive laws run once per step, then the relaxing rules run
    again and again until `stable` holds, which makes one cascade. Each cascade that changes the lattice is recorded as
    an event with its size, its duration, and its area. It models avalanches of sand, earthquakes along a fault, and
    forest fires.

    Read more in the user guide, under Laws.

    Args:
        drive:
            The laws applied once per step, local rules or drives.

        relax:
            The laws applied in turn until the lattice is stable.

        stable:
            A function of the arrays of the targets of the laws that relax the lattice, in lattice shape,
            that returns whether the lattice is stable.

        max_iterations:
            The largest number of iterations in one step.

        activity:
            A function of the arrays of the targets that returns a boolean array of the active sites of an iteration,
            or `None` to count the sites that change.

        label:
            The name of the cascade events, or the empty string for the path of the element.

    See Also:
        CascadeKernel: Runs the cascades of a lattice.
    """

    drive: Sequence[BaseLaw]
    relax: Sequence[BaseLaw]
    stable: Callable[..., bool]
    max_iterations: int = 100000
    activity: Callable[..., object] | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice states the laws that relax the lattice update, each once."""
        return tuple(dict.fromkeys(target for law in self.relax for target in law._get_targets()))

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'relaxation',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
            ),
        )

    def _check(self) -> None:
        """Check every drive law and every law that relaxes the lattice."""
        super()._check()
        for law in (*self.drive, *self.relax):
            law._check()


KERNEL_FREE_LAWS = (
    _BilinearLaw,
    _LocalRuleLaw,
    _ArrayUpdateLaw,
    _RelaxationLaw,
    _SampleLaw,
    _FluxLaw,
    _LinearProgramLaw,
    ObjectiveLaw,
)
LATTICE_LAWS = (_LocalRuleLaw, _ArrayUpdateLaw, _RelaxationLaw, _SampleLaw)
