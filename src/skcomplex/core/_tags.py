"""Define the tags that say what each object of the library is and needs."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from sage.all__sagemath_symbolics import CC, NN, ZZ
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from .enums import (
    DataKind,
    DomainKind,
    DomainTag,
    FormKind,
    LawTag,
    NoiseKind,
    OrderKind,
    RandomnessTag,
    SpaceTag,
    StructureTag,
    TimeTag,
)
from .errors import TagError, ValidationError
from .types import PowerSeries, Subshift

KINDS = (
    'element',
    'interaction',
    'space',
    'system',
    'law',
    'solver',
    'backend',
    'analysis',
    'experiment',
)
STOCHASTIC_LAWS = frozenset({'noise', 'jump'})
DIFFERENTIABLE_LAWS = frozenset({'rate', 'update', 'constraint'})
RUNNER_FIELDS = ('time', 'space', 'law_forms', 'noise', 'orders')
TAGS_ATTRIBUTE = '_tags'
BOOLEAN_LABELS = (frozenset({0, 1}), frozenset({False, True}))


def _get_name(side: object) -> str:
    """Return how an error names one side of a check, such as `RungeKuttaSolver`.

    A solver with several methods is named with its method.
    """
    if isinstance(side, Tags):
        return f'the {side.kind} tags'
    label = getattr(side, 'label', None)
    name = getattr(side, '__name__', None) or type(side).__name__
    if getattr(type(side), '_methods', None):
        name = f'{name}(method={getattr(side, "method", None)!r})'
    return f'{name} {label!r}' if isinstance(label, str) else name


def _join(values: frozenset[str] | set[str]) -> str:
    """Return values sorted and joined by commas, or `none`."""
    return ', '.join(sorted(map(str, values))) or 'none'


def get_domain_kind(domain: object, period: object = None) -> DomainKind:
    """Return the kind of value a Sage set holds, with an angle for a periodic value.

    The kind is the domain tag of a state, such as `'integer'` for `ZZ` or `'categorical'` for
    `FiniteEnumeratedSet(['S', 'I'])`. A subshift or a power series has the kind of its alphabet, a finite set of
    `0` and `1` or of booleans is boolean, a finite set of numbers is integer, and every other set is real.

    Read more in the user guide, under Elements.

    Args:
        domain:
            The Sage set of the values, a `Subshift`, or a `PowerSeries`.

        period:
            The period the values wrap around, or `None`.

    Returns:
        kind:
            The kind of value.

    See Also:
        SystemTags: Holds the domain tags of a system.

    Examples:
        >>> from sage.all__sagemath_symbolics import ZZ
        >>> from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
        >>> from skcomplex.core import get_domain_kind
        >>> str(get_domain_kind(ZZ)), str(get_domain_kind(FiniteEnumeratedSet(['S', 'I'])))
        ('integer', 'categorical')
    """
    if period is not None:
        return DomainKind.ANGLE
    if isinstance(domain, Subshift | PowerSeries):
        domain = domain.alphabet
    if domain is CC:
        return DomainKind.COMPLEX
    if isinstance(domain, FiniteEnumeratedSet):
        if frozenset(domain) in BOOLEAN_LABELS:
            return DomainKind.BOOLEAN
        numbers = all(isinstance(item, int | float) or getattr(item, 'is_numeric', lambda: False)() for item in domain)
        return DomainKind.INTEGER if numbers else DomainKind.CATEGORICAL
    if domain is ZZ or domain is NN:
        return DomainKind.INTEGER
    return DomainKind.REAL


def get_tags(tagged: object) -> Tags:
    """Return the tags of a component, a law, a runner, an analysis, or an experiment.

    An object with a `get_tags` method gives its own tags, and an analysis or an experiment gives the tags it carries.
    Tags are returned as they are.

    Read more in the user guide, under Check.

    Args:
        tagged:
            The object, the law class, or the function.

    Returns:
        tags:
            Its tags.

    Raises:
        ValidationError:
            The object carries no tags.

    See Also:
        check_compatible: Compares the tags of two objects.

    Examples:
        >>> from skcomplex.core import get_tags
        >>> from skcomplex.core.engine.solvers import GillespieSolver
        >>> get_tags(GillespieSolver()).kind
        'solver'
    """
    if isinstance(tagged, Tags):
        return tagged
    read = getattr(tagged, 'get_tags', None)
    if callable(read):
        tags = read()
        if isinstance(tags, Tags):
            return tags
    carried = vars(tagged).get(TAGS_ATTRIBUTE) if hasattr(tagged, '__dict__') else None
    if isinstance(carried, Tags):
        return carried
    error_msg = f'{_get_name(tagged)} carries no tags. Pass a component, a solver, a backend, or an analysis.'
    raise ValidationError(error_msg)


def carry_tags[FunctionT: Callable[..., object]](tags: Tags) -> Callable[[FunctionT], FunctionT]:
    """Return a decorator that gives a function the tags `get_tags` reads.

    Analyses and experiments are functions, so they carry their tags this way, as scikit-learn functions carry their
    parameter constraints.

    Read more in the user guide, under Analyse.

    Args:
        tags:
            The tags of the function.

    Returns:
        decorator:
            The decorator, which returns the function itself.

    See Also:
        get_tags: Reads the tags a function carries.

    Examples:
        >>> from skcomplex.core import AnalysisTags, Tags, carry_tags, get_tags
        >>> @carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series')))
        ... def mean(source):
        ...     return sum(source) / len(source)
        >>> get_tags(mean).analysis_tags.data
        'series'
    """

    def decorate(function: FunctionT) -> FunctionT:
        """Attach the tags to the function."""
        vars(function)[TAGS_ATTRIBUTE] = tags
        return function

    return decorate


@dataclass(frozen=True)
class SystemTags:
    """A set of tags of what a component or a system holds.

    The components are elements, interactions, spaces, and times, and their tags are known from their declarations,
    before they are prepared, and a prepared system adds what its laws learned. An empty set means any value, and
    `None` means the declarations do not show it. A rate law on a lattice, the noise of a market, and the jumps of a
    chemical reaction are all named here.

    Read more in the user guide, under Systems.

    Args:
        time:
            The times among `'continuous'`, `'discrete'`, and `'static'`.

        domains:
            The domains of the states, such as `'real'` or `'integer'`.

        space:
            The spaces, such as `'none'`, `'lattice'`, or `'network'`.

        laws:
            The kinds of the laws among the seven law kinds, or `None` when unknown.

        law_forms:
            The forms of the laws, such as `'map'`, `'lattice'`, `'agent'`, or `'sampling'` for laws of the update
            kind, or `None` when unknown.

        noise:
            The structures of the noise, such as `'diagonal'` or `'fractional'`.

        orders:
            The orders of the time derivatives, `'integer'` or `'fractional'`.

        form:
            The form of the problem the laws make, such as `'ordinary differential equations'`, or `None` before the
            system is compiled.

        randomness:
            `'deterministic'`, `'stochastic'`, or `None` when unknown.

        structure:
            How the structure changes, such as `'changing topology'`.

        reparameterized:
            Whether every random draw is a function of a uniform or normal number of the step.

    See Also:
        Tags: Holds these tags as `system_tags`.

    Examples:
        >>> from skcomplex.core import SystemTags
        >>> SystemTags(laws=frozenset({'rate'})).differentiable
        True
    """

    time: frozenset[str] = frozenset()
    domains: frozenset[str] = frozenset()
    space: frozenset[str] = frozenset()
    laws: frozenset[str] | None = frozenset()
    law_forms: frozenset[str] | None = frozenset()
    noise: frozenset[str] = frozenset()
    orders: frozenset[str] = frozenset()
    form: str | None = None
    randomness: str | None = 'deterministic'
    structure: frozenset[str] = frozenset()
    reparameterized: bool = False

    @staticmethod
    def _check_values(owner: str, name: str, values: frozenset[str], known: type[StrEnum]) -> None:
        """Raise an error for a value of a field that is not in its enumeration."""
        unknown = sorted(set(values) - set(known))
        if unknown:
            accepted = ', '.join(repr(str(item)) for item in known)
            error_msg = f'The {name} tag {unknown[0]!r} of {owner} is unknown. Use one of {accepted}.'
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a tag that is none of the values of its field.

        Raises:
            ValidationError:
                A tag is unknown, named in the message with the values of its field.
        """
        self._check_values('SystemTags', 'time', self.time, TimeTag)
        self._check_values('SystemTags', 'domains', self.domains, DomainTag)
        self._check_values('SystemTags', 'space', self.space, SpaceTag)
        self._check_values('SystemTags', 'laws', self.laws or frozenset(), LawTag)
        self._check_values('SystemTags', 'noise', self.noise, NoiseKind)
        self._check_values('SystemTags', 'orders', self.orders, OrderKind)
        randomness = frozenset() if self.randomness is None else frozenset({self.randomness})
        self._check_values('SystemTags', 'randomness', randomness, RandomnessTag)
        self._check_values('SystemTags', 'structure', self.structure, StructureTag)

    @property
    def differentiable(self) -> bool:
        """Whether runs can be differentiated in the parameters.

        It holds for rate, update, and constraint laws, which the JAX backend lowers to pure functions, when they are
        deterministic or their draws are reparameterized.
        """
        drawn = self.randomness == 'stochastic' and self.reparameterized
        laws = self.laws is not None and bool(self.laws) and self.laws <= DIFFERENTIABLE_LAWS
        return (self.randomness == 'deterministic' or drawn) and laws


@dataclass(frozen=True)
class LawTags:
    """A set of tags of a law, its kind, its form, and the times and spaces it runs in.

    The kind is one of the seven law kinds. The form tells laws of one kind apart where solvers differ, such as the
    `'map'`, `'lattice'`, `'agent'`, and `'sampling'` forms of update laws. A growth rate, the next state of a cell, and
    a move of a Monte Carlo sweep each have tags of their own.

    Read more in the user guide, under Laws.

    Args:
        kind:
            The kind, such as `'rate'`.

        form:
            The form, such as `'map'`.

        time:
            The times the law runs in, or empty for any.

        space:
            The spaces the law runs in, or empty for any.

        sites:
            Whether the law also runs on any other space with sites.

        draws:
            Whether the law draws random numbers whatever its kind.

    See Also:
        Tags: Holds these tags as `law_tags`.

    Examples:
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> UpdateLaw.get_tags().law_tags.form
        'map'
    """

    kind: str
    form: str
    time: frozenset[str] = frozenset()
    space: frozenset[str] = frozenset()
    sites: bool = False
    draws: bool = False


@dataclass(frozen=True)
class SolverTags:
    """A set of tags of what a solver runs and how it steps.

    A solver solves problems of one form, and of the other forms it lists, and runs the times, spaces, law forms, noise,
    and orders it lists, where an empty set runs any. It also says how it steps. A solver of maps, of lattices, and of
    agents thus tell apart a predator and prey map, the Game of Life, and a flock.

    Read more in the user guide, under Solvers.

    Args:
        form:
            The form of the problems it solves.

        other_forms:
            The other forms it also solves.

        time:
            The times it runs, or empty for any.

        space:
            The spaces it runs, with `'none'` for a system with no space, or empty for any.

        law_forms:
            The forms of the laws it runs, or empty for any.

        noise:
            The structures of noise it runs, or empty for any.

        orders:
            The orders of the derivatives it runs, or empty for any.

        stepwise:
            Whether it advances in whole steps.

        implicit:
            Whether it treats diffusion implicitly, so explicit stability limits do not apply.

        renewing:
            Whether it fires renewal laws.

        reads_inputs:
            Whether it reads the inputs of other partitions.

        draws:
            Whether it draws random numbers whatever laws it solves.

    See Also:
        Tags: Holds these tags as `solver_tags`.

    Examples:
        >>> from skcomplex.core.engine.solvers import GillespieSolver
        >>> sorted(GillespieSolver().get_tags().solver_tags.law_forms)
        ['boundary', 'jump']
    """

    form: str
    other_forms: frozenset[str] = frozenset()
    time: frozenset[str] = frozenset()
    space: frozenset[str] = frozenset()
    law_forms: frozenset[str] = frozenset()
    noise: frozenset[str] = frozenset()
    orders: frozenset[str] = frozenset()
    stepwise: bool = False
    implicit: bool = False
    renewing: bool = False
    reads_inputs: bool = False
    draws: bool = False


@dataclass(frozen=True)
class BackendTags:
    """A set of tags of what a backend writes functions of and what it can do.

    It runs the times, spaces, law forms, noise, and orders it lists, where an empty set runs any. A backend that
    differentiates its runs, searches neighbour sets, or compiles fused loops says so. The same backend runs a herd, a
    lattice of spins, and a market.

    Read more in the user guide, under Backends.

    Args:
        time:
            The times it runs, or empty for any.

        space:
            The spaces it runs, with `'none'` for a system with no space, or empty for any.

        law_forms:
            The forms of the laws it runs, or empty for any.

        noise:
            The structures of noise it runs, or empty for any.

        orders:
            The orders of the derivatives it runs, or empty for any.

        differentiable:
            Whether its runs have gradients in the parameters.

        neighbor_sets:
            Whether it searches the hyperedges of current neighbours.

        compiled:
            Whether it compiles its loops to machine code.

    See Also:
        Tags: Holds these tags as `backend_tags`.

    Examples:
        >>> from skcomplex.core.engine.backends import JaxBackend
        >>> JaxBackend().get_tags().backend_tags.differentiable
        True
    """

    time: frozenset[str] = frozenset()
    space: frozenset[str] = frozenset()
    law_forms: frozenset[str] = frozenset()
    noise: frozenset[str] = frozenset()
    orders: frozenset[str] = frozenset()
    differentiable: bool = False
    neighbor_sets: bool = False
    compiled: bool = False


@dataclass(frozen=True)
class AnalysisTags:
    """A set of tags of what an analysis reads and needs of the system behind its data.

    It names the kind of data the analysis reads, the kind of data each of its kinds reads where it differs, and the
    times, spaces, and randomness the system needs, where an empty set or `None` needs nothing. It keeps a stability
    analysis off a random epidemic and a network measure off a system with no network.

    Read more in the user guide, under Analyse.

    Args:
        data:
            The kind of data, such as `'series'`.

        kinds:
            The kind of data of every kind of the analysis that reads another, such as `{'largest': 'series'}`.

        time:
            The times of which the system needs one.

        space:
            The spaces of which the system needs one.

        randomness:
            The randomness the system needs, or `None` for either.

    See Also:
        Tags: Holds these tags as `analysis_tags`.

    Examples:
        >>> from skcomplex.core import AnalysisTags
        >>> AnalysisTags('system', kinds={'largest': 'series'}).get_data('largest')
        'series'
    """

    data: str
    kinds: Mapping[str, str] = field(default_factory=dict)
    time: frozenset[str] = frozenset()
    space: frozenset[str] = frozenset()
    randomness: str | None = None

    def _check(self) -> None:
        """Raise an error for a data kind or a tag that is none of the values of its field.

        Raises:
            ValidationError:
                The data kind or a tag is unknown, named in the message with the values of its field.
        """
        SystemTags._check_values('AnalysisTags', 'data', frozenset({self.data, *self.kinds.values()}), DataKind)
        SystemTags._check_values('AnalysisTags', 'time', self.time, TimeTag)
        SystemTags._check_values('AnalysisTags', 'space', self.space, SpaceTag)
        randomness = frozenset() if self.randomness is None else frozenset({self.randomness})
        SystemTags._check_values('AnalysisTags', 'randomness', randomness, RandomnessTag)

    def get_data(self, kind: str | None = None) -> str:
        """Return the kind of data one kind of the analysis reads.

        Args:
            kind:
                The kind of the analysis, or `None`.

        Returns:
            data:
                The kind of data.
        """
        return self.kinds.get(kind, self.data) if kind is not None else self.data


@dataclass(frozen=True)
class ExperimentTags:
    """A set of tags of what an experiment needs of the system it runs.

    An ensemble of repeated runs needs a stochastic system, and a variational calibration a differentiable one, where
    `None` and `False` need nothing. It keeps replicates of a pendulum from repeating one run.

    Read more in the user guide, under Run experiments.

    Args:
        randomness:
            The randomness the system needs, or `None` for either.

        differentiable:
            Whether the system must be differentiable.

    See Also:
        Tags: Holds these tags as `experiment_tags`.

    Examples:
        >>> from skcomplex.core import ExperimentTags
        >>> ExperimentTags(randomness='stochastic').differentiable
        False
    """

    randomness: str | None = None
    differentiable: bool = False


@dataclass(frozen=True)
class Tags:
    """A set of tags that say what an object of the library is, holds, runs, or needs.

    The kind says what the object is, and the field of the tags of that kind holds the rest, while the fields of the
    other kinds are `None`. Components and systems fill `system_tags`, laws `law_tags`, solvers `solver_tags`, backends
    `backend_tags`, analyses `analysis_tags`, and experiments `experiment_tags`. `get_tags` reads them, and
    `check_compatible` compares a consumer, such as a solver, with a provider, such as a system. They match an
    epidemic, a market, or a magnet with the solvers, analyses, and experiments that fit it.

    Read more in the user guide, under Solvers.

    Args:
        kind:
            The kind of the object, one of `'element'`, `'interaction'`, `'space'`, `'system'`, `'law'`, `'solver'`,
            `'backend'`, `'analysis'`, and `'experiment'`, or `None` for an object with no tags.

        system_tags:
            What a component or a system holds.

        law_tags:
            What a law is and runs in.

        solver_tags:
            What a solver runs.

        backend_tags:
            What a backend runs and can do.

        analysis_tags:
            What an analysis reads and needs.

        experiment_tags:
            What an experiment needs.

    See Also:
        check_compatible: Raises an error for a consumer that does not fit a provider.

    Examples:
        >>> from skcomplex.core.engine.solvers import IterationSolver
        >>> tags = IterationSolver().get_tags()
        >>> tags.kind, tags.solver_tags.form, tags.system_tags is None
        ('solver', 'discrete map', True)
    """

    kind: str | None = None
    system_tags: SystemTags | None = None
    law_tags: LawTags | None = None
    solver_tags: SolverTags | None = None
    backend_tags: BackendTags | None = None
    analysis_tags: AnalysisTags | None = None
    experiment_tags: ExperimentTags | None = None

    def _check(self) -> None:
        """Raise an error for an unknown kind or an unknown value of a field.

        Raises:
            ValidationError:
                The kind or a value of a field is unknown, named in the message.
        """
        if self.kind is not None and self.kind not in KINDS:
            error_msg = f'The kind {self.kind!r} of Tags is unknown. Use one of {", ".join(map(repr, KINDS))}.'
            raise ValidationError(error_msg)
        for held in (self.system_tags, self.analysis_tags):
            if held is not None:
                held._check()


def _get_runner_missing(runner: SolverTags | BackendTags, system: SystemTags) -> dict[str, frozenset[str]]:
    """Return the tags of a system that a solver or a backend does not run, by field.

    The system needs one of its times, and every one of its spaces, law forms, noise structures, and orders. A field of
    the runner that is empty runs any value, and a field of the system that is `None` is unknown and not checked. A
    solver also needs the form of the system among its forms, once the system is compiled.
    """
    found: dict[str, frozenset[str]] = {}
    if runner.time and system.time and not runner.time & system.time:
        found['time'] = system.time
    needed = {
        'space': system.space,
        'law_forms': system.law_forms or frozenset(),
        'noise': system.noise,
        'orders': system.orders,
    }
    for name, values in needed.items():
        supported: frozenset[str] = getattr(runner, name)
        if supported and values - supported:
            found[name] = values - supported
    if isinstance(runner, SolverTags) and system.form is not None:
        forms = {runner.form, *runner.other_forms}
        if system.form not in forms and FormKind.COUPLED not in (system.form, runner.form):
            found['form'] = frozenset({system.form})
    return found


def _get_needs_missing(
    needs: AnalysisTags | ExperimentTags,
    system: SystemTags,
) -> dict[str, frozenset[str]]:
    """Return the tags of a system that miss what an analysis or experiment needs.

    They come by field.

    The system needs one of the needed times and one of the needed spaces, the needed randomness, and to be
    differentiable when that is needed. A field of the system that is empty or `None` is unknown and not checked.
    """
    found: dict[str, frozenset[str]] = {}
    if isinstance(needs, AnalysisTags):
        for name, wanted, values in (('time', needs.time, system.time), ('space', needs.space, system.space)):
            if wanted and values and not wanted & values:
                found[name] = values
    if needs.randomness is not None and system.randomness is not None and system.randomness != needs.randomness:
        found['randomness'] = frozenset({system.randomness})
    if isinstance(needs, ExperimentTags) and needs.differentiable and not system.differentiable:
        found['differentiable'] = frozenset({'false'})
    return found


def _get_join_missing(first: SystemTags, second: SystemTags) -> dict[str, frozenset[str]]:
    """Return the times and spaces of two components that share no value, by field."""
    found: dict[str, frozenset[str]] = {}
    for name in ('time', 'space'):
        one, other = getattr(first, name), getattr(second, name)
        if one and other and not one & other:
            found[name] = other
    return found


def _get_wanted(tags: Tags, name: str) -> frozenset[str]:
    """Return the values of a field that a consumer runs or needs, for messages."""
    held = tags.solver_tags or tags.backend_tags or tags.analysis_tags or tags.experiment_tags or tags.system_tags
    if name == 'form' and tags.solver_tags is not None:
        return frozenset({tags.solver_tags.form, *tags.solver_tags.other_forms})
    if name == 'differentiable':
        return frozenset({'true'})
    value = getattr(held, name, None)
    if value is None:
        return frozenset()
    return frozenset({value}) if isinstance(value, str) else frozenset(value)


def check_compatible(consumer: object, provider: object) -> None:
    """Raise an error when a consumer does not fit what a provider is.

    A consumer is a solver, a backend, an analysis, an experiment, or a component joined with another, and a provider
    is a system or a component. A solver and a backend must run the times, spaces, law forms, noise, orders, and form of
    the system. An analysis and an experiment must find the times, spaces, randomness, and differentiability they need.
    Two components of one system must share a time and a space. A field the provider does not know is not checked.

    Read more in the user guide, under Solvers.

    Args:
        consumer:
            The solver, the backend, the analysis, the experiment, or the component, or its tags.

        provider:
            The system or the component, or its tags.

    Raises:
        TagError:
            The consumer does not fit the provider. The message names both, the field, the values of the provider, and
            the values that fit.

    See Also:
        get_tags: Reads the tags of each side.

    Examples:
        >>> from skcomplex.core import SystemTags, Tags, check_compatible
        >>> from skcomplex.core.engine.solvers import IterationSolver
        >>> check_compatible(IterationSolver(), Tags('system', system_tags=SystemTags(law_forms=frozenset({'map'}))))
    """
    wanted, given = get_tags(consumer), get_tags(provider)
    system = given.system_tags
    if system is None:
        return
    runner = wanted.solver_tags or wanted.backend_tags
    needs = wanted.analysis_tags or wanted.experiment_tags
    if runner is not None:
        missing = _get_runner_missing(runner, system)
    elif needs is not None:
        missing = _get_needs_missing(needs, system)
    elif wanted.system_tags is not None:
        missing = _get_join_missing(wanted.system_tags, system)
    else:
        missing = {}
    if not missing:
        return
    name, values = next(iter(missing.items()))
    words = name.replace('_', ' ')
    fits = _get_wanted(wanted, name)
    if wanted.system_tags is not None and runner is None and needs is None:
        error_msg = (
            f'{_get_name(consumer)} and {_get_name(provider)} disagree on the {words}: {_get_name(consumer)} has '
            f'{_join(fits)} and {_get_name(provider)} has {_join(values)}. Give the system a {words} that joins them, '
            f'or bind components of one {words}.'
        )
        raise TagError(error_msg)
    error_msg = (
        f'The {wanted.kind} {_get_name(consumer)} does not fit the {words} {_join(values)} of '
        f'{_get_name(provider)}, since it takes the {words} {_join(fits) if fits else "of no system"}.'
    )
    raise TagError(error_msg)
