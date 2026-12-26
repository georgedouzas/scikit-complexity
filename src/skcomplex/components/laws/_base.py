"""Define the abstract base of every law."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import functools
import inspect
import numbers
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields
from types import SimpleNamespace
from typing import Any

import numpy as np
from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement
from sage.structure.element import Matrix

from ..._tags import STOCHASTIC_LAWS, LawTags, SystemTags, Tags
from ...enums import TopologyKind
from ...errors import ValidationError
from ...types import Call

HYPEREDGE_KINDS = frozenset({'add-node', 'add-hyperedge'})
ENDS = ('source', 'target')
DIRECTIONS = ('out', 'in', 'both')
MIN_HYPEREDGE = 2
NAMES = {
    'RateTerm': 'DynamicLaw rate',
    'NoiseTerm': 'DynamicLaw noise',
    'UpdateTerm': 'DynamicLaw update',
    'JumpTerm': 'DynamicLaw jump',
    'EventTerm': 'DynamicLaw event',
    'ConstraintTerm': 'StaticLaw constraint',
    'ObjectiveTerm': 'StaticLaw objective',
    'GeneratorTerm': 'DynamicLaw operator rate',
    'DissipatorTerm': 'DynamicLaw collapse jump',
}
REQUEST_PARAMS: dict[str, object] = {
    'edges': 1,
    'toward': None,
    'keep': 'source',
    'layer': None,
    'values': (),
    'hyperedge': None,
    'independent': False,
    'direction': 'out',
    'candidates': 1,
    'score': None,
    'one': False,
    'inherit': 1.0,
    'parent': 0.0,
    'further': 0,
    'closing': 1.0,
    'mark': None,
    'paths': False,
}


@dataclass(frozen=True)
class BaseTerm(ABC):
    """An abstract law, one equation or rule that changes the values of elements.

    A law says how a value changes, such as `RateTerm(s.ball.x.diff(s.t, 2), -s.g)` inside the interaction of a falling
    ball, which gives the height `x` the acceleration `-g`. It is a frozen value, equal to any law of its class with the
    same fields, and it is not added to a system on its own. An interaction returns its laws in `laws_` when it is
    prepared, and the compiler checks them and turns them into a problem that a solver runs. A subclass says which
    values it changes, whether it needs continuous or discrete time, and its value at given values of the symbols it
    reads. Its subclasses give the spread of an epidemic, the next generation of a cellular automaton, a chemical
    reaction one molecule at a time, and the currents of a circuit.

    Read more in the user guide, under Laws.

    See Also:
        RateTerm: Adds a rate to a derivative of a value.
        UpdateTerm: Gives the next value after one step of discrete time.
        Interaction: Returns the laws of the elements its roles bind.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws.terms import BaseTerm, RateTerm
        >>> n, r = var('n r')
        >>> isinstance(RateTerm(n, r * n), BaseTerm), RateTerm(n, r * n) == RateTerm(n, r * n)
        (True, True)
    """

    def _check(self) -> None:
        """Raise an error for a field the law cannot take.

        The compiler calls it before it reads the law. The law checks every `Call` it holds as a field, and a child
        chains with `super()._check()` and then checks its own fields.

        Raises:
            ValidationError:
                A call of the law is relative and has arguments too.
        """
        for value in self._get_fields().values():
            if isinstance(value, Call):
                value._check()

    @abstractmethod
    def _get_targets(self) -> tuple[object, ...]:
        """Return the states the law changes."""

    @classmethod
    @abstractmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the laws of the class, their kind, form, times, and spaces.

        A subclass declares them here, as strings, such as `Tags('law', law_tags=LawTags('rate', 'rate'))`.
        """

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the term in messages, by the law and field users write."""
        return next((NAMES[klass.__name__] for klass in cls.__mro__ if klass.__name__ in NAMES), cls.__name__)

    def _get_law_tags(self) -> LawTags:
        """Return the law tags of this law, which its fields may narrow."""
        tags = self._get_tags().law_tags
        if tags is None:
            error_msg = f'{type(self).__name__} gives no law tags. Return them from `_get_tags`.'
            raise ValidationError(error_msg)
        return tags

    @staticmethod
    def _get_tags_of_laws(classes: Sequence[type[BaseTerm]] | None) -> SystemTags:
        """Return the system tags of laws of some classes.

        The tags are their kinds, their forms, the times they all run in, and their randomness. The laws are stochastic
        when one of them has a kind that draws, such as noise or jumps, or its tags or its class declare that it draws.

        Args:
            classes:
                The law classes, or `None` when they are unknown.

        Returns:
            tags:
                The kinds, forms, and randomness of the laws, `None` for unknown classes, and the times they share.
        """
        if classes is None:
            return SystemTags(laws=None, law_forms=None, randomness=None)
        tags = [law_tags for law in classes if (law_tags := law.get_tags().law_tags) is not None]
        laws = frozenset(item.kind for item in tags)
        known = [item.time for item in tags if item.time]
        common = functools.reduce(frozenset.intersection, known) if known else frozenset()
        drawn = laws & STOCHASTIC_LAWS or any(item.draws for item in tags)
        return SystemTags(
            time=common,
            laws=laws,
            law_forms=frozenset(item.form for item in tags),
            randomness='stochastic' if drawn else 'deterministic',
        )

    @classmethod
    def get_tags(cls) -> Tags:
        """Return the tags of the laws of the class, known before any law exists.

        Returns:
            tags:
                The tags, whose `law_tags` hold the kind, the form, and the times and spaces the laws run in, where an
                empty set accepts any. A law whose fields narrow them, such as an `UpdateTerm` of a whole array, gives
                the widest it can run in.

        Examples:
            >>> from skcomplex.components.laws.terms import UpdateTerm
            >>> tags = UpdateTerm.get_tags().law_tags
            >>> tags.kind, tags.form, sorted(tags.time)
            ('update', 'map', ['discrete'])
        """
        return cls._get_tags()

    def _get_value(self, inputs: object) -> object:
        """Return the values of the arguments of the law at given symbol values.

        The values are those of the symbols the law reads. A law with a value of its own, such as the rate of a
        `RateTerm`, overrides this hook.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            values:
                The values of the arguments of the law.
        """
        return self._evaluate(self._get_values(), inputs)

    def _get_fields(self) -> dict[str, Any]:
        """Return the value of every field of the law by name, shared, not copied."""
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    @functools.cache
    def _get_argument_names(cls) -> tuple[str, ...]:
        """Return the names of the arguments of the constructor besides the label.

        They are in order, and read once per class.

        Compiling reads the values of every law many times, so the signature of a class is parsed once.
        """
        return tuple(name for name in inspect.signature(cls).parameters if name != 'label')

    def _get_values(self, include: Collection[str] | None = None, exclude: Collection[str] = ()) -> list[object]:
        """Return the values of the arguments of the law besides its label.

        They are flattened in the order of its constructor. A call gives its arguments, a mapping its keys and values in
        pairs, and a vector, a list, or a tuple its items, at any depth. Every other value is returned as it is.

        Args:
            include:
                The names of the arguments to read, or `None` for every argument.

            exclude:
                The names of the arguments to leave out.

        Returns:
            values:
                The flattened values.
        """
        names = [
            name
            for name in type(self)._get_argument_names()
            if (include is None or name in include) and name not in exclude
        ]
        stack: list[object] = [getattr(self, name) for name in reversed(names)]
        found: list[object] = []
        while stack:
            value = stack.pop()
            if isinstance(value, Mapping):
                stack += reversed([item for pair in value.items() for item in pair])
            elif isinstance(value, FreeModuleElement | list | tuple):
                stack += reversed(list(value))
            elif isinstance(value, Call):
                stack += reversed(value.arguments or ())
            else:
                found.append(value)
        return found

    @staticmethod
    def _is_function(value: object) -> bool:
        """Check whether a law value is a function or a call, not a symbolic expression.

        A symbolic expression is also callable.
        """
        return isinstance(value, Call) or (
            callable(value) and not isinstance(value, Expression | FreeModuleElement | Matrix | numbers.Number)
        )

    def _evaluate(self, value: object, inputs: object) -> object:
        """Return a value with every symbol substituted by its input.

        It is a number when nothing symbolic is left.
        """
        values = inputs if isinstance(inputs, Mapping) else {}
        if isinstance(value, tuple | list):
            return type(value)(self._evaluate(item, values) for item in value)
        if isinstance(value, Mapping):
            return {key: self._evaluate(item, values) for key, item in value.items()}
        if not isinstance(value, Expression):
            return value
        result = value.subs(**values)
        return float(result) if not result.variables() and result.is_real() else result

    def _check_array(self, name: str) -> None:
        """Raise an error for an argument that is a NumPy array.

        NumPy builds one from a scalar times a vector.
        """
        if isinstance(getattr(self, name), np.ndarray):
            error_msg = (
                f'The {name} of {self._get_name()} is a NumPy array, which NumPy builds when a NumPy scalar '
                'multiplies a symbolic vector. Convert the NumPy scalar with `float(...)` first.'
            )
            raise ValidationError(error_msg)

    def _check_matrix(self, name: str) -> None:
        """Raise an error for an argument that is not a nonempty matrix.

        A matrix is a sequence of rows of equal length.
        """
        matrix = getattr(self, name)
        rows = [list(row) for row in matrix] if isinstance(matrix, list | tuple | np.ndarray) else []
        widths = {len(row) for row in rows}
        if not rows or len(widths) != 1 or 0 in widths:
            error_msg = (
                f'The {name} of {self._get_name()} must be a nonempty sequence of rows of equal length, but got '
                f'{matrix!r}.'
            )
            raise ValidationError(error_msg)

    def _get_reads(self) -> frozenset[Expression]:
        """Return the symbols the law reads, those of its expressions at any depth."""
        return frozenset(
            item for value in self._get_values() if isinstance(value, Expression) for item in value.variables()
        )

    def _check_request(self, kind: object, params: object, owner: str, name: str) -> None:
        """Raise an error for a bad kind, setting, or value of a topology request.

        Args:
            kind:
                The kind of the request, such as `'rewire'`.

            params:
                The mapping of the settings of the request, or `None`.

            owner:
                The law in messages, such as `"The update law 'growth'"`.

            name:
                The name of the mapping of the settings in messages.

        Raises:
            ValidationError:
                The kind or a setting is unknown, the kept end or the direction is unknown, the mark is not a name, the
                number of edges is negative or not whole, a hyperedge has fewer than two members or belongs to a
                request other than `'add-node'` and `'add-hyperedge'`, `'add-hyperedge'` has no hyperedge, the
                candidates are not a whole number of at least 1 or belong to a request other than `'add-edge'` or to
                independent ends, a score is not callable or belongs to a request other than `'add-edge'`, a
                probability of duplication lies outside `[0, 1]`, or further edges are not a whole number, belong to a
                request other than `'add-node'` with first edges drawn by weight, or close triangles with a probability
                outside `[0, 1]`.
        """
        if kind not in TopologyKind:
            error_msg = f'Unknown topology request {kind!r}. Use one of {", ".join(TopologyKind)}.'
            raise ValidationError(error_msg)
        if params is not None and not isinstance(params, Mapping):
            error_msg = f'{owner} has {name} {params!r}. Give a dict of the settings of the request, or None.'
            raise ValidationError(error_msg)
        unknown = [key for key in params or {} if key not in REQUEST_PARAMS]
        if unknown:
            error_msg = f'{owner} has the unknown key {unknown[0]!r} in {name}. Use one of {", ".join(REQUEST_PARAMS)}.'
            raise ValidationError(error_msg)
        request = SimpleNamespace(kind=str(kind), **{**REQUEST_PARAMS, **dict(params or {})})
        if request.keep not in ENDS:
            error_msg = f'A rewiring keeps the source or the target of its edge, not {request.keep!r}.'
            raise ValidationError(error_msg)
        if request.direction not in DIRECTIONS:
            error_msg = (
                f'New edges leave a node, enter it, or both, {", ".join(DIRECTIONS)}, not {request.direction!r}.'
            )
            raise ValidationError(error_msg)
        if request.mark is not None and (not isinstance(request.mark, str) or not request.mark):
            error_msg = f'A request marks a variable named by a string, not {request.mark!r}.'
            raise ValidationError(error_msg)
        if int(request.edges) != request.edges or request.edges < 0:
            error_msg = f'A topology request adds a whole number of edges of at least 0, not {request.edges!r}.'
            raise ValidationError(error_msg)
        self._check_request_choice(request)
        self._check_request_duplication(request)
        self._check_request_further(request)
        self._check_request_hyperedge(request)

    @staticmethod
    def _check_request_hyperedge(request: SimpleNamespace) -> None:
        """Raise an error for a hyperedge too small or of a request that forms none."""
        if request.hyperedge is None:
            if request.kind == 'add-hyperedge':
                error_msg = "An 'add-hyperedge' request forms a hyperedge of a size. Give it `hyperedge`."
                raise ValidationError(error_msg)
            return
        if int(request.hyperedge) != request.hyperedge or request.hyperedge < MIN_HYPEREDGE:
            error_msg = f'A node forms a hyperedge of a whole number of at least 2 members, not {request.hyperedge!r}.'
            raise ValidationError(error_msg)
        if request.kind not in HYPEREDGE_KINDS:
            error_msg = (
                f'A {request.kind!r} request forms no hyperedge. Only a request that adds a node or a hyperedge takes '
                'one.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _check_request_choice(request: SimpleNamespace) -> None:
        """Raise an error for candidates or a score outside an `'add-edge'` request.

        The candidates are a whole number of at least 1, and more than one or a score belong to an `'add-edge'` request
        without independent ends, whose score is callable.
        """
        if int(request.candidates) != request.candidates or request.candidates < 1:
            error_msg = f'A request draws a whole number of at least 1 candidates, not {request.candidates!r}.'
            raise ValidationError(error_msg)
        chooses = request.candidates > 1 or request.score is not None
        if chooses and (request.kind != 'add-edge' or request.independent):
            error_msg = (
                f'A {request.kind!r} request chooses among candidates. Only an \'add-edge\' request without '
                'independent ends takes candidates and a score.'
            )
            raise ValidationError(error_msg)
        if request.score is not None and not callable(request.score):
            error_msg = f'The score of a request is {request.score!r}. Give a function of the namespace, or None.'
            raise ValidationError(error_msg)

    @staticmethod
    def _check_request_duplication(request: SimpleNamespace) -> None:
        """Raise an error for a probability of duplication outside `[0, 1]`.

        It is the probability that a copy inherits a link or joins its original.
        """
        for name in ('inherit', 'parent'):
            value = getattr(request, name)
            if not 0 <= value <= 1:
                error_msg = f'The duplication probability {name} is {value!r}. Give a number in [0, 1].'
                raise ValidationError(error_msg)

    @staticmethod
    def _check_request_further(request: SimpleNamespace) -> None:
        """Raise an error for further edges outside a new node with first edges.

        Further edges are a whole number of at least 0 of an `'add-node'` request with first edges, without independent
        ends or a hyperedge, and the probability of closing a triangle lies in `[0, 1]`.
        """
        if int(request.further) != request.further or request.further < 0:
            error_msg = f'A new node adds a whole number of further edges of at least 0, not {request.further!r}.'
            raise ValidationError(error_msg)
        if not 0 <= request.closing <= 1:
            error_msg = f'The probability of closing a triangle is {request.closing!r}. Give a number in [0, 1].'
            raise ValidationError(error_msg)
        drawn = (
            request.kind == 'add-node' and request.edges > 0 and not request.independent and request.hyperedge is None
        )
        if request.further and not drawn:
            error_msg = (
                f'A {request.kind!r} request adds further edges. Only an \'add-node\' request with first edges drawn '
                'by weight, without independent ends or a hyperedge, takes them.'
            )
            raise ValidationError(error_msg)
