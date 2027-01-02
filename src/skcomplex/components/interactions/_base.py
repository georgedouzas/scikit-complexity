"""Define the abstract base of every interaction."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy
import functools
import inspect
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass, replace
from operator import is_ as operator_is
from operator import lt as operator_lt
from types import SimpleNamespace, UnionType
from typing import Annotated, ClassVar, Self, Union, cast, get_args, get_origin

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC, RR, SR, ZZ, Expression, I, function, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.structure.element import Matrix
from sage.symbolic.function import SymbolicFunction
from sage.symbolic.operators import FDerivativeOperator

from ..._tags import Tags
from ...errors import ConstantShapeError, LabelError, RoleError, SkcomplexError, SpaceError, ValidationError
from ...types import VALUE_READER, Declaration
from ..base import BaseComponent, _Constant, _RoleBinding, _State
from ..laws import DynamicLaw, StaticLaw
from ..laws.terms import BaseTerm, JumpTerm, ObjectiveTerm, RateTerm, UpdateTerm
from ..laws.utils import relax
from ..laws.utils._counts import _Count, _Created, _Drawn, _Links, _Placeholder
from ..laws.utils._history import _RealFunction, delayed, derivative, lag
from ..laws.utils._reductions import shift_member
from ..laws.utils._relaxations import relaxation_of
from ..spaces import BaseNeighborhood, BaseSpace, ContinuousSpace
from ..types import AgentViewProtocol, RequirementsResult, SystemViewProtocol

GRID_CANDIDATES = ('neighbors', 'cell', 'local')
CELL_POSITIONS = ('edge', 'hyperedge')
ROLE_PROBE = '.'
CREATED_POSITION = 'created'
COMPOSITE_SEPARATOR = '__'
ACTIVE = '_active'
WIENER_SIZE = 3
CACHE_ATTRIBUTES = frozenset({'_declared_from', '_declared_fields', '_finding_labels'})
MAX_PROBES = 32
NEIGHBOR_NAMES = frozenset({'degree', 'other'})
PACKAGE = 'skcomplex.'
MEMBER_READ = re.compile(r"""_get_member\(\s*\w+\s*,\s*(['"])(?P<role>\w+)\1""")
GROUP_READ = re.compile(
    r"""\.(?:get_agents|get_groups|count|get_composition|get_occupancy|create)\(\s*"""
    r"""(?:self\.(?P<attribute>\w+)|(['"])(?P<name>\w+)\2)""",
)
SELF_PATH = re.compile(
    r"""(?:(?P<receiver>\w+)\.)?get_value\(\s*(?:f(['"])[^'"]*?\{self\.(?P<inner>\w+)|self\.(?P<whole>\w+))""",
)
AGENT_LOOP = re.compile(r"""for\s+(?P<agent>\w+)\s+in\s+[^:\n]*\.get_agents\(""")
LABEL_LOOP = re.compile(r"""for\s+(?:\w+\s*,\s*)?(?P<item>\w+)\s+in\s+(?:\w+\()?self\.(?P<attribute>\w+)""")
WHOLE_PATH = re.compile(r"""get_value\(\s*f(['"])[^'"{]*\{self\.(?P<attribute>\w+)\}""")
LOOP_PATH = re.compile(r"""get_value\(\s*f(['"])[^'"{]*\{(?P<item>\w+)[}.\[]""")
LITERAL_PATH = re.compile(r"""get_value\(\s*(['"])(?P<path>[^'"{}]+)\1(?P<rest>[^)]*)\)""")
PROBE_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    TypeError,
    ValueError,
    ArithmeticError,
    RuntimeError,
    SkcomplexError,
)
TIME_PATH = 'time'
SOURCE_CACHE_SIZE = 4096


class BaseInteraction(BaseComponent[SimpleNamespace]):
    """An abstract interaction, the component that changes the values of elements.

    An interaction binds elements through roles, such as `'source'` and `'target'`, reads their values, and returns the
    laws that change them in `laws_` when it is prepared. It holds no values of its own, and a value on a link, such as
    the weight of an edge, lives in an element on the edges of a network. A subclass takes the label of each component
    it acts on and each param as a plain argument of its `__init__` and stores it under the same name, as a scikit-learn
    estimator does, and lists the laws it may return in `_law_classes`, so that `get_requirements` and `get_tags` name
    them before a run. Its subclasses spread an infection in an epidemic, run a chemical reaction, and pay wages from a
    firm to its workers.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'growth'`.

    Attributes:
        laws_:
            The laws the interaction states for the elements it was last prepared against.

    See Also:
        Interaction: Runs its laws on the values they read by path.
        BaseElement: The base of the components that hold values.

    Examples:
        >>> from skcomplex.components.interactions import BaseInteraction
        >>> from skcomplex.systems import Interaction
        >>> growth = Interaction('growth', constants={'r': 0.5})
        >>> isinstance(growth, BaseInteraction), growth.label
        (True, 'growth')
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = ()
    _ends_with_members: bool = True
    _gate: Expression | None = None
    _unbound_participants: tuple[str, ...] = ()
    laws_: Sequence[BaseTerm | DynamicLaw | StaticLaw]

    _sibling_labels: frozenset[str] = frozenset()
    """The labels of the other interactions of the system that holds the interaction, whose values its laws read."""

    _declared_from: tuple[list[object], Mapping[str, tuple[object, Declaration]]] | None = None
    """The attributes the variables declared from data were last read from and those variables, or `None` before the
    first read.
    """

    def _get_argument(self, name: str) -> object:
        """Return the value of an argument of the general interaction.

        It reads the argument under its subclass name, and returns `None` without one.

        Args:
            name:
                The name of the argument in the general interaction, such as `'noise'`.

        Returns:
            value:
                The value of the argument, or `None` when the interaction has no such attribute.
        """
        return self._get_law_params().get(self._get_constant(name))

    def _get_variant_tags(
        self,
        classes: Sequence[type[BaseTerm]] = (),
        *,
        stochastic: bool = False,
        structure: frozenset[str] = frozenset(),
    ) -> Tags:
        """Return the tags of the laws an interaction returns for its arguments.

        The tags are unknown when the class lists no law classes.

        Args:
            classes:
                The law classes the arguments choose.

            stochastic:
                Whether the arguments make laws of deterministic kinds draw, such as an update with a probability.

            structure:
                How the laws change the structure of the system, such as `'changing topology'`.

        Returns:
            tags:
                The tags of the chosen laws, or unknown law kinds when a subclass writes laws it does not list.
        """
        if self._get_declared_laws() is None:
            held = replace(BaseTerm._get_tags_of_laws(None), structure=structure)
        else:
            held = BaseTerm._get_tags_of_laws(classes)
            randomness = 'stochastic' if stochastic else held.randomness
            held = replace(held, randomness=randomness, structure=structure)
        return replace(BaseComponent._get_tags(self), kind='interaction', system_tags=held)

    def _get_tags(self) -> Tags:
        """Return the tags of the laws the class lists.

        The tags are unknown law kinds when the class writes laws it does not list.
        """
        held = BaseTerm._get_tags_of_laws(self._get_declared_laws())
        return replace(BaseComponent._get_tags(self), kind='interaction', system_tags=held)

    def _get_draws(self) -> bool:
        """Return whether the interaction draws.

        It draws, by `_draws`, a random order of its agents, or random ties or picks.
        """
        return (
            self._draws
            or self._get_argument('schedule') in ('random-sequential', 'member')
            or 'random' in (self._get_argument('ties'), self._get_argument('pick'))
        )

    def _get_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the variables the interaction declares from data.

        They are read once per set of attributes.

        Compiling reads them for every node and law, and a run that grows a group compiles again, so they are read again
        only when an attribute is set to another object, as `set_params` does. Every reader takes them as they are and
        changes none.
        """
        values = [value for name, value in vars(self).items() if name not in CACHE_ATTRIBUTES]
        known = self._declared_from
        if known is not None and len(known[0]) == len(values) and all(map(operator_is, values, known[0])):
            return known[1]
        declared = self._find_declared()
        self._declared_from = (values, declared)
        return declared

    def _find_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the numeric arguments of an interaction as constants, by name.

        An argument annotated with a declaration keeps its declaration, and a role or a setting that is no number
        declares nothing. An `int` is an integer, a `float` a real, and a `complex` a complex constant, such as the `c`
        of `z**2 + c`. A list or an array of numbers is a vector constant of its length, such as the stiffness of a
        trap along each axis, and a square matrix of numbers a matrix constant. The allowed values of an argument come
        from `Annotated`, as for the values of an element, such as `k: Annotated[float, RealSet.open(0, oo)] = 1.0` for
        a positive rate. The constants keep the order of the arguments. Only the arguments the constructor of the class
        takes are constants, so an argument of a base that a subclass does not take stays a number the laws read.
        """
        declarations = self._get_annotated_declarations()
        allowed = self._get_allowed()
        declared = {}
        for name, value in self._get_compiled_params().items():
            if name in declarations or name == 'label' or not self._is_numeric(value):
                continue
            vector, n_dim, tensor = self._get_shape_of(value)
            first = np.asarray(value).ravel()[0].item() if vector or tensor else value
            domain = allowed.get(name, self._get_domain_of(first))
            fields: Declaration = {
                'kind': 'constant',
                'domain': domain,
                'vector': vector,
                'n_dim': n_dim,
                'tensor': tensor,
            }
            declared[name] = (self._get_matrix_entries(value, tensor), fields)
        if not getattr(self, '_finding_labels', False):
            self._finding_labels = True
            try:
                declared.update(self._find_label_arguments(declarations, declared))
            finally:
                self._finding_labels = False
        for label in self._get_participants():
            declared[self._get_participant_role(label)] = (label, {'kind': 'role'})
        return declared

    def _find_label_arguments(
        self,
        declarations: Mapping[str, object],
        declared: Mapping[str, tuple[object, Declaration]],
    ) -> dict[str, tuple[object, Declaration]]:
        """Return the arguments that hold labels of components the laws read, as roles.

        An argument holds a label when its value is the head of a path a law reads outside the cells it runs over, such
        as `body='ball'` for a law that reads `get_value(f'{self.body}.x')`, or when the source of the laws reads a path
        through it. It holds labels when it is a sequence of strings or a mapping keyed by strings one of which is such
        a head, such as the reactants of a reaction. A value that names another argument, such as `looked_up='counted'`,
        holds no label, and neither does one that names the interaction itself or another interaction of the system,
        such as `inertia='inertia'` for a law that reads the mass `get_value(f'{self.inertia}.mass')` it holds. An
        argument that a constant per member names, such as `target` for `mass: Annotated[float, PerMember('target')]`,
        holds a label even when no law reads it. The words `Annotated` gives beside the string, such as `Annotated[str,
        'boolean']`, are the domains the role accepts. A sequence the laws read whole, such as
        `get_value(f'{self.units}.x')`, is a set of elements the laws apply to one by one, and a sequence they read item
        by item is variadic, so one law reads them all.
        """
        names = {name: SR.var(name) for name in [*declared, *declarations] if name.isidentifier()}
        paths, _ = self._get_probed_reads(names)
        heads = {
            head if member is None else f'{head}[{member}]'
            for head, member, at in [*paths, *self._get_source_paths(names)]
            if at is None
        }
        read = self._get_source_arguments()
        shaping = self._get_shaping_arguments(declarations)
        whole = {
            match.group('attribute') for source in self._get_method_sources() for match in WHOLE_PATH.finditer(source)
        }
        found: dict[str, tuple[object, Declaration]] = {}
        params = self._get_compiled_params()
        for name, value in params.items():
            if name in declarations or name in declared or name == 'label':
                continue
            items = list(value) if isinstance(value, Mapping | list | tuple) else [value]
            labels = [item for item in items if isinstance(item, str)]
            others = (set(params) - {name}) | self._sibling_labels | {self.label}
            roots = {label.partition('.')[0] for label in labels}
            if (
                not labels
                or len(labels) < len(items)
                or (name not in shaping and (set(labels) <= others or roots <= self._sibling_labels | {self.label}))
            ):
                continue
            if name not in read | shaping and not any(self._is_read(label, heads) for label in labels):
                continue
            fields: Declaration = {'kind': 'role', 'variadic': not isinstance(value, str) and name not in whole}
            domains = self._get_label_domains(name)
            if domains:
                fields['domains'] = domains
            found[name] = (value, fields)
        return found

    def _get_shaping_arguments(self, declarations: Mapping[str, object]) -> set[str]:
        """Return the arguments whose groups size a constant per member."""
        return {role for item in declarations.values() for role in getattr(item, 'shape', None) or ()}

    @staticmethod
    def _is_read(label: str, heads: Collection[str]) -> bool:
        """Return whether a label heads a read path, or holds the composite that does."""
        return any(head == label or head.startswith(f'{label}{COMPOSITE_SEPARATOR}') for head in heads)

    @classmethod
    @functools.cache
    def _get_label_domains(cls, name: str) -> tuple[str, ...]:
        """Return the words `Annotated` gives beside an argument, such as `('boolean',)`."""
        argument = inspect.signature(cls, eval_str=True).parameters.get(name)
        if argument is None:
            return ()
        hints = [argument.annotation, *(arg for arg in get_args(argument.annotation) if arg is not type(None))]
        for hint in hints:
            if get_origin(hint) is Annotated:
                return tuple(item for item in get_args(hint)[1:] if isinstance(item, str))
        return ()

    def _get_participants(self) -> tuple[str, ...]:
        """Return the labels of the participants that no role binds."""
        return self._unbound_participants

    @staticmethod
    def _get_participant_role(label: str) -> str:
        """Return the private role of a participant, `'nodes_12'` for `'nodes[12]'`."""
        return ''.join(character if character.isalnum() else '_' for character in label).strip('_')

    def _get_participant_label(self, role: str) -> str | None:
        """Return the label of the participant a private role binds, or `None`."""
        participants = getattr(self, '_unbound_participants', ())
        return next((label for label in participants if self._get_participant_role(label) == role), None)

    def _set_participants(self, participants: Sequence[str]) -> None:
        """Set the participants that no role binds, as the system finds them."""
        self._unbound_participants = tuple(participants)

    def _get_named_components(self) -> tuple[str, ...]:
        """Return the labels of the components the laws name outside the interaction.

        They are the labels its roles bind and the heads of the paths its laws read, a member such as `'nodes[12]'`
        read as its group.
        """
        bound = {
            label
            for name, fields in self.get_declarations().items()
            if fields['kind'] == 'role'
            for label in (self._get_binding(name),)
            if isinstance(label, str)
        }
        read = {label.partition('[')[0] for label in self._get_read_labels()}
        return tuple(sorted((bound | read) - {self.label}))

    def _get_read_paths(self) -> tuple[tuple[str, int | None, str | None], ...]:
        """Return the head, the member, and the position of every path the laws read.

        A probe of the law function finds them before any namespace exists, on a copy with no space, since checking
        the cells of a space reads the paths again. It reads the paths that `get_value` names
        and gives a fresh symbol for every value, so the arithmetic of a law runs, until it meets a value it cannot
        give. A role or a component read whole gives a
        namespace, and a value the laws read of it joins the namespace before the probe runs again. The paths the
        source of the laws names literally join them, since a function such as `reduction` may stop the probe first.
        """
        names = {name: SR.var(name) for name, fields in self.get_declarations().items() if fields['kind'] != 'role'}
        paths, _ = self._get_probed_reads(names)
        return tuple(dict.fromkeys([*paths, *self._get_source_paths(names)]))

    def _get_read_values(self) -> tuple[tuple[str, str], ...]:
        """Return the label and the name of each value the laws read, such as `ball, x`."""
        names = {name: SR.var(name) for name, fields in self.get_declarations().items() if fields['kind'] != 'role'}
        values = self._get_probed_reads(names)[1]
        return tuple(dict.fromkeys(item for item in values if item[1] not in NEIGHBOR_NAMES))

    def _get_probed_reads(
        self,
        names: Mapping[str, Expression],
    ) -> tuple[list[tuple[str, int | None, str | None]], list[tuple[str, str]]]:
        """Return the paths the laws read, by member and position, and by value."""
        held: dict[str, SimpleNamespace] = {}
        paths: list[tuple[str, int | None, str | None]] = []
        values: list[tuple[str, str]] = []
        for _ in range(MAX_PROBES):
            values.clear()
            paths, missing = self._get_probed_paths(names, held, values)
            if missing is None:
                break
            space, name = missing
            setattr(space, name, SR.var(f'read_{name}'))
        return paths, values

    @staticmethod
    @functools.lru_cache(maxsize=SOURCE_CACHE_SIZE)
    def _read_source(function: Callable[..., object]) -> str | None:
        """Return the source of a function, or `None` when it has none."""
        try:
            return inspect.getsource(function)
        except (OSError, TypeError):
            return None

    @classmethod
    def _get_source(cls, function: object) -> str | None:
        """Return the source of a function or method, read once per function.

        A bound method is read through its function, so the cache holds no instance. An object that cannot be hashed is
        read again every time.
        """
        target = cast(Callable[..., object], getattr(function, '__func__', function))
        try:
            return cls._read_source(target)
        except TypeError:
            try:
                return inspect.getsource(target)
            except (OSError, TypeError):
                return None

    @staticmethod
    @functools.lru_cache(maxsize=SOURCE_CACHE_SIZE)
    def _find_source_reads(sources: tuple[str, ...]) -> tuple[frozenset[str], frozenset[str]]:
        """Return the roles read with `_get_member` and the attributes read as paths."""
        heads = {match.group('item') for source in sources for match in LOOP_PATH.finditer(source)}
        looped = {
            match.group('attribute')
            for source in sources
            for match in LABEL_LOOP.finditer(source)
            if match.group('item') in heads
        }
        agents = {match.group('agent') for source in sources for match in AGENT_LOOP.finditer(source)}
        roles = frozenset(match.group('role') for source in sources for match in MEMBER_READ.finditer(source))
        groups = {
            match.group('attribute') or match.group('name')
            for source in sources
            for match in GROUP_READ.finditer(source)
        }
        paths = {
            match.group('inner') or match.group('whole')
            for source in sources
            for match in SELF_PATH.finditer(source)
            if 'at=' not in source[match.end() :].partition(')')[0]
            and not (match.group('whole') and match.group('receiver') in agents)
        }
        return roles, frozenset(groups | looped | paths)

    def _get_sources(self) -> list[str]:
        """Return the source of the law function and of each `_prepare` of a user class."""
        sources = [self.laws] if callable(getattr(self, 'laws', None)) else []
        hooks = [vars(klass)['_prepare'] for klass in type(self).__mro__ if '_prepare' in vars(klass)]
        sources += [hook for hook in hooks if not (hook.__module__ or '').startswith(PACKAGE)]
        return [text for text in map(self._get_source, sources) if text is not None]

    def _get_method_sources(self) -> list[str]:
        """Return the source of the law function and of each method outside the library."""
        functions = [self.laws] if callable(getattr(self, 'laws', None)) else []
        functions += [
            value
            for klass in type(self).__mro__
            for value in vars(klass).values()
            if inspect.isfunction(value) and not (value.__module__ or '').startswith(PACKAGE)
        ]
        return [text for text in map(self._get_source, functions) if text is not None]

    def _get_source_arguments(self) -> set[str]:
        """Return the attributes the laws read paths through, such as `self.body`.

        A role a law reads with `_get_member`, such as `'target'`, is read under the name of its subclass. An agent rule
        names a group by the argument that holds its label, such as `system.count('target')` or
        `system.count(self.target)`.

        A path read at a position of a cell, with `at=`, names the group the cells run among, which binds no role. A
        read on an agent of a group, such as `agent.get_value(self.state)`, names a state of the agent, not a path. A
        loop over an attribute whose items head a path, such as `for label in self.inputs` with
        `get_value(f'{label}.x')`, names the labels the attribute holds.
        """
        roles, attributes = self._find_source_reads(tuple(self._get_method_sources()))
        return {self._get_role(role) for role in roles} | attributes

    def _get_source_paths(self, names: Mapping[str, Expression]) -> list[tuple[str, int | None, str | None]]:
        """Return the paths of components the source of the laws names as literal strings."""
        paths: list[tuple[str, int | None, str | None]] = []
        for source in self._get_sources():
            for match in LITERAL_PATH.finditer(source):
                path, rest = match.group('path'), match.group('rest')
                head, tail = BaseInteraction._get_flat_path(path).partition('.')[::2]
                if 'at=' in rest or 'member=' in rest or head in names or head == TIME_PATH or not head.isidentifier():
                    continue
                if tail or head != self.label:
                    paths.append((head, None, None))
        return paths

    def _get_probed_paths(
        self,
        names: Mapping[str, Expression],
        held: dict[str, SimpleNamespace],
        values: list[tuple[str, str]] | None = None,
    ) -> tuple[list[tuple[str, int | None, str | None]], tuple[SimpleNamespace, str] | None]:
        """Return the paths one probe of the laws reads, and a value it misses, or `None`.

        A role that a law function reads on the namespace gives a namespace of its own, so the probe reads on past it.
        """
        paths: list[tuple[str, int | None, str | None]] = []

        def record(path: str, *, member: int | None = None, at: str | None = None, **_: object) -> object:
            head, rest = BaseInteraction._get_flat_path(path).partition('.')[::2]
            if rest or (head not in names and head != TIME_PATH):
                paths.append((head, member, at))
            if rest and values is not None:
                values.append((head, rest))
            if not rest and head not in names and head != TIME_PATH:
                return held.setdefault(head, SimpleNamespace())
            return SR.var(f'read_{len(paths)}')

        written = callable(getattr(self, 'laws', None))
        bound = [name for name, fields in self.get_declarations().items() if written and fields['kind'] == 'role']
        bound += [CREATED_POSITION] if written and self._get_binding(CREATED_POSITION) is not None else []
        roles = {name: held.setdefault(f'{ROLE_PROBE}{name}', SimpleNamespace()) for name in bound}
        probe = SimpleNamespace(**names, **roles, t=SR.var('t'), **{VALUE_READER: record})
        probed = copy.copy(self)
        probed._ends_with_members = False
        probed.space = None
        try:
            probed._prepare_in(probe)
        except AttributeError as error:
            obj, name = getattr(error, 'obj', None), error.name
            known = any(obj is space for space in held.values())
            return paths, (cast(SimpleNamespace, obj), name) if known and name is not None else None
        except PROBE_ERRORS:
            return paths, None
        return paths, None

    @staticmethod
    def _get_flat_path(path: str) -> str:
        """Return the path of a value inside a composite through the labels of the system.

        A component of a composite takes the label `<composite>__<component>`, so `water.h1.x` reads `water__h1.x`.
        """
        *labels, name = path.split('.')
        return f'{COMPOSITE_SEPARATOR.join(labels)}.{name}' if len(labels) > 1 else path

    def _get_read_labels(self) -> tuple[str, ...]:
        """Return the labels of the components the laws read outside their cells.

        A member reads as `'nodes[12]'`.
        """
        read = [
            head if member is None else f'{head}[{member}]' for head, member, at in self._get_read_paths() if at is None
        ]
        return tuple(dict.fromkeys([*read, *self._get_marked_labels()]))

    def _get_marked_labels(self) -> tuple[str, ...]:
        """Return the labels of the groups a constant holds a value per member of."""
        return ()

    def _get_cell_groups(self) -> tuple[str, ...]:
        """Return the labels of the groups the laws read at the ends of a cell.

        A group read at `edge` or `hyperedge` lives on the cells, such as a weight per edge, so the laws run among the
        group at the ends of the cell instead. The member a jump creates is no end of a cell.
        """
        reads = [(head, at) for head, _, at in self._get_read_paths() if at is not None]
        return tuple(dict.fromkeys(head for head, at in reads if at not in (*CELL_POSITIONS, CREATED_POSITION)))

    def _get_variadic_entry(self, namespace: SimpleNamespace, label: str) -> object | None:
        """Return the namespace of a label a role of several elements binds, or `None`."""
        for name, fields in self.get_declarations().items():
            bound = self._get_binding(name)
            if fields['kind'] != 'role' or not isinstance(bound, list | tuple):
                continue
            labels = [item[0] if isinstance(item, tuple) else item for item in bound]
            held = getattr(namespace, name, None)
            if label in labels and isinstance(held, tuple) and len(held) == len(labels):
                return held[labels.index(label)]
        return None

    def _get_role_bound_to(self, label: str) -> str | None:
        """Return the role that binds a label, its own or that of a participant."""
        for name, fields in self.get_declarations().items():
            binding = self._get_binding(name)
            if fields['kind'] == 'role' and (
                binding == label or (isinstance(binding, list | tuple) and str(binding) == label)
            ):
                return name
        return None

    def _get_whole_holder(
        self,
        namespace: SimpleNamespace,
        head: str,
        label: str,
        entry: object,
    ) -> tuple[object, tuple[str, ...]]:
        """Return what holds a whole component read by path, and the name that leads to it."""
        if entry is not None:
            return entry, ()
        role = None if hasattr(namespace, head) else self._get_role_bound_to(label)
        return namespace, (head if role is None else role,)

    def _get_holder_of(
        self,
        namespace: SimpleNamespace,
        path: str,
        member: int | None,
        at: str | None,
    ) -> tuple[object, tuple[str, ...]]:
        """Return what holds the value of a path and the names that lead to it."""
        head, _, rest = path.partition('.')
        names = tuple(rest.split('.')) if rest else ()
        if at is not None:
            return getattr(namespace, at), names
        entry = self._get_variadic_entry(namespace, head) if member is None else None
        label = head if member is None else f'{head}[{member}]'
        if not rest:
            return self._get_whole_holder(namespace, head, label, entry)
        if head == self.label:
            return namespace, names
        if entry is not None:
            return entry, names
        role = self._get_role_bound_to(label)
        if role is not None:
            return getattr(namespace, role), names
        if isinstance(getattr(namespace, head, None), SimpleNamespace):
            return getattr(namespace, head), names
        error_msg = (
            f'The laws of {self.label} read the path {path!r}, but no component in reach is {head!r}. Name an '
            "element or an interaction of the system by its label, such as `system.get_value('ball.x')`."
        )
        raise LabelError(error_msg)

    def _get_value_of(
        self,
        namespace: SimpleNamespace,
        path: str,
        *,
        order: int = 0,
        lag: int = 0,
        member: int | None = None,
        offset: int = 0,
        at: str | None = None,
    ) -> object:
        """Return the value a law reads by path in the namespace of the place it runs in.

        A path is `<component>.<value>`, a value of the interaction itself, a component alone, or `time`. `order`
        gives a derivative in time, `lag` the value that many steps back, `member` one member of a group, `offset` the
        member that many places further along the group, and `at` the member at a position of the cell the law runs
        over, such as `'created'`. A position of several members, such as `'others'`, gives a tuple of their values.
        """
        time = getattr(namespace, 't', SR.var('t'))
        if path == TIME_PATH:
            return time
        holder, names = self._get_holder_of(namespace, self._get_flat_path(path), member, at)
        if isinstance(holder, tuple):
            return tuple(functools.reduce(getattr, names, item) for item in holder)
        value = cast(Expression | FreeModuleElement, functools.reduce(getattr, names, holder))
        if lag:
            value = value.subs({time: time - lag})
        if order:
            value = value.diff(time, order)
        return shift_member(cast(Expression, value), offset) if offset else value

    def _get_roles(self, *, single: bool = False) -> tuple[str, ...]:
        """Return the names of the arguments that bind elements.

        They are the arguments that hold the labels of the components the laws read and those annotated with
        `WienerProcess`, in the order of the constructor. With `single`, only the roles that bind one element, such as
        `body='ball'`, and not several, such as `reactants=('h2', 'o2')`, or Wiener processes.
        """
        params = inspect.signature(type(self)).parameters
        found = {} if getattr(self, '_finding_labels', False) else self._get_declared()
        declarations = {
            **self._get_annotated_declarations(),
            **{name: self._get_declaration_of(fields) for name, (_, fields) in found.items() if name in params},
        }
        return tuple(
            name
            for name in params
            if isinstance(declaration := declarations.get(name), _RoleBinding)
            and not (single and (declaration.variadic or declaration.noise))
        )

    @staticmethod
    def _is_numeric(value: object) -> bool:
        """Return whether a value is a number, or a vector or a square matrix of numbers.

        A boolean is no number. A vector or a matrix is a list or an array, so a tuple stays a setting, such as the
        offsets of a stencil.
        """
        if isinstance(value, bool):
            return False
        if isinstance(value, int | float | complex):
            return True
        if not isinstance(value, list | np.ndarray):
            return False
        try:
            array = np.asarray(value)
        except ValueError:
            return False
        numeric = np.issubdtype(array.dtype, np.number) and array.size > 0
        return numeric and BaseInteraction._get_shape_of(array)[1] is not None

    @classmethod
    @functools.cache
    def _get_allowed(cls) -> dict[str, object]:
        """Return the allowed values `Annotated` gives each argument, by name.

        A set, such as `{0, 1}`, is a finite set of values, and any other container of values, such as `RealSet.open(0,
        oo)`, is taken as it is. They are read once per class, since compiling a system reads them for every
        interaction.
        """
        allowed: dict[str, object] = {}
        for name, argument in inspect.signature(cls.__init__, eval_str=True).parameters.items():
            for item in getattr(cls._get_annotated(argument.annotation), '__metadata__', ()):
                if isinstance(item, set | frozenset):
                    allowed[name] = FiniteEnumeratedSet(sorted(item, key=str))
                elif hasattr(item, '__contains__') and not isinstance(item, str):
                    allowed[name] = item
        return allowed

    @staticmethod
    def _get_domain_of(value: object) -> object:
        """Return the domain of a numeric argument: integers, reals, or complex numbers."""
        if isinstance(value, int):
            return ZZ
        return RR if isinstance(value, float) else CC

    @classmethod
    def _get_declared_laws(cls) -> tuple[type, ...] | None:
        """Return the law classes a class lists, or `None` when they are unknown."""
        for klass in cls.__mro__:
            if klass is BaseInteraction:
                return None
            if '_law_classes' in vars(klass):
                classes: tuple[type, ...] = vars(klass)['_law_classes']
                return classes
        return None

    @staticmethod
    def _get_function_of(value: Expression) -> SymbolicFunction:
        """Return the function of time named after a symbol, real for a real symbol."""
        return _RealFunction(str(value)) if value.is_real() else function(str(value))

    @staticmethod
    def _get_functional(value: object, time: Expression, functions: dict[str, Expression]) -> object:
        """Return the symbols of states in a value of a role as functions of time.

        A complex state, written in its real and imaginary parts as `z_re + I * z_im`, has both parts as functions of
        time, so `z.diff(t)` is its derivative. A function of a real symbol is real, so its conjugate is itself.
        """
        if isinstance(value, SimpleNamespace):
            return type(value)(
                **{name: BaseInteraction._get_functional(item, time, functions) for name, item in vars(value).items()},
            )
        if isinstance(value, tuple):
            return tuple(BaseInteraction._get_functional(item, time, functions) for item in value)
        if isinstance(value, FreeModuleElement):
            return vector(SR, [BaseInteraction._get_functional(item, time, functions) for item in value])
        if isinstance(value, Expression) and value.is_symbol() and value is not time:
            functions[str(value)] = value
            return BaseInteraction._get_function_of(value)(time)
        if isinstance(value, Expression) and value.has(SR(I)):
            return value.subs(
                {item: BaseInteraction._get_functional(item, time, functions) for item in value.variables()},
            )
        return value

    @staticmethod
    def _get_state_of(value: Expression, time: Expression, symbols: Mapping[str, Expression], discrete: bool) -> object:
        """Return the state, derivative, lag, or delay a function of time stands for."""
        operator = value.operator()
        if isinstance(operator, FDerivativeOperator) and operator.function().name() in symbols:
            state = derivative(symbols[operator.function().name()], len(operator.parameter_set()))
        else:
            name = str(getattr(operator, 'name', lambda: '')())
            if name not in symbols:
                return None
            state = symbols[name]
        if len(value.operands()) != 1:
            return None
        shift = SR(time - value.operands()[0]).expand()
        if shift.is_trivial_zero():
            return state
        shift = SR(BaseInteraction._get_translated(shift, time, symbols, discrete))
        if discrete:
            return lag(state, shift)
        shortest = BaseInteraction._get_shortest(shift)
        return delayed(state, shift) if shortest is None else delayed(state, shift, shortest)

    @staticmethod
    def _get_shortest(shift: Expression) -> Expression | None:
        """Return the lower bound of a delay that reads states, or `None` for none.

        A delay clipped from below, such as `x(t=t - clip(tau, low=0.1))` for a delay `tau` that changes with the
        state, is never shorter than its bound, which bounds the steps of the solver. The shift is expanded and never
        simplified, since a clipped delay holds conditions that simplifying cannot read.
        """
        operator = shift.operator()
        if getattr(operator, 'name', lambda: '')() != 'where':
            return None
        condition, then, _ = shift.operands()
        bounded = condition.operator() is operator_lt and bool(SR(condition.rhs() - then).is_trivial_zero())
        return then if bounded else None

    @staticmethod
    def _get_translated(value: object, time: Expression, symbols: Mapping[str, Expression], discrete: bool) -> object:
        """Return a value with derivatives and shifts in time of states translated."""
        if isinstance(value, list | tuple):
            return type(value)(BaseInteraction._get_translated(item, time, symbols, discrete) for item in value)
        if isinstance(value, Mapping):
            return {
                BaseInteraction._get_translated(key, time, symbols, discrete): BaseInteraction._get_translated(
                    item,
                    time,
                    symbols,
                    discrete,
                )
                for key, item in value.items()
            }
        if isinstance(value, FreeModuleElement | Matrix):
            return value.apply_map(lambda item: BaseInteraction._get_translated(SR(item), time, symbols, discrete))
        if not isinstance(value, Expression) or value.operator() is None:
            return value
        state = BaseInteraction._get_state_of(value, time, symbols, discrete)
        if state is not None:
            return state
        operands = [BaseInteraction._get_translated(item, time, symbols, discrete) for item in value.operands()]
        return value.operator()(*operands)

    @staticmethod
    def _get_symbolic[ValueT](value: ValueT, time: Expression) -> ValueT:
        """Return a value with every state `x(t)` read as its symbol `x`.

        A derivative `x.diff(t, k)` becomes `derivative(x, k)`. Sage differentiates by symbols only, so a recipe that
        differentiates a function of the states, such as the gradient of a potential or the Euler-Lagrange equations of
        a Lagrangian, reads it in symbols first. A value is an expression, a vector, a tuple, or a namespace of them.
        """
        symbolic: object = value
        if isinstance(value, SimpleNamespace):
            symbolic = SimpleNamespace(
                **{name: BaseInteraction._get_symbolic(item, time) for name, item in vars(value).items()},
            )
        elif isinstance(value, tuple):
            symbolic = tuple(BaseInteraction._get_symbolic(item, time) for item in value)
        else:
            symbols: dict[str, Expression] = {}
            BaseInteraction._collect_states(value, time, symbols)
            if symbols:
                symbolic = BaseInteraction._get_translated(value, time, symbols, discrete=False)
        return cast('ValueT', symbolic)

    @staticmethod
    def _collect_states(value: object, time: Expression, symbols: dict[str, Expression]) -> None:
        """Add the symbol of every state a value reads as a function of time, by name."""
        if isinstance(value, FreeModuleElement | list | tuple | Matrix):
            for item in value.list() if isinstance(value, Matrix) else value:
                BaseInteraction._collect_states(item, time, symbols)
            return
        if not isinstance(value, Expression) or value.operator() is None:
            return
        operator = value.operator()
        if isinstance(operator, FDerivativeOperator):
            operator = operator.function()
        if isinstance(operator, SymbolicFunction) and value.operands() == [time]:
            symbols[operator.name()] = SR.var(operator.name())
            return
        for item in value.operands():
            BaseInteraction._collect_states(item, time, symbols)

    @staticmethod
    def _get_translated_value(
        value: object,
        time: Expression,
        symbols: Mapping[str, Expression],
        discrete: bool,
    ) -> object:
        """Return a frozen dataclass of a law with the states of its fields translated.

        The arguments of a `Call` are such fields. Any other value is returned as it is.
        """
        if not is_dataclass(value) or isinstance(value, type):
            return value
        fields = {item.name: getattr(value, item.name) for item in dataclass_fields(value) if item.init}
        translated = {
            name: BaseInteraction._get_translated(item, time, symbols, discrete) for name, item in fields.items()
        }
        changed = {name: item for name, item in translated.items() if item is not fields[name]}
        return replace(value, **changed) if changed else value

    @staticmethod
    def _get_replaced(law: BaseTerm, **params: object) -> BaseTerm:
        """Return a copy of a law with some fields replaced and the others shared.

        A deep copy would rebuild every Sage expression from its pickle, which can change its numbers, such as `1.0 * x`
        into `x`, and so merge branches of a table function that were apart. The copy shares them instead.
        """
        return replace(law, **params)

    @staticmethod
    def _get_law_in_states(law: BaseTerm, time: Expression, symbols: Mapping[str, Expression]) -> BaseTerm:
        """Return a law written with functions of time as a law of the states.

        The rules and the drive of a relaxation, such as the toppling and the grain of a sandpile, become laws of the
        states too.
        """
        if not symbols:
            return law
        discrete = isinstance(law, UpdateTerm)
        params = law._get_fields()
        translated = {
            name: (
                BaseInteraction._get_translated_value(item, time, symbols, discrete)
                if is_dataclass(item) and not isinstance(item, type)
                else BaseInteraction._get_translated(item, time, symbols, discrete)
            )
            for name, item in params.items()
            if name != 'label'
        }
        relaxation = relaxation_of(params.get('value'))
        if relaxation is not None:
            translated['value'] = relax(
                cast('Expression', translated['value']).operands()[0],
                [cast(BaseTerm, BaseInteraction._get_law_in_states(rule, time, symbols)) for rule in relaxation.rules],
                relaxation.stable,
                drive=[
                    cast(BaseTerm, BaseInteraction._get_law_in_states(item, time, symbols)) for item in relaxation.drive
                ],
                activity=relaxation.activity,
                max_iter=relaxation.max_iter,
            )
        changed = {name: item for name, item in translated.items() if item is not params[name]}
        return BaseInteraction._get_replaced(law, **changed) if changed else law

    def _get_laws_of(
        self,
        inputs: object,
        settings: Mapping[str, Mapping[str, object]] | None = None,
    ) -> Sequence[BaseTerm]:
        """Return the laws for a namespace, from a copy prepared on it, with run settings."""
        if not isinstance(inputs, SimpleNamespace):
            error_msg = (
                f'{type(self).__name__} states its laws for the view of its system, which the system gives it when '
                f'it is prepared, not for {inputs!r}. Prepare the system that holds it.'
            )
            raise ValidationError(error_msg)
        time = getattr(inputs, 't', SR.var('t'))
        functions: dict[str, Expression] = {}
        roles = {
            name: self._get_functional(item, time, functions) if isinstance(item, SimpleNamespace | tuple) else item
            for name, item in vars(inputs).items()
        }
        functional = SimpleNamespace(**roles)
        setattr(functional, VALUE_READER, functools.partial(self._get_value_of, functional))
        prepared = copy.copy(self)
        try:
            prepared._prepare_in(functional)
        except AttributeError as error:
            name = error.name
            if name is None or error.obj is not functional:
                raise
            if not isinstance(self._get_law_params().get(name), list | np.ndarray):
                raise
            raise self._get_unshaped_error(name) from error
        stated = prepared._get_stated_terms(settings)
        if self._get_within() is not None:
            stated = [item for law in stated for item in self._get_energy_forces(law, functional, time)]
        laws: list[BaseTerm] = []
        for law in stated:
            if not isinstance(law, BaseTerm):
                laws.append(law)
                continue
            rule = self._get_rule(law, roles, functional, inputs)
            laws.append(rule if rule is not None else self._get_law_in_states(law, time, functions))
        return laws

    def _get_energy_forces(
        self,
        law: BaseTerm,
        namespace: SimpleNamespace,
        time: Expression,
    ) -> list[BaseTerm]:
        """Return the forces of a pair energy on both members, or the law itself.

        A `StaticLaw(objective=V)` of an interaction that runs for pairs is the energy of the pair, not an objective to
        minimise. Each member feels the force `-dV/dx` on its position `x`, divided by its mass `m` when it has one,
        as the second derivative of `x`, such as
        `DynamicLaw(target=s.get_value('beads.x', order=2, at='first'), rate=-dV/dx_first / m_first)`.

        Args:
            law:
                The law the interaction states for a pair.

            namespace:
                The namespace of the pair, with the members `first` and `second`.

            time:
                The symbol of the time.

        Returns:
            laws:
                The forces on both members for a pair energy, or a list of the law itself.

        Raises:
            ValidationError:
                The pair energy names targets or controls.
        """
        if not isinstance(law, ObjectiveTerm):
            return [law]
        if law.targets is not None or law.controls is not None:
            error_msg = (
                f'The pair energy of {self.label!r} names values in `over`. A pair energy acts on the positions of '
                'both members, such as `StaticLaw(objective=4 * (r**-12 - r**-6))`.'
            )
            raise ValidationError(error_msg)
        energy = SR(law.value)
        position = str(self._get_argument('position') or 'x')
        forces: list[BaseTerm] = []
        for role in (self._get_role('first'), self._get_role('second')):
            member = getattr(namespace, role)
            x = getattr(member, position)
            mass = getattr(member, 'm', 1)
            force = vector(SR, [-self._get_energy_partial(energy, component) / mass for component in x])
            forces.append(RateTerm(x.diff(time, 2), force))
        return forces

    @staticmethod
    def _get_energy_partial(value: Expression, component: Expression) -> Expression:
        """Return the partial derivative of a value along a function of time.

        The function is a component of a position, such as `x_0(t)`.
        """
        dummy = SR.symbol()
        return SR(value.subs({component: dummy}).diff(dummy).subs({dummy: component}))

    def _get_unshaped_error(self, name: str) -> ConstantShapeError:
        """Return the error of an array argument the laws read but no group shapes.

        An array argument is a constant when it is a vector, a square matrix of 2 or 3 rows, or an array with one axis
        per role whose group has as many members, such as the interaction matrix of the species of a community.
        """
        shape = np.shape(np.asarray(self._get_law_params()[name], dtype=object))
        error_msg = (
            f'{self.label}.{name} is an array of shape {shape}, which no group that {self.label} names shapes. Give '
            'a vector, a square matrix of 2 or 3 rows, or one axis per label argument whose group has as many members.'
        )
        return ConstantShapeError(error_msg)

    def _get_rule(
        self,
        law: BaseTerm,
        roles: Mapping[str, object],
        system: SimpleNamespace,
        inputs: SimpleNamespace,
    ) -> UpdateTerm | None:
        """Return the rule of agents or of the system that an update law states, or `None`.

        An update law whose target is a bound group, such as `DynamicLaw(target=s.get_value('herd'), update=move)`, is
        an agent rule: its value is a function `move(agent, system)` that reads and changes one member, and every member
        runs it at each step. An update law whose target is the namespace of the interaction itself, such as
        `DynamicLaw(target=s, update=brake)`, is a rule of the whole system: its value is a function `brake(system)`
        that runs once per step after the agents' rules. The rule targets what the engine passed, the namespace of the
        role or the namespace itself, so the engine knows the role whose members run it.

        Args:
            law:
                The law the interaction states.

            roles:
                The value every role binds, by the name of the role.

            system:
                The namespace of the interaction itself.

            inputs:
                The namespace the engine passed, whose entries the roles bind.

        Returns:
            rule:
                The update law of the rule on the namespace the engine passed, or `None` for a law that states none.

        Raises:
            ValidationError:
                The target is a group but the value is no function of an agent and the system, the target is the
                namespace of the interaction but the value is no function of the system, or the target is a namespace
                that no role binds.
        """
        if not isinstance(law, UpdateTerm) or not isinstance(law.target, SimpleNamespace):
            return None
        if law.target is system:
            rule = law.value
            if not callable(rule):
                error_msg = (
                    f'The update law of {self.label!r} on the whole system has the value {rule!r}. A rule of the '
                    'system is a function of the system, such as def brake(system): ...'
                )
                raise ValidationError(error_msg)
            return replace(law, target=inputs)
        role = next((name for name, item in roles.items() if item is law.target), None)
        if role is None:
            error_msg = (
                f'An update law of {self.label!r} targets {law.target!r}, which is no group it names. A rule targets '
                "the group read by path, such as DynamicLaw(target=s.get_value('herd'), update=move)."
            )
            raise ValidationError(error_msg)
        rule = law.value
        if not callable(rule):
            error_msg = (
                f'The update law of {self.label!r} on the group {role!r} has the value {rule!r}. A rule is a '
                'function of one agent and the system, such as def move(agent, system): agent.x += 1.'
            )
            raise ValidationError(error_msg)
        return replace(law, target=getattr(inputs, role))

    def _prepare_in(self, context: BaseSpace | SimpleNamespace | None = None) -> Self:
        """Check the interaction, and set its laws in `laws_` on a namespace.

        The engine prepares a copy of the interaction on the namespace of every binding of its roles. Only a namespace
        reaches the hook `_prepare`, so a subclass reads its roles, the time, and its constants there. On the space
        of its system, or on nothing, the interaction checks its arguments and learns no laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names, the space of the system, or `None`.

        Returns:
            self:
                The prepared interaction.

        Raises:
            SpaceError:
                A variant needs a kind of space the system does not have.
            ValidationError:
                An argument is invalid, named in the message.
        """
        if isinstance(context, SimpleNamespace):
            if not hasattr(context, VALUE_READER):
                setattr(context, VALUE_READER, functools.partial(self._get_value_of, context))
            super()._prepare_in(context)
            self._check_laws(context)
            self._gate = self._get_member_gate(context)
            return self
        self._prepare_on(context)
        return self

    def _get_member_gate(self, namespace: SimpleNamespace) -> Expression | None:
        """Return the product of the activities of the members the laws read, or `None`.

        An interaction that reads one member of a group that can lose members, such as `nodes[12]`, ends when that
        member is removed, so its laws hold only while every such member is active.
        """
        gate: Expression | None = None
        if not self._ends_with_members:
            return gate
        for head, member, at in self._get_read_paths():
            if member is None or at is not None:
                continue
            try:
                active = self._get_value_of(namespace, f'{head}.{ACTIVE}', member=member)
            except (AttributeError, LabelError):
                continue
            gate = cast(Expression, active) if gate is None else gate * active
        return gate

    def _get_gated_term(self, term: BaseTerm, gate: Expression) -> BaseTerm:
        """Return a term that holds only while the gate is one, or else keeps still."""
        if isinstance(term, RateTerm):
            return replace(term, value=gate * term.value)
        if isinstance(term, JumpTerm) and term.rate is not None:
            return replace(term, rate=gate * term.rate)
        if isinstance(term, UpdateTerm) and term.increment:
            return replace(term, value=gate * term.value)
        if isinstance(term, UpdateTerm) and isinstance(term.target, Expression):
            return replace(term, value=gate * term.value + (1 - gate) * term.target)
        return term

    def _get_stated_terms(self, settings: Mapping[str, Mapping[str, object]] | None = None) -> list[BaseTerm]:
        """Return the laws of a prepared interaction, each lowered into its terms."""
        terms = [
            term
            for law in self.laws_
            for term in (law._get_terms() if isinstance(law, DynamicLaw | StaticLaw) else [law])
        ]
        gate = self._gate
        if gate is not None:
            terms = [self._get_gated_term(term, gate) if isinstance(term, BaseTerm) else term for term in terms]
        if request := self._get_request_settings():
            terms = [self._get_requested_term(term, request) if isinstance(term, BaseTerm) else term for term in terms]
        if not settings:
            return terms
        return [self._get_set_term(term, settings) if isinstance(term, BaseTerm) else term for term in terms]

    def _get_placeholder_roles(self) -> dict[str, str]:
        """Return the roles of the groups of the members jumps draw or create, by name."""
        return {}

    @staticmethod
    def _get_placeholder(name: str, namespace: SimpleNamespace, degree: Expression) -> SimpleNamespace:
        """Return the namespace of a member a jump creates, or of an end it draws."""
        if name == 'created':
            return _Created(**vars(namespace))
        values = {key: value for key, value in vars(namespace).items() if key != 'other'}
        other = _Placeholder(
            **{key: SR.var(f'drawn__other__{key}') for key, value in values.items() if isinstance(value, Expression)},
        )
        return _Drawn(**values, **({} if 'degree' in values else {'degree': degree}), other=other)

    def _get_request_settings(self) -> dict[str, object]:
        """Return the settings of the network changes every law of the interaction fires."""
        return {}

    @staticmethod
    def _get_requested_term(term: BaseTerm, request: Mapping[str, object]) -> BaseTerm:
        """Return a term that changes a network, with the settings of its interaction."""
        if not isinstance(term, JumpTerm | UpdateTerm) or term.request is None:
            return term
        return replace(term, request_params={**request, **dict(term.request_params or {})})

    @staticmethod
    def _get_set_term(term: BaseTerm, settings: Mapping[str, Mapping[str, object]]) -> BaseTerm:
        """Return a term with the run settings its solver gives its label."""
        label = term._get_fields().get('label')
        given = settings.get(label) if isinstance(label, str) else None
        if not given:
            return term
        names = {item.name for item in dataclass_fields(term)}
        changed = {name: value for name, value in given.items() if name in names}
        return replace(term, **changed) if changed else term

    def _check_jump_counts(self, law: DynamicLaw, context: SimpleNamespace) -> None:
        """Raise an error for a count whose member no role of the interaction binds."""
        roles = [value for value in vars(context).values() if isinstance(value, SimpleNamespace)]
        jumps = dict(law.get_params(deep=False)['jumps'] or {})
        for name, jump in jumps.items():
            change = jump.get('change')
            for key in change if isinstance(change, Mapping) else ():
                members = (
                    key.members if isinstance(key, _Count) else (key.source, key.to) if isinstance(key, _Links) else ()
                )
                if not all(
                    isinstance(member, _Placeholder) or any(member is role for role in roles) for member in members
                ):
                    error_msg = (
                        f'The jump {name!r} changes the count of a {key.kind} whose member the interaction '
                        f"{self.label!r} does not read. Name the member by path, such as `s.get_value('herd')`, not "
                        'one of its neighbours.'
                    )
                    raise ValidationError(error_msg)

    def _check_laws(self, context: SimpleNamespace) -> None:
        """Check the fields of every law the interaction states."""
        for law in self.laws_:
            if not isinstance(law, DynamicLaw | StaticLaw):
                continue
            try:
                if isinstance(law, DynamicLaw):
                    law.roles_ = context
                law._check()
                if isinstance(law, DynamicLaw):
                    self._check_jump_counts(law, context)
            except ValidationError as error:
                error_msg = f'{error} It is a law of the interaction {self.label!r}.'
                raise ValidationError(error_msg) from error

    def _prepare_on(self, space: BaseSpace | SimpleNamespace | None) -> None:
        """Check the interaction on the space of its system.

        It learns no laws and sets no attribute, since only a namespace of a binding prepares an interaction.
        """
        self._check()
        self._check_space(space if isinstance(space, BaseSpace) else None)

    def _get_binding(self, role: str) -> object:
        """Return what a role binds, such as the label of an element.

        It is the argument of the same name, such as `target='ball'`.

        Args:
            role:
                The name of the role.

        Returns:
            binding:
                The label, labels, or entries the role binds, or `None` when it binds nothing.
        """
        participants = {self._get_participant_role(label): label for label in self._get_participants()}
        if role in participants:
            return participants[role]
        return self.get_params(deep=False).get(role)

    def _get_role(self, role: str) -> str:
        """Return the role a subclass binds in place of a role of its general interaction.

        It returns the name of the role.

        Args:
            role:
                The name of the role in the general interaction, such as `'source'` or `'target'`.

        Returns:
            name:
                The name of the role of the subclass, the role itself by default.
        """
        return role

    def _get_member(self, namespace: SimpleNamespace, role: str) -> SimpleNamespace:
        """Return the namespace of the element bound to a role of the general interaction.

        The role is read under its subclass name.

        Args:
            namespace:
                The namespace of the symbols the laws can use.

            role:
                The name of the role in the general interaction, such as `'source'` or `'target'`.

        Returns:
            member:
                The namespace bound to the name `_get_role` returns for the role.
        """
        member: SimpleNamespace = getattr(namespace, self._get_role(role))
        return member

    def _get_constant(self, name: str) -> str:
        """Return the constant a subclass reads in place of a general one.

        It returns the name of the constant that the subclass reads in place of a constant of its general interaction.

        Args:
            name:
                The name of the constant in the general interaction, such as `'probability'`.

        Returns:
            constant:
                The name of the constant of the subclass, the name itself by default.
        """
        return name

    def _declares(self, name: str) -> bool:
        """Return whether the class declares a name as a constant."""
        return isinstance(type(self)._get_annotated_declarations().get(name), _Constant)

    def _get_constant_value(self, name: str, system: SystemViewProtocol) -> float:
        """Return the value of a constant in an agent form.

        It is the plain attribute when the class does not declare the constant.

        Args:
            name:
                The name of the constant in the general interaction.

            system:
                The system view of the interaction.

        Returns:
            value:
                The value of the constant of the system, or of the attribute of the interaction.
        """
        constant = self._get_constant(name)
        if self._declares(constant):
            return system.get_constant(constant)
        return float(cast('float', self._get_law_param(constant)))

    def _get_constant_symbol(self, name: str, namespace: SimpleNamespace) -> object:
        """Return the symbol of a constant in a symbolic form.

        It is the plain attribute when the class does not declare the constant.

        Args:
            name:
                The name of the constant in the general interaction.

            namespace:
                The namespace of the symbols the laws can use.

        Returns:
            symbol:
                The symbol of the constant in the namespace, read also when a component other than the interaction
                declares it, or else the value of the attribute of the interaction.
        """
        constant = self._get_constant(name)
        if self._declares(constant) or constant in vars(namespace):
            return vars(namespace)[constant]
        return self._get_law_param(constant)

    def _check_variant(
        self,
        name: str,
        value: object,
        values: Collection[object],
        *,
        functions: bool = False,
        custom: bool = False,
    ) -> None:
        """Raise an error for a variant that is none of the values it takes.

        The variant is none of its named values, no function when it takes one, and no frozen dataclass when it takes
        one that a subclass handles.

        Args:
            name:
                The name of the variant argument, such as `'pairing'`.

            value:
                The value of the variant argument.

            values:
                The named values of the variant.

            functions:
                Whether the variant takes a function.

            custom:
                Whether the variant takes a frozen dataclass that a subclass handles, such as a rule of its own.

        Raises:
            ValidationError:
                The value is none of the named values and none of the other values the variant takes.
        """
        dataclass = custom and is_dataclass(value) and not isinstance(value, type)
        if dataclass or (functions and callable(value)) or any(value == item for item in values):
            return
        accepted = [*(repr(str(item)) for item in values), *(['a function'] if functions else [])]
        handled = ', or a frozen dataclass that a subclass handles' if custom else ''
        error_msg = f'Unknown {name} {value!r} of {self.label!r}. Use one of {", ".join(accepted)}{handled}.'
        raise ValidationError(error_msg)

    def _get_variant_error(self, value: object, name: str, method: str) -> ValidationError:
        """Return the error for a value of a variant that no subclass runs.

        Args:
            value:
                The value of the variant argument.

            name:
                The name of the variant argument, such as `'rule'`.

            method:
                The private method a subclass overrides to run the value.

        Returns:
            error:
                The error that names the variant and the method.
        """
        error_msg = (
            f'{type(self).__name__} {self.label!r} cannot run the {name} {value!r}. Write a subclass whose method '
            f'`{method}` runs it.'
        )
        return ValidationError(error_msg)

    def _check_option_params(
        self,
        name: str,
        params: object,
        option: str,
        value: object,
        keys: Collection[str],
    ) -> None:
        """Raise an error for option settings that are no dict or hold an unknown key.

        The settings `None` take the defaults of the option.

        Args:
            name:
                The name of the argument of the settings, such as `'rule_params'`.

            params:
                The settings, or `None`.

            option:
                The name of the option, such as `'rule'`.

            value:
                The chosen value of the option, such as `'stable'`.

            keys:
                The keys of the settings the chosen value takes.

        Raises:
            ValidationError:
                The settings are no dict or hold an unknown key.
        """
        params = {} if params is None else params
        if not isinstance(params, Mapping):
            error_msg = f'The {name} of {self.label!r} are {params!r}. Give a dict of the settings of the {option}.'
            raise ValidationError(error_msg)
        for key in params:
            if key not in keys:
                error_msg = (
                    f'Unknown key {key!r} in the {name} of {self.label!r}. The {option} {value!r} takes '
                    f'{", ".join(map(repr, keys)) or "no settings"}.'
                )
                raise ValidationError(error_msg)

    def _read_constant(self, context: SimpleNamespace, path: str) -> object:
        """Return the constant of another interaction that a path names.

        The laws read it as `s.<label>.<name>`. A reusable interaction takes the path of a value another interaction of
        its system holds, such as `'suspension.m1'` for a mass that a spring damper holds, so the value lives in one
        place. The system checks the label and the name when it is prepared, as it checks every read of its namespace.

        Args:
            context:
                The namespace of the laws of the interaction.

            path:
                The label of the other interaction and the name of its constant, such as `'suspension.m1'`.

        Returns:
            value:
                The symbol of the constant.

        Raises:
            LabelError:
                The path is not a label and a name joined by one dot.
        """
        label, dot, name = path.partition('.')
        if not (dot and label and name) or '.' in name:
            error_msg = (
                f'Interaction {self.label!r} reads the constant {path!r} of another interaction. Name it as '
                "'<interaction>.<name>', such as 'suspension.m1'."
            )
            raise LabelError(error_msg)
        return getattr(getattr(context, label), name)

    def _update_agents[T](
        self,
        system: SystemViewProtocol,
        schedule: str,
        get_next: Callable[[AgentViewProtocol, SystemViewProtocol], T],
        set_next: Callable[[AgentViewProtocol, T], None],
    ) -> None:
        """Set the next value of every agent of the target by the schedule.

        The agents update all at once or one after the other.

        Args:
            system:
                The system view of the interaction.

            schedule:
                `'synchronous'` for every agent from the values at the start of the rule, or `'sequential'` or
                `'random-sequential'` for one agent after the other, in their order or in a new random order, each
                reading the values the agents before it set.

            get_next:
                The function of an agent and the system view that returns its next value.

            set_next:
                The function that sets the next value of an agent.
        """
        agents = list(system.get_agents(self._get_role('target')))
        if schedule == 'synchronous':
            values = [get_next(agent, system) for agent in agents]
            for agent, value in zip(agents, values, strict=True):
                set_next(agent, value)
            return
        order = system.random_state.permutation(len(agents)) if schedule == 'random-sequential' else range(len(agents))
        for index in order:
            agent = agents[int(index)]
            if agent.alive:
                set_next(agent, get_next(agent, system))

    def _pick_best(self, scores: npt.ArrayLike, ties: str, system: SystemViewProtocol) -> int:
        """Return the position of the largest score.

        It is the first one or one drawn uniformly among ties.

        Args:
            scores:
                The scores of the options, in their order.

            ties:
                `'first'` for the first of the largest scores, or `'random'` for one of them drawn uniformly.

            system:
                The system view of the interaction, whose random stream draws among ties.

        Returns:
            position:
                The position of the chosen option.
        """
        values = np.asarray(scores, dtype=float)
        best = np.flatnonzero(values == values.max())
        if ties == 'first':
            return int(best[0])
        return int(best[int(system.random_state.integers(len(best)))])

    def _check_processes(self) -> None:
        """Raise an error for a role of Wiener processes that binds no valid tuple.

        The tuple is `(label, dimension, covariance)`.

        A role annotated with `WienerProcess`, or declared with `role(noise=True)`, binds a set of Wiener processes,
        such as `noise=('market', 2, None)`, so a path such as `'market'` binds nothing. The label is a string and the
        dimension a positive whole number.

        Raises:
            RoleError:
                A role of Wiener processes binds a value that is no tuple of three items, a label that is no string, or
                a dimension that is no positive whole number.
        """
        for name, declaration in self._get_annotated_declarations().items():
            if not isinstance(declaration, _RoleBinding) or not declaration.noise:
                continue
            value = self._get_binding(name)
            if value is None:
                continue
            if not isinstance(value, tuple) or len(value) != WIENER_SIZE:
                error_msg = (
                    f'Interaction {self.label!r} sets its Wiener processes {name!r} to {value!r}. Give the '
                    f"tuple (label, dimension, covariance), such as {name}=('market', 1, None), and give one label to "
                    'several interactions to share the processes.'
                )
                raise RoleError(error_msg)
            label, dimension, _ = value
            if not isinstance(label, str):
                error_msg = (
                    f'Interaction {self.label!r} binds Wiener processes to {name!r} with the label {label!r}, which is '
                    'no string.'
                )
                raise RoleError(error_msg)
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
                error_msg = (
                    f'Interaction {self.label!r} binds the Wiener processes {label!r} to {name!r} with the dimension '
                    f'{dimension!r}. Give a positive whole number.'
                )
                raise RoleError(error_msg)

    def _check_states(self) -> None:
        """Raise an error for a type with states or controls without a shape.

        The type declares the states or the controls.
        """
        declarations = self._get_annotated_declarations()
        states = [name for name, declaration in declarations.items() if isinstance(declaration, _State)]
        controls = [
            name
            for name, declaration in declarations.items()
            if isinstance(declaration, _Constant) and declaration.control and declaration.shape is None
        ]
        if controls:
            error_msg = (
                f'{type(self).__name__} declares {", ".join(controls)} as controls, which change, but an '
                'interaction holds no values that change. Declare them on the element that holds them.'
            )
            raise ValidationError(error_msg)
        if states:
            error_msg = (
                f'{type(self).__name__} declares the states {", ".join(states)}, but an interaction holds no values '
                'that change. Put a value of a link, such as its weight, in an element on the edges of a network, '
                '`Element(..., space=network.get_cells("edges"))`.'
            )
            raise ValidationError(error_msg)

    def _check_grid(self, name: str, value: object, space: BaseSpace | None, alternative: str) -> None:
        """Raise an error for a variant that needs cells or nodes in a continuous space.

        The variant needs the cells of a grid or the nodes of a network.

        Args:
            name:
                The name of the variant argument, such as `'pairing'`.

            value:
                The value of the variant argument.

            space:
                The space of the system.

            alternative:
                The variant or argument that runs in a continuous space.

        Raises:
            SpaceError:
                The space is continuous.
        """
        if not isinstance(space, ContinuousSpace):
            return
        error_msg = (
            f'The {name} {value!r} of {self.label!r} needs the cells of a grid or the nodes of a network, but the '
            f'system has a continuous space. Use {alternative}.'
        )
        raise SpaceError(error_msg)

    def _check_partners(self, candidates: object, space: BaseSpace | None) -> None:
        """Raise an error for candidate partners among cells or nodes.

        The error is for a continuous space.
        """
        if isinstance(candidates, str) and candidates in GRID_CANDIDATES:
            self._check_grid('candidates', candidates, space, 'a radius, `candidates=<radius>`')

    @classmethod
    def _get_law_classes(cls) -> tuple[type[BaseTerm], ...]:
        """Return the law classes the class lists.

        There are none when no class lists them.
        """
        for klass in cls.__mro__:
            if '_law_classes' in vars(klass):
                classes: tuple[type[BaseTerm], ...] = vars(klass)['_law_classes']
                return classes
        return ()

    @classmethod
    def _get_state_arguments(cls, role: _RoleBinding) -> tuple[str, ...]:
        """Return the arguments that name the states a role of one element reads.

        They follow from the type hints.

        Such an argument holds names of states, such as `states: tuple[str, ...]`, which may name derivatives with
        primes, such as `("x", "x'")`. A role of several elements or of Wiener processes reads none.
        """
        if role.variadic or role.noise:
            return ()
        return cls._get_state_name_arguments()

    @classmethod
    @functools.cache
    def _get_state_name_arguments(cls) -> tuple[str, ...]:
        """Return the arguments whose type hints hold names of states, read once per class."""
        hints = inspect.signature(cls.__init__, eval_str=True).parameters.items()
        return tuple(name for name, argument in hints if cls._is_state_names(argument.annotation))

    @classmethod
    def _is_state_names(cls, annotation: object) -> bool:
        """Return whether a type hint holds names of states, as `tuple[str, ...]` does."""
        hint = cls._get_annotated(annotation)
        origin, args = get_origin(hint), get_args(hint)
        if origin is Union or origin is UnionType:
            return any(cls._is_state_names(arg) for arg in args)
        return origin is tuple and args == (str, Ellipsis)

    def _get_values_named(self, role: str) -> tuple[str, ...]:
        """Return the names of the values the laws read of the components of a role."""
        bound = self._get_law_params().get(role)
        items = bound if isinstance(bound, list | tuple) else ()
        labels = {bound} if isinstance(bound, str) else {item for item in items if isinstance(item, str)}
        return tuple(dict.fromkeys(name for label, name in self._get_read_values() if label in labels))

    def _get_state_names(self, names: Sequence[str]) -> tuple[str, ...]:
        """Return the states that declared names mean.

        They are the names an argument holds, or else the names themselves.
        """
        found: list[str] = []
        for name in names:
            value = self._get_law_params().get(name, name)
            if isinstance(value, str):
                found.append(value)
            elif isinstance(value, Mapping | list | tuple):
                found += [item for item in value if isinstance(item, str)]
        return tuple(dict.fromkeys(found))

    def _runs_on_edges(self) -> bool:
        """Return whether the laws run once per edge of a network, false by default."""
        return False

    def _runs_on_hyperedges(self) -> bool:
        """Return whether the laws run once per hyperedge of a network, false by default."""
        return False

    def _get_hyperedge_size(self) -> int | None:
        """Return the size of the hyperedges the laws run on, or `None` for every size."""
        return None

    def _get_layer(self) -> str | None:
        """Return the layer of the network the laws run along, or `None` for its graph."""
        return None

    def _get_within(self) -> BaseNeighborhood | None:
        """Return the neighbourhood of the pairs the laws run for, or `None` for no pairs."""
        return None

    def _get_grouping(self) -> tuple[str, int, str] | None:
        """Return the kind, size, and reduction of the groups the laws run on, or `None`."""
        return None

    def _check_space(self, space: BaseSpace | None) -> None:
        """Raise an error for a variant the space of the system cannot run.

        There is none by default.

        Args:
            space:
                The space of the system, or `None`.
        """

    def _check(self) -> None:
        """Raise an error for a declaration or an argument the interaction cannot take.

        It checks the label, the declarations, the states and the roles of Wiener processes. A subclass checks its
        own arguments after `super()._check()`, which `prepare` calls on every context before a namespace reaches
        `_prepare`.

        Raises:
            ValidationError:
                The type declares states, or an argument is invalid, named in the message.
        """
        super()._check()
        self._check_states()
        self._check_processes()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Start the laws of a binding.

        A subclass sets its laws in `laws_`, reading the roles, the time `t`, and the constants from the namespace.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: Sequence[BaseTerm] = []

    def get_requirements(self) -> RequirementsResult:
        """Return what the interaction needs.

        It needs the element kinds and states of its roles. The times and spaces of its laws are in their tags.

        Returns:
            requirements:
                The roles by name, with the states each reads for the values of this interaction, and the law classes
                the class lists.

        Examples:
            >>> from skcomplex.systems import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> class GrowthInteraction(Interaction):
            ...     def __init__(self, label: str, target: str = 'rabbits') -> None:
            ...         super().__init__(label)
            ...         self.target = target
            ...     def _prepare(self, s):
            ...         self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.n', order=1), rate=1.0)]
            >>> GrowthInteraction('growth').get_requirements().roles['target']['states']
            ('n',)
        """
        laws = self._get_law_classes()
        roles = {
            name: declaration
            for name, declaration in self._get_own_declarations().items()
            if isinstance(declaration, _RoleBinding)
        }
        return RequirementsResult(
            roles={
                name: self._get_fields_of(
                    replace(
                        declaration,
                        states=self._get_state_names(
                            declaration.states
                            or tuple(item for item in self._get_state_arguments(declaration) if item not in roles),
                        )
                        or self._get_values_named(name),
                    ),
                )
                for name, declaration in roles.items()
            },
            laws=laws,
        )
