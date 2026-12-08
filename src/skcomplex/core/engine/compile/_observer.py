"""Give the values of the observables that laws read at the current state."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace
from types import SimpleNamespace

from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement

from ...base import BaseConfig
from ...components.interactions import BaseInteraction
from ...components.laws.utils import reduction
from ...errors import ValidationError
from ...types import Observable
from .._enums import ReadKind
from .._utils import binding_of, vector
from ..problems import BaseProblem, Problem
from ..problems._reference import Reference
from ._compilation import _Block, _Declarations, _Node
from ._observables import Declared, ObservableEvaluator


class Observer(BaseConfig[None, tuple[_Node, object]]):
    """An observer that gives the values of the observables that laws read.

    A law may read an observable of the system, such as the mean opinion of a crowd that pulls every person towards it.
    The observer evaluates every such observable once, from the states and parameters of the system, and gives the law
    the symbols of its value. It serves the mean field of a crowd, the total demand of a market, and the order of a
    flock.

    Read more in the user guide, under Observe.

    Args:
        declarations:
            The declarations of the components of the system.

        live:
            The scope and the observable of every observable that laws read at the current state, by path.

    Attributes:
        values_:
            The value of every evaluated observable with the references of the symbols it reads, by path.

        observed_:
            The namespace the expression of the observable the last run's role binds to reads, with the value every
            symbol of it stands for, or `None` for a role bound to no live observable.

    See Also:
        ObservableEvaluator: Computes the observables a run records.

    Examples:
        >>> from skcomplex.core.engine.compile._observer import Observer
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
        >>> compilation = PassCompiler().prepare(LotkaVolterraSystem()).compilation_
        >>> Observer(compilation.layout, {}).prepare().values_
        {}
    """

    values_: dict[str, tuple[object, dict[Expression, Reference]]]
    observed_: tuple[SimpleNamespace, dict[Expression, Reference]] | None

    def __init__(self, declarations: _Declarations, live: Declared) -> None:
        self.declarations = declarations
        self.live = live

    def _prepare(self, context: None) -> None:
        """Start with no observable evaluated.

        Args:
            context:
                Nothing: the observer serves its declarations.
        """
        self.values_ = {}

    def _apply(self, inputs: tuple[_Node, object] | None) -> None:
        """Set the namespace of the observable a role binds to.

        It is `None` for a role bound to no live observable.

        Args:
            inputs:
                The component that holds the role and the label the role binds to.

        Raises:
            ValidationError:
                No component and label are passed.
        """
        if inputs is None:
            error_msg = 'An observer runs on a component and the label its role binds to. Pass them to `apply`.'
            raise ValidationError(error_msg)
        node, label = inputs
        path = f'{node.scope}{label}' if isinstance(label, str) else None
        if path not in self.live:
            self.observed_ = None
            return
        scope, observable = self.live[path]
        value, references = self._get_value(path, scope, observable)
        self.observed_ = SimpleNamespace(value=value), dict(references)

    def _get_system_value(
        self,
        path: str,
        scope: str,
        observable: Observable,
    ) -> tuple[object, dict[Expression, Reference]]:
        """Return an expression of the symbols of a system's elements.

        Earlier observables are read by label.
        """
        namespace, references = self._get_scalars(scope)
        for other, (other_scope, earlier) in self.live.items():
            if other == path:
                break
            if other_scope == scope:
                value, other_references = self._get_value(other, other_scope, earlier)
                setattr(namespace, earlier.label, value)
                references.update(other_references)
        return self._get_value_of(observable.expression, namespace, self.declarations.time), references

    def _get_scalars(self, scope: str, group: str | None = None) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of the single elements and interactions of a system.

        The references of its symbols come with it. The namespace nests them by their dotted names and holds the time
        `t`. For the members of a group it also holds the parameters per member of the interactions whose role binds the
        group, read per member, so `s.growth.r` of one member is its own rate.
        """
        prefix = f'{scope}/' if scope else ''
        items: dict[str, object] = {}
        references: dict[Expression, Reference] = {}
        for block in self.declarations.blocks.values():
            per_member = self._get_member_parameters(block, group) if group is not None else ()
            for variable, entry in block.entries.items():
                if (entry.members is None or variable in per_member) and entry.name.startswith(prefix):
                    items[entry.name[len(prefix) :]] = block.symbols[variable]
                    source = ReadKind.MEMBER if variable in per_member else None
                    references.update(
                        {
                            item: (
                                block.references[item]
                                if source is None
                                else replace(block.references[item], source=source)
                            )
                            for item in Problem.get_real_components_of(block.symbols[variable])
                        },
                    )
        return BaseProblem._get_tree(items, t=self.declarations.time), references

    @staticmethod
    def _get_member_parameters(block: _Block, group: str) -> tuple[str, ...]:
        """Return the parameters per member of an interaction whose role binds a group.

        They are the parameters shaped by one role, such as `r` of `PerMember('target')`, whose role binds the group.
        """
        component = block.node.component
        if not isinstance(component, BaseInteraction):
            return ()
        names = []
        for name, fields in component.get_declarations().items():
            shape = fields.get('shape') or ()
            role = str(shape[0]) if fields['kind'] == 'parameter' and len(shape) == 1 else None
            if (
                role is not None
                and name in block.entries
                and f'{block.node.scope}{binding_of(component, role)}' == group
            ):
                names.append(name)
        return tuple(names)

    def _get_value(
        self,
        path: str,
        scope: str,
        observable: Observable,
    ) -> tuple[object, dict[Expression, Reference]]:
        """Return the value of an observable with the references of the symbols it reads."""
        if path in self.values_:
            return self.values_[path]
        if observable.group is None:
            self.values_[path] = self._get_system_value(path, scope, observable)
            return self.values_[path]
        block = self.declarations.blocks[ObservableEvaluator._join(scope, observable.group)]
        source = self._get_source_of(block)
        system, references = self._get_scalars(scope, block.node.path)
        references.update({item: replace(reference, source=source) for item, reference in block.references.items()})
        value = self._get_reduced_value(path, observable, block, system)
        self.values_[path] = (value, references)
        return self.values_[path]

    @staticmethod
    def _get_value_of(expression: object, namespace: SimpleNamespace, time: Expression) -> object:
        """Return the value of an expression, reading its symbols as functions of time.

        A derivative such as `x.diff(t)` is the derivative of the state `x`, as in a law.
        """
        if not callable(expression):
            return expression
        functions: dict[str, Expression] = {}
        value = expression(BaseInteraction._get_functional(namespace, time, functions))
        return BaseInteraction._get_translated(value, time, functions, False)

    @staticmethod
    def _get_source_of(block: _Block) -> ReadKind:
        """Return how laws read the variables of a block from outside it.

        A group is read per member.
        """
        return ReadKind.MEMBER if block.node.members is not None else ReadKind.SINGLE

    @staticmethod
    def _get_namespace_of(block: _Block) -> SimpleNamespace:
        """Return the namespace of the variables of a block.

        Per-entry parameters and tensor states are tuples.
        """
        symbols: dict[str, object] = {}
        for name, value in block.symbols.items():
            entry = block.entries.get(name)
            if entry is not None and entry.tensor is not None:
                symbols[name] = entry.tensor.get_matrix_of(value)
            else:
                symbols[name] = tuple(value) if name in block.per else value
        return SimpleNamespace(**symbols)

    @staticmethod
    def _get_reduced_value(path: str, observable: Observable, block: _Block, system: SimpleNamespace) -> object:
        """Return an observable that reduces a group over its member symbols.

        The expression of one member reads its states as functions of the time `system.t`, so it may read their
        derivatives, such as the mean of `x.diff(t)` over the agents. It reads the namespace `system` of the single
        elements and interactions beside the values of the member, which hide a component of the same name.
        """
        time = system.t
        namespace = Observer._get_namespace_of(block)
        if observable.kind == 'count':
            return reduction(1, kind='count', over=namespace)
        if observable.variable is not None:
            if observable.variable not in block.symbols:
                error_msg = (
                    f'Observable {path} reduces {observable.variable}, which {block.node.path} does not declare.'
                )
                raise ValidationError(error_msg)
            value: object = block.symbols[observable.variable]
        elif observable.expression is None:
            error_msg = f'Observable {path} reduces {block.node.path} with {observable.kind!r} but names no variable.'
            raise ValidationError(error_msg)
        else:
            member = SimpleNamespace(**{**vars(system), **vars(namespace)})
            value = Observer._get_value_of(observable.expression, member, time)
        kind = str(observable.kind)
        if isinstance(value, FreeModuleElement):
            return vector(reduction(item, kind, over=namespace) for item in value)
        return reduction(value, kind, over=namespace)
