"""Compile the observables of a system into one evaluator."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Self, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, I, function
from sage.modules.free_module_element import FreeModuleElement

from ...components.interactions import BaseInteraction
from ...components.laws.utils import local_operator
from ...components.laws.utils._history import derivative
from ...components.laws.utils._local_operators import has_operator
from ...components.types import AgentViewProtocol
from ...enums import FormKind, VariableKind
from ...errors import ValidationError
from ...types import AnyArray, Array, Declaration, Indices, Observable
from .._enums import ReadKind
from .._utils import binding_of, bound_labels, declarations_of, symbol, symbols_of, vector
from ..problems import BaseProblem, Entry, Problem, RunState
from ..problems._composite_system import CompositeSystem
from ..problems._declared_element import DeclaredElement
from ..problems._drive_kernel import DriveKernel
from ..problems._expression_printer import ExpressionPrinter
from ..problems._law_kernel import LawKernel
from ..problems._layout import Layout
from ..problems._neighborhood_kernel import _ReductionSchedule
from ..problems._operator_kernel import OperatorKernel
from ..problems._operator_lowering import OperatorLowering
from ..problems._operator_problem import OperatorProblem
from ..problems._reduction_kernel import ReductionKernel, _Read
from ..problems._reference import Reference, _NeighborRead
from ..problems._transfer_network import _Recorded
from ..types import AgentsFunction, Declared, ObservableFunction
from ._base import BaseCompiler, BasePass
from ._compilation import ACTIVE, _Node
from ._complex import LowerComplexPass
from ._flows import TransferLowering
from ._member_reductions import _MemberReductions
from ._members import MemberLowering


@dataclass(frozen=True)
class _HeldReduction:
    """Reduction of a group that a co-simulation holds between synchronisation points.

    The co-simulation computes it at every synchronisation point and holds it until the next.
    """

    group: str
    reduce: str | Callable[[AnyArray], object]
    variables: tuple[str, ...] = ()
    symbols: tuple[Expression, ...] = ()
    argument: Expression | None = None
    condition: Expression | None = None

    @property
    def key(self) -> tuple[str, ...]:
        """Group, reduction, argument, and condition, which identify the reduction."""
        return (self.group, str(self.reduce), str(self.argument), str(self.condition))


class _HeldElement(DeclaredElement):
    """Element that holds the value of a held reduction in its state `value`.

    The state starts at zero.

    Laws of other partitions read this state.
    """

    def __init__(self, label: str, *, reduction: _HeldReduction | None = None) -> None:
        super().__init__(label)
        self.reduction = reduction

    def _declare_variables(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the state `value` the element holds, which starts at zero."""
        return {'value': (0.0, {'kind': 'state'})}


class ObservableEvaluator:
    """An evaluator that computes every observable of a problem from its values.

    An observable is a quantity a run records beside the states, such as the total size of a herd. Preparing turns every
    observable into a function, in the order they are declared, and `evaluate` computes them all from the time, the
    states, and the parameters. It records the mean wealth of traders, the total of a herd, and the order of a flock.

    Read more in the user guide, under Observe.

    Args:
        problem:
            The compiled problem.

    See Also:
        Observable: Names a quantity a run records.
        Observer: Gives the values of observables that laws read.

    Examples:
        >>> from skcomplex.core.engine.compile._observables import ObservableEvaluator
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 0.1},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x)])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> problem = system.prepare().simulate(horizon=0).problem
        >>> ObservableEvaluator(problem).prepare().evaluate(0.0, problem.initial_state, problem.initial_parameters)
        {}
    """

    @staticmethod
    def _get_role_paths(system: CompositeSystem, scope: str = '') -> set[str]:
        """Return the paths from the root of everything roles of a system tree bind to."""
        paths = set()
        for interaction in system.interactions:
            for name in declarations_of(interaction, VariableKind.ROLE):
                labels = bound_labels(binding_of(interaction, name))
                paths |= {f'{scope}/{label}' if scope else label for label in labels}
        for child in system.systems:
            paths |= ObservableEvaluator._get_role_paths(child, f'{scope}/{child.label}' if scope else child.label)
        return paths

    @staticmethod
    def _get_readers_of(problem: Problem, path: str) -> set[str]:
        """Return the paths that interactions reading an observable bind other roles to."""
        readers: set[str] = set()
        for interaction in problem.interactions:
            bound = [
                item for value in interaction.roles.values() for item in ([value] if isinstance(value, str) else value)
            ]
            if path in bound:
                readers |= set(bound) - {path}
        return readers

    @staticmethod
    def _copy_with_held_reductions(
        system: CompositeSystem,
        reductions: Sequence[_HeldReduction],
        scope: str = '',
    ) -> CompositeSystem:
        """Return a system tree that holds every reduction of agents in an element."""
        own = [reduction for reduction in reductions if reduction.group.rpartition('/')[0] == scope]
        children = [
            ObservableEvaluator._copy_with_held_reductions(
                child,
                reductions,
                ObservableEvaluator._join(scope, child.label),
            )
            for child in system.systems
        ]
        if not own and all(new is old for new, old in zip(children, system.systems, strict=True)):
            return system
        labels = (
            {element.label for element in system.elements}
            | {interaction.label for interaction in system.interactions}
            | {child.label for child in system.systems}
        )
        held = []
        for reduction in own:
            base = f'{reduction.group.rpartition("/")[2]}_{reduction.reduce}'
            label, index = base, 1
            while label in labels:
                label, index = f'{base}_{index}', index + 1
            labels.add(label)
            held.append(_HeldElement(label, reduction=reduction))
        copied = copy.copy(system)
        copied.elements = [*system.elements, *held]
        copied.systems = children
        return copied

    @staticmethod
    def _copy_with_held_observables(
        system: CompositeSystem,
        read: set[str],
        scope: str = '',
    ) -> tuple[CompositeSystem, list[str]]:
        """Return a system tree that also holds every observable in `read` in an element."""
        held: list[str] = []
        elements = []
        for observable in system.observables:
            path = f'{scope}/{observable.label}' if scope else observable.label
            if path not in read:
                continue
            if observable.group is None or observable.expression is not None:
                error_msg = (
                    f'A role binds to the observable {path}, which reads agents through an expression or an earlier '
                    'observable. Laws read observables of agents only when they reduce a variable or count the agents. '
                    'Declare it with `group` and `variable`.'
                )
                raise ValidationError(error_msg)
            variables = (observable.variable,) if observable.variable is not None else ()
            reduction = _HeldReduction(
                ObservableEvaluator._join(scope, observable.group),
                observable.kind,
                variables,
            )
            elements.append(_HeldElement(observable.label, reduction=reduction))
            held.append(path)
        children = []
        for child in system.systems:
            new_child, child_held = ObservableEvaluator._copy_with_held_observables(
                child,
                read,
                f'{scope}/{child.label}' if scope else child.label,
            )
            children.append(new_child)
            held += child_held
        if not held:
            return system, held
        copied = copy.copy(system)
        copied.elements = [*system.elements, *elements]
        copied.systems = children
        return copied, held

    @staticmethod
    def _get_held_observables(system: CompositeSystem, nodes: list[_Node]) -> set[str]:
        """Return the paths of the observables read only at synchronisation points."""
        lowerable = ObservableEvaluator._get_lowerable_observables(system, nodes)
        declared = {
            ObservableEvaluator._join(scope, observable.label)
            for scope, observable in BaseCompiler._get_observables_of(system)
        }
        return (ObservableEvaluator._get_role_paths(system) & declared) - set(lowerable)

    @staticmethod
    def _check_held_reads(problem: Problem, held: list[str]) -> None:
        """Raise an error for a law that reads an observable that cannot be lowered."""
        if problem.system is None:
            return
        groups = {
            ObservableEvaluator._join(scope, observable.label): ObservableEvaluator._join(scope, observable.group or '')
            for scope, observable in BaseCompiler._get_observables_of(problem.system)
        }
        for path in held:
            readers = ObservableEvaluator._get_readers_of(problem, path)
            partitions = problem.partitions if isinstance(problem, Problem) else ()
            shared = [item.name for item in partitions if groups[path] in item.owners and readers & item.owners]
            if problem.form != FormKind.COUPLED or shared:
                error_msg = (
                    f'A law reads the observable {path} in the partition that computes it, but the observable is a '
                    'Python '
                    'function of the values or reduces agents, which laws cannot read at the current state. Write it '
                    'symbolically with a variable or an expression of the members, or move the reading law into '
                    'another '
                    'subsystem of a different form.'
                )
                raise ValidationError(error_msg)

    def __init__(self, problem: BaseProblem) -> None:
        self.problem = problem

    def prepare(self) -> Self:
        """Compile every observable into a getter, in declaration order.

        Returns:
            evaluator:
                The evaluator, with the getter of every observable path in `getters_`.

        Raises:
            ValidationError:
                Two observables share a path, an observable has neither an expression nor a group, or an expression
                reads a symbol it cannot.
        """
        self.getters_: dict[str, ObservableFunction] = {}
        if isinstance(self.problem, OperatorProblem):
            self._scalars = {}
            self.getters_ = self._get_operator_getters(self.problem)
            return self
        self._scalars = self._get_scalar_sources()
        for scope, observable in self.problem.observables:
            path = self._join(scope, observable.label)
            if path in self.getters_:
                error_msg = f'Two observables have the path {path}. Give observables of one system distinct labels.'
                raise ValidationError(error_msg)
            if observable.function is not None:
                self.getters_[path] = self._get_function_getter(scope, path, observable.function)
                continue
            if observable.group is None and observable.expression is None:
                error_msg = f'Observable {path} has neither an expression, a function, nor a group. Give one of them.'
                raise ValidationError(error_msg)
            observed = self.problem.observed if isinstance(self.problem, Problem) else {}
            if observable.group is None:
                self.getters_[path] = self._get_expression_getter(scope, path, observable)
            elif path in observed:
                self.getters_[path] = self._get_observed_getter(observed[path], observable)
            else:
                self.getters_[path] = self._get_reduction_getter(scope, path, observable)
        self._add_law_records()
        return self

    def _add_law_records(self) -> None:
        """Add the getters of what laws record."""
        problems = (self.problem, *self.problem.partition_problems)
        for renewal in (renewal for problem in problems for renewal in problem.renewals):
            self.getters_[f'{renewal.label}.renewals'] = self._get_renewal_counter(renewal.counts)
        transfer_network = self.problem.transfer_network
        for recorded in transfer_network.recorded if transfer_network is not None else ():
            self.getters_[recorded.path] = self._get_recorded_getter(recorded)
        for problem in problems:
            for step in problem.lattice if isinstance(problem, Problem) else ():
                if isinstance(step, DriveKernel) and step.score is not None:
                    self.getters_[f'{step.owner}.score'] = self._score_getter(step)

    def _score_getter(self, drive: DriveKernel) -> ObservableFunction:
        """Return the getter of the scores of the rows of a lattice state."""

        def get(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            del done
            return drive.read_score(t, x, p)

        return get

    def _get_function_getter(
        self,
        scope: str,
        path: str,
        function: Callable[[float, Mapping[str, object]], object],
    ) -> ObservableFunction:
        """Return a getter that calls a function of time and the system values."""
        problem = self.problem
        if not isinstance(problem, Problem) or problem.agents:
            error_msg = (
                f'Observable {path} is a function of the values of a system, which a system with agents or an '
                'operator system does not hold as a vector. Give an expression, or an expression of each agent.'
            )
            raise ValidationError(error_msg)
        states, parameters = problem.states, problem.parameters
        prefix = f'{scope}/' if scope else ''

        def get(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            del done
            values = {**states.get_values(x), **parameters.get_values(p)}
            local = {
                Layout.get_display_name(name.removeprefix(prefix)): item
                for name, item in values.items()
                if name.startswith(prefix)
            }
            value = np.asarray(function(t, local))
            return float(value) if value.ndim == 0 else value

        return get

    def _get_scalar_sources(self) -> dict[Expression, tuple[str, int]]:
        """Return the vector and flat index of every single element or interaction symbol."""
        sources: dict[Expression, tuple[str, int]] = {}
        for name, layout in (('x', self.problem.states), ('p', self.problem.parameters)):
            for entry in layout.entries:
                if entry.members is not None or entry.name not in self.problem.symbols:
                    continue
                for column, item in enumerate(Problem.get_real_components_of(self.problem.symbols[entry.name])):
                    sources[item] = (name, entry.start + column)
        return sources

    def _compile(
        self,
        path: str,
        expression: object,
        observables: Mapping[Expression, str],
        members: Mapping[Expression, Callable[[Array, Array], Array]],
    ) -> ObservableFunction:
        """Return a getter that evaluates an expression.

        The expression is evaluated from scalars, observables, and member arrays.
        """
        real, imaginary = LowerComplexPass._split_complex(expression, f'observable {path}')
        expression = real if LowerComplexPass._is_zero(imaginary) else real + I * imaginary
        arguments = sorted(symbols_of([expression]) - {self.problem.time}, key=str)
        readers: list[Callable[[Array, Array, Mapping[str, object]], object]] = []
        for item in arguments:
            if item in observables:
                readers.append(self._create_from_done(observables[item]))
            elif item in members:
                readers.append(self._create_from_members(members[item]))
            elif item in self._scalars:
                vector, index = self._scalars[item]
                readers.append(self._create_from_members(self._create_from_vector(vector == 'x', index)))
            else:
                error_msg = (
                    f'Observable {path} uses the symbol {item}, which is neither a variable of a single element or '
                    'interaction nor an earlier observable. Use the values that the expression receives.'
                )
                raise ValidationError(error_msg)
        function = ExpressionPrinter(time=self.problem.time, compiled=True).prepare(arguments).apply([expression]).code_
        if not callable(function):
            error_msg = f'A compiled printer returns a function, not a {type(function).__name__}.'
            raise TypeError(error_msg)

        def get(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            values = function(t, *(read(x, p, done) for read in readers))
            if not isinstance(values, list):
                error_msg = f'A compiled function returns a list of values, not a {type(values).__name__}.'
                raise TypeError(error_msg)
            value = np.real_if_close(values[0])
            return float(value) if np.ndim(value) == 0 and np.isrealobj(value) else value

        return get

    def _get_recorded_getter(self, recorded: _Recorded) -> ObservableFunction:
        """Return the getter of a flow or an objective."""
        expression, members = self._read_offsets(recorded)
        for item in symbols_of([expression]) - {self.problem.time} - set(members):
            reference = recorded.references.get(item)
            if reference is None or reference.source not in {ReadKind.SINGLE, ReadKind.MEMBER}:
                error_msg = (
                    f'{recorded.path} reads {item}, which is neither a variable of its component nor of a member of '
                    'its group, so trajectories cannot record it. Record it with an observable instead.'
                )
                raise ValidationError(error_msg)
            entry = reference.entry
            indices: int | Indices = entry.start + reference.column
            if reference.entry.members is not None and reference.source is ReadKind.MEMBER:
                indices = entry.start + np.arange(entry.members or 1) * entry.columns + reference.column
            members[item] = self._create_from_vector(reference.is_state, indices)
        return self._compile(recorded.path, expression, {}, members)

    def _read_offsets(
        self,
        recorded: _Recorded,
    ) -> tuple[object, dict[Expression, Callable[[Array, Array], Array]]]:
        """Return a recorded expression with member offset reads replaced by symbols."""
        expression = recorded.expression
        if not isinstance(expression, Expression):
            return expression, {}
        members: dict[Expression, Callable[[Array, Array], Array]] = {}
        for index, call in enumerate(BasePass._get_calls_of(expression, 'shift_member')):
            base, offset, boundary, fill = MemberLowering._shift_arguments(call)
            reference = recorded.references.get(base)
            if reference is None or reference.source is not ReadKind.MEMBER:
                error_msg = f'{recorded.path} reads {base} at a member offset, but it is no variable of a group member.'
                raise ValidationError(error_msg)
            read = MemberLowering._get_neighbor_read(reference.entry.rows, offset, boundary, fill)
            column = self._create_from_vector(reference.is_state, reference.flat_indices)
            item = symbol(f'_recorded_shift{index}')
            members[item] = self._create_from_offset(column, read)
            expression = SR(expression).subs({call: item})
        return expression, members

    def _get_expression_getter(self, scope: str, path: str, observable: Observable) -> ObservableFunction:
        """Return the getter of an expression of the system's symbols."""
        prefix = f'{scope}/' if scope else ''
        earlier = {
            other: symbol(f'_observable_{index}')
            for index, other in enumerate(self.getters_)
            if other.startswith(prefix) and '/' not in other[len(prefix) :]
        }
        namespace = self.problem.get_namespace(scope)
        for other, item in earlier.items():
            setattr(namespace, other[len(prefix) :], item)
        expression = self._read_derivatives(path, observable.expression, namespace)
        expression, stages = self._read_delays(path, expression)
        return self._compile(path, expression, {item: other for other, item in earlier.items()}, stages)

    def _get_state_components(self) -> dict[str, tuple[str, int]]:
        """Return the state name and column of every scalar state symbol, by its name."""
        problem = self.problem
        components: dict[str, tuple[str, int]] = {}
        for name, value in problem.symbols.items():
            if not problem.states.has(name):
                continue
            for column, item in enumerate(list(value) if isinstance(value, FreeModuleElement) else [value]):
                if isinstance(item, Expression) and item.is_symbol():
                    components[str(item)] = (name, column)
        return components

    def _get_functional(
        self,
        value: object,
        components: Mapping[str, tuple[str, int]],
        functions: dict[str, Expression],
    ) -> object:
        """Return a value with every scalar symbol of a state as a function of the time."""
        if isinstance(value, SimpleNamespace):
            return SimpleNamespace(
                **{name: self._get_functional(item, components, functions) for name, item in vars(value).items()},
            )
        if isinstance(value, tuple):
            return tuple(self._get_functional(item, components, functions) for item in value)
        if isinstance(value, FreeModuleElement):
            return vector(self._get_functional(item, components, functions) for item in value)
        if isinstance(value, Expression) and value.is_symbol() and str(value) in components:
            functions[str(value)] = value
            return function(str(value))(self.problem.time)
        return value

    def _read_derivatives(self, path: str, expression: object, namespace: SimpleNamespace) -> object:
        """Return the value of an expression of a namespace, reading derivatives as states."""
        if not callable(expression):
            return expression
        if not isinstance(self.problem, Problem):
            return expression(namespace)
        components = self._get_state_components()
        functions: dict[str, Expression] = {}
        value = expression(self._get_functional(namespace, components, functions))
        if not functions:
            return value
        value = BaseInteraction._get_translated(value, self.problem.time, functions, False)
        if isinstance(value, FreeModuleElement):
            return value.apply_map(lambda item: self._get_derivative_states(path, SR(item), components))
        return self._get_derivative_states(path, value, components)

    def _get_derivative_states(
        self,
        path: str,
        value: object,
        components: Mapping[str, tuple[str, int]],
    ) -> object:
        """Return an expression with every state derivative read from its own state."""
        if not isinstance(value, Expression):
            return value
        expression = value
        for found in expression.find(derivative(SR.wild(0), SR.wild(1))):
            state, order = found.operands()
            name, column = components[str(state)]
            held = self.problem.symbols.get(f'{name}_d{order}')
            if held is None:
                read = name + "'" * int(order)
                error_msg = (
                    f'Observable {path} reads {read}, a derivative that the system does not hold. Observe the '
                    'derivatives of a state whose laws read a higher derivative.'
                )
                raise ValidationError(error_msg)
            expression = expression.subs({found: list(held)[column] if isinstance(held, FreeModuleElement) else held})
        return expression

    def _read_delays(
        self,
        path: str,
        expression: object,
    ) -> tuple[object, dict[Expression, Callable[[Array, Array], Array]]]:
        """Return an expression with the delays read from their hidden states."""
        transfer_network = self.problem.transfer_network
        if transfer_network is None or not isinstance(expression, Expression):
            return expression, {}
        references: dict[Expression, Reference] = {}
        for delay in transfer_network.delays:
            expression = SR(expression).subs({delay.call: delay.output})
            references.update(delay.references)
        delays = TransferLowering._get_delay_calls(expression)
        if delays:
            error_msg = (
                f'Observable {path} reads {delays[0]}, a delay that no law of the '
                'system uses. Observe a delay that a law of the same element reads.'
            )
            raise ValidationError(error_msg)
        stages = {
            item: self._create_from_vector(True, references[item].entry.start + references[item].column)
            for item in symbols_of([expression])
            if item in references
        }
        return expression, stages

    def _get_entry(self, name: str) -> Entry:
        """Return the entry of a state or parameter by name."""
        entry = self._get_entry_of(self.problem, name)
        if entry is None:
            error_msg = f'The problem has no state or parameter named {name!r}.'
            raise ValidationError(error_msg)
        return entry

    def _get_active(self, group: str, x: Array, p: Array, size: int) -> npt.NDArray[np.bool_]:
        """Return which of the `size` rows of a group hold a member."""
        name = f'{group}.{ACTIVE}'
        for layout, values in ((self.problem.states, x), (self.problem.parameters, p)):
            active = np.asarray(layout.read(values, name)).reshape(-1) > 0 if layout.has(name) else None
            if active is not None and active.size == size:
                return active
        return np.ones(size, dtype=bool)

    def _get_reduction_getter(self, scope: str, path: str, observable: Observable) -> ObservableFunction:
        """Return the getter of a reduction over a group of elements or agents."""
        group = self._join(scope, observable.group or '')
        element = next((item for item in self.problem.elements if item.path == group), None)
        if element is None:
            return self._get_agent_getter(scope, group, path, observable)
        names = {**element.states, **element.parameters}
        if observable.variable is not None:
            if observable.variable not in names:
                error_msg = f'Observable {path} reduces {observable.variable}, which {group} does not declare.'
                raise ValidationError(error_msg)
            name = names[observable.variable]
            is_state = self.problem.states.has(name)
            layout = self.problem.states if is_state else self.problem.parameters

            def read_variable(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
                del t, done
                values = np.asarray(layout.read(x if is_state else p, name))
                rows = values if element.members is not None else values[np.newaxis]
                return ReductionKernel._reduce_values(rows[self._get_active(group, x, p, len(rows))], observable.kind)

            return read_variable
        size = element.members or 1
        if observable.expression is None:
            if observable.kind != 'count':
                error_msg = f'Observable {path} reduces {group} with {observable.kind!r} but names no variable.'
                raise ValidationError(error_msg)
            return lambda t, x, p, done: float(self._get_active(group, x, p, size).sum())
        members: dict[Expression, _Read] = {}
        for name in (*names.values(), *self.problem.get_member_parameters(group)):
            entry = self._get_entry(name)
            is_state = self.problem.states.has(name)
            for column, item in enumerate(Problem.get_real_components_of(self.problem.symbols[name])):
                indices = (entry.start + np.arange(size) * entry.columns + column).astype(np.intp)
                members[item] = _Read(is_state, indices, entry, column, entry.columns)
        namespace = SimpleNamespace(
            **{
                **vars(self.problem.get_namespace(scope, group)),
                **{variable: self.problem.symbols[name] for variable, name in names.items()},
            },
        )
        expression = self._read_derivatives(path, observable.expression, namespace)
        scalars = {item: _Read(vector == 'x', index) for item, (vector, index) in self._scalars.items()}
        parameters = len(self.problem.initial_parameters)
        lowering = _MemberReductions(
            path=path,
            group=group,
            size=size,
            reads={**scalars, **members},
            time=self.problem.time,
            parameters=parameters,
        )
        expression = lowering.prepare().apply(expression).expression_
        readers = {
            item: self._create_from_vector(read.is_state, read.index)
            for item, read in lowering.reads_.items()
            if item not in scalars
        }
        evaluate = self._compile(path, expression, {}, readers)
        reductions = _ReductionSchedule(tuple(lowering.found_.values()), parameters)

        def read_expression(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            values = np.broadcast_to(np.asarray(evaluate(t, x, reductions.extend(t, x, p), done)), (size,))
            return ReductionKernel._reduce_values(values[self._get_active(group, x, p, size)], observable.kind)

        return read_expression

    @staticmethod
    def _get_observed_getter(kernel: LawKernel, observable: Observable) -> ObservableFunction:
        """Return the getter of a reduction of a field expression with field operators."""

        def read_field(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            del done
            _, _, values = kernel.apply(RunState(t, x, p)).values_
            return ReductionKernel._reduce_values(values[0], observable.kind)

        return read_field

    def _get_agent_getter(self, scope: str, group: str, path: str, observable: Observable) -> ObservableFunction:
        """Return the getter of a reduction over an agent group."""
        records = [
            item
            for problem in (self.problem, *self.problem.partition_problems)
            for item in problem.agents
            if item.path == group
        ]
        if not records and not self.problem.partition_problems:
            error_msg = f'Observable {path} reduces {group}, which is neither an element group nor an agent group.'
            raise ValidationError(error_msg)
        objects = {name for item in records for name in item.objects}
        names = tuple(
            dict.fromkeys(
                name
                for item in records
                for name in (*(Layout.get_display_name(state) for state in item.states), *item.parameters)
            ),
        )

        prefix = f'{scope}/' if scope else ''
        per_member = [name for name in self.problem.get_member_parameters(group) if name.startswith(prefix)]

        def read_agents(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            agents_of = done['__agents__']
            if not callable(agents_of):
                error_msg = f'The agents of an evaluation are given by a function, not a {type(agents_of).__name__}.'
                raise TypeError(error_msg)
            found = agents_of(group)
            agents = cast('list[AgentViewProtocol]', list(found) if isinstance(found, list | tuple) else [])
            values: list[object]
            if observable.variable is not None:
                values = [getattr(agent, observable.variable) for agent in agents]
            elif callable(observable.expression):
                items = self._get_system_items(scope, x, p)
                members = {
                    name[len(prefix) :]: np.asarray(self.problem.parameters.read(p, name)) for name in per_member
                }
                system = vars(self.problem._get_tree(items, t=t))
                values = []
                for agent in agents:
                    if members:
                        own = {
                            name: float('nan') if agent.member is None else member[agent.member]
                            for name, member in members.items()
                        }
                        system = vars(self.problem._get_tree({**items, **own}, t=t))
                    namespace = SimpleNamespace(**{**system, **{name: agent.get_value(name) for name in names}})
                    values.append(observable.expression(namespace))
            else:
                values = list(agents)
            if observable.variable in objects:
                return ReductionKernel._reduce_values(
                    np.fromiter(values, dtype=object, count=len(values)),
                    observable.kind,
                )
            return ReductionKernel._reduce_values(values, observable.kind)

        return read_agents

    def _get_system_items(self, scope: str, x: Array, p: Array) -> dict[str, object]:
        """Return the values of the single elements and interactions of a system."""
        prefix = f'{scope}/' if scope else ''
        items: dict[str, object] = {}
        for layout, values in ((self.problem.states, x), (self.problem.parameters, p)):
            for entry in layout.entries:
                if entry.members is None and entry.name.startswith(prefix):
                    value = np.asarray(layout.read(values, entry.name))
                    items[entry.name[len(prefix) :]] = value.item() if value.size == 1 else value
        return items

    @staticmethod
    def _get_operator_getters(problem: OperatorProblem) -> dict[str, ObservableFunction]:
        """Return the getters of the observables of an operator problem."""
        getters: dict[str, ObservableFunction] = {}
        for scope, observable in problem.observables:
            label = observable.label if observable.element is None else f'{observable.element}.{observable.label}'
            path = ObservableEvaluator._join(scope, label)
            if path in getters:
                error_msg = f'Two observables have the path {path}. Give observables of one system distinct labels.'
                raise ValidationError(error_msg)
            if observable.group is not None:
                group = ObservableEvaluator._join(scope, observable.group)
                getters[path] = ObservableEvaluator._get_operator_member_getter(problem, path, observable, group)
                continue
            if observable.element is not None and observable.variable is not None:
                element = ObservableEvaluator._join(scope, observable.element)
                terms = ObservableEvaluator._get_local_terms(problem, element, observable.variable)[0]
                getters[path] = ObservableEvaluator._get_expectation_getter(problem, terms)
                continue
            expression = observable.expression
            value = expression(problem.namespaces[scope]) if callable(expression) else expression
            terms = ObservableEvaluator._get_terms_of(problem, ObservableEvaluator._get_operator_of(path, value), path)
            getters[path] = ObservableEvaluator._get_expectation_getter(problem, terms)
        getters.setdefault('energy', ObservableEvaluator._get_expectation_getter(problem, problem.generator))
        if not problem.pure:
            getters.setdefault('purity', ObservableEvaluator._get_purity_getter(problem))
        return getters

    @staticmethod
    def _get_local_terms(problem: OperatorProblem, path: str, name: str) -> list[tuple[OperatorKernel, ...]]:
        """Return the terms of the local operator of a name of every member."""
        lowering = ObservableEvaluator._get_lowering_of(problem)
        subsystems = [item for key, item in lowering.subsystems.items() if key == path or key.startswith(f'{path}[')]
        if not subsystems:
            error_msg = f'Observable of {path} reads {path}, which is not an operator element or group of the system.'
            raise ValidationError(error_msg)
        return [
            ObservableEvaluator._get_terms_of(problem, local_operator(item.symbol, SR.symbol(name)), path)
            for item in subsystems
        ]

    @staticmethod
    def _get_lowering_of(problem: OperatorProblem) -> OperatorLowering:
        """Return the lowering of the operators of an operator problem."""
        if problem.lowering is None:
            error_msg = 'The operator problem holds no compiled operators. Compile it with OperatorCompiler.'
            raise ValidationError(error_msg)
        return problem.lowering

    @staticmethod
    def _get_terms_of(problem: OperatorProblem, operator: Expression, path: str) -> tuple[OperatorKernel, ...]:
        """Return the terms of an operator of an operator problem, lowered by its lowering."""
        return ObservableEvaluator._get_lowering_of(problem).apply((operator, path)).kernels_

    @staticmethod
    def _get_operator_member_getter(
        problem: OperatorProblem,
        path: str,
        observable: Observable,
        group: str,
    ) -> ObservableFunction:
        """Return the getter of an operator observable evaluated member by member."""
        if group not in problem.members:
            error_msg = f'Observable {path} reduces {group}, which is not an operator group of the system.'
            raise ValidationError(error_msg)
        expression = observable.expression
        if observable.variable is not None:
            terms = ObservableEvaluator._get_local_terms(problem, group, observable.variable)
        elif callable(expression):
            terms = [
                ObservableEvaluator._get_terms_of(
                    problem,
                    ObservableEvaluator._get_operator_of(path, expression(member)),
                    path,
                )
                for member in problem.members[group]
            ]
        else:
            error_msg = f'Observable {path} of an operator group needs a function of each member or a variable.'
            raise ValidationError(error_msg)

        def get(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            del done
            values = np.asarray([problem._expect(item, t, x, p) for item in terms])
            return ReductionKernel._reduce_values(values, observable.kind)

        return get

    @staticmethod
    def _get_operator_of(path: str, value: object) -> Expression:
        """Return the operator an observable expression of an operator system gives."""
        if not isinstance(value, Expression) or not has_operator(value):
            error_msg = f'Observable {path} of an operator system gives {value!r}, but it must give an operator.'
            raise ValidationError(error_msg)
        return value

    @staticmethod
    def _get_expectation_getter(problem: OperatorProblem, terms: Sequence[OperatorKernel]) -> ObservableFunction:
        """Return the getter of the expectation value of an operator."""

        def get(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            del done
            return problem._expect(terms, t, x, p)

        return get

    @staticmethod
    def _get_purity_getter(problem: OperatorProblem) -> ObservableFunction:
        """Return the getter of the purity `Tr(rho^2)` of the state of an operator problem."""

        def get(t: float, x: Array, p: Array, done: Mapping[str, object]) -> object:
            del t, p, done
            state = problem._get_state_of(x)
            return 1.0 if problem.pure else float(np.sum(np.abs(state) ** 2))

        return get

    def evaluate(self, t: float, x: Array, p: Array, agents_of: AgentsFunction | None = None) -> dict[str, object]:
        """Return the value of every observable by path.

        Args:
            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector.

            agents_of:
                A function that returns the views of the agents of an agent group by path, or `None` without agents.

        Returns:
            values:
                A mapping from observable path to its value.
        """
        done: dict[str, object] = {'__agents__': agents_of or (lambda group: None)}
        for path, get in self.getters_.items():
            done[path] = get(t, x, p, done)
        del done['__agents__']
        return done

    @staticmethod
    def _create_from_done(name: str) -> Callable[[Array, Array, Mapping[str, object]], object]:
        """Return a reader of an observable computed earlier in the same frame."""
        return lambda x, p, done: done[name]

    @staticmethod
    def _create_from_members(
        read: Callable[[Array, Array], Array],
    ) -> Callable[[Array, Array, Mapping[str, object]], object]:
        """Return a reader of one member variable over a group."""
        return lambda x, p, done: read(x, p)

    @staticmethod
    def _create_from_offset(
        column: Callable[[Array, Array], Array],
        read: _NeighborRead,
    ) -> Callable[[Array, Array], Array]:
        """Return a reader of a member column at an offset from every member."""
        return lambda x, p: read.read(column(x, p), p)

    @staticmethod
    def _create_from_vector(is_state: bool, indices: int | Indices) -> Callable[[Array, Array], Array]:
        """Return a reader of components of the state or the parameter vector."""
        return lambda x, p: (x if is_state else p)[indices]

    @staticmethod
    def _get_renewal_counter(counts: npt.NDArray[np.intp]) -> ObservableFunction:
        """Return the getter of the number of renewals of a renewal law."""

        def count_renewals(t: float, x: Array, p: Array, done: Mapping[str, object]) -> float:
            del t, p, done
            return float(np.sum(x[counts]))

        return count_renewals

    @staticmethod
    def _get_entry_of(problem: BaseProblem, name: str) -> Entry | None:
        """Return the entry of a state or parameter of a problem by name, or `None`."""
        for layout in (problem.states, problem.parameters):
            if layout.has(name):
                return layout.get_entry(name)
        return None

    @staticmethod
    def _join(scope: str, path: str) -> str:
        """Return a path relative to a system as a path from the root."""
        return f'{scope}/{path}' if scope else path

    @staticmethod
    def _is_lowerable(scope: str, observable: Observable, nodes: dict[str, _Node]) -> bool:
        """Check whether laws can read an observable at the current state."""
        if observable.group is None:
            return True
        node = nodes.get(ObservableEvaluator._join(scope, observable.group))
        return node is not None and not node.is_agent and isinstance(observable.kind, str)

    @staticmethod
    def _get_lowerable_observables(system: CompositeSystem, nodes: list[_Node]) -> Declared:
        """Return every observable of a system tree that laws can read, by path."""
        by_path = {node.path: node for node in nodes}
        lowerable: Declared = {}
        blocked: set[str] = set()
        for scope, observable in BaseCompiler._get_observables_of(system):
            if scope in blocked or not ObservableEvaluator._is_lowerable(scope, observable, by_path):
                blocked.add(scope)
                continue
            lowerable[ObservableEvaluator._join(scope, observable.label)] = (scope, observable)
        return lowerable

    @staticmethod
    def _get_held_reductions_of(problem: BaseProblem) -> list[tuple[str, _HeldReduction]]:
        """Return the reductions a co-simulation computes at synchronisation points."""
        return [
            (element.path, reduction)
            for element in problem.elements
            if isinstance(element.element, _HeldElement) and (reduction := element.element.reduction) is not None
        ]
