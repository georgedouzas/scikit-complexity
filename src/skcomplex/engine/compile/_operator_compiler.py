"""Compile a system of operator elements into an operator problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
import inspect
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC, SR, Expression
from sage.modules.free_module import FreeModule_generic
from sklearn.base import clone

from ...components.elements import BaseElement
from ...components.elements._element import MEMBERS, RESERVED, GenericElement
from ...components.interactions import BaseInteraction
from ...components.laws.terms import (
    BaseTerm,
    ConstraintTerm,
    DissipatorTerm,
    EventTerm,
    GeneratorTerm,
    JumpTerm,
    NoiseTerm,
    ObjectiveTerm,
    RateTerm,
    UpdateTerm,
)
from ...enums import FormKind, VariableKind
from ...errors import IncompatibleLawsError, OperatorTermError, SkcomplexError, ValidationError
from ...extras import load_extra
from ...types import Array, Observable
from .._utils import declarations_of, symbol, vector
from ..backends import BaseBackend
from ..problems import BaseProblem, CompiledElement, Entry, Layout
from ..problems._base_problem import _CompiledInteraction
from ..problems._composite_system import CompositeSystem
from ..problems._declared_element import DeclaredElement
from ..problems._group_element import GroupElement
from ..problems._operator_kernel import OperatorKernel
from ..problems._operator_lowering import OperatorLowering, _OperatorView, _Subsystem
from ..problems._operator_problem import REAL_TOLERANCE, OperatorProblem
from ..types import Dissipators, Generators, HilbertSpaceProtocol
from ._base import BaseCompiler, BasePass
from ._compilation import _Node
from ._flatten import FlattenPass
from ._hilbert_space_error import HilbertSpaceError
from ._issue import Issue
from ._layout import LayoutPass
from ._problem import ProblemPass
from ._state_inference import _StateInference

DENSE_LIMIT = 1024
HERMITIAN_TOLERANCE = 1e-10
NORM_TOLERANCE = 1e-8
MATRIX_NDIM = 2
SAMPLE_TIME = 0.37
DEFAULT_MAX_DIMENSION = 2**20


class OperatorCompiler(BaseCompiler):
    """A compiler that turns a system of operator elements into an operator problem.

    An operator element holds the space of its states, such as the two levels of a qubit, and a value whose class names
    the compiler of the field that runs it. The compiler builds the joint space of all elements, and a subclass in that
    field adds the laws of its elements to the generator or the dissipators in `_add_law` and names the default solver.
    It compiles qubits, spins, and modes of light.

    Read more in the user guide, under Extend the library.

    Args:
        backend:
            The backend requested for the problem, which the operator form does not use.

        solver:
            The solver the problem runs on. A solver with a largest dimension of its own limits the Hilbert space.

        observables:
            The observables to compute at every frame, labelled by their path from the root.

        max_dimension:
            The largest dimension of the Hilbert space, for a solver without a largest dimension of its own.

    See Also:
        BaseCompiler: The base of every compiler.
        HilbertSpaceError: Raised for a space past its limit.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.systems import Element
        >>> from skcomplex.engine.compile import OperatorCompiler
        >>> from skcomplex.systems import System
        >>> space = SimpleNamespace(dimension=2, operators=None, basis=None, display=None,
        ...     _get_compiler=OperatorCompiler)
        >>> qubits = [Element(label, states={'psi': [1.0, 0.0]}, constants={'hilbert': space}) for label in 'ab']
        >>> problem = OperatorCompiler().prepare(System(components=[*qubits])).apply().problem_
        >>> problem.dimensions
        (2, 2)
    """

    def __init__(
        self,
        backend: BaseBackend | None = None,
        solver: object = None,
        observables: Sequence[Observable] = (),
        max_dimension: int = DEFAULT_MAX_DIMENSION,
    ) -> None:
        super().__init__(backend, solver, observables)
        self.max_dimension = max_dimension

    def _prepare(self, context: CompositeSystem | None) -> None:
        """Raise an error for a largest dimension that is not a positive integer."""
        if not isinstance(self.max_dimension, int) or isinstance(self.max_dimension, bool) or self.max_dimension < 1:
            error_msg = f'The largest dimension is {self.max_dimension!r}. Give a positive integer.'
            raise ValidationError(error_msg)
        super()._prepare(context)

    def _get_issues(self, system: CompositeSystem) -> list[Issue]:
        """Return the issue of a system the compiler cannot compile or flatten."""
        if not self._contains_operator(system):
            message = f'The system {system.label} holds no operator element or group for OperatorCompiler to compile.'
            fix = 'Pass the compiler of the system, or none for PassCompiler.'
            return [Issue('compiler', system.label, message, fix)]
        try:
            FlattenPass.flatten_system(system)
        except SkcomplexError as error:
            fix = 'Pass elements, groups, interactions, and systems as children.'
            return [self._get_issue_of(error, system.label, 'structure', fix)]
        try:
            self._compile_operator(system, max_dimension=getattr(self.solver, 'max_dimension', self.max_dimension))
        except OperatorTermError as error:
            fix = 'Give the law a generator in `rate` and Lindblad jumps, or move the term to a classical value.'
            return [self._get_issue_of(error, system.label, 'operator-term', fix)]
        except SkcomplexError:
            return []
        return []

    def _compile(self, initial_state: Mapping[str, object]) -> BaseProblem:
        """Compile the prepared operator system into a problem of the operator form.

        Args:
            initial_state:
                The initial state of the whole system under `<system label>.state`.

        Returns:
            problem:
                The problem of the operator form.

        Raises:
            ValidationError:
                An initial value names another state than the whole state of the system.
        """
        system = self.system_
        whole = f'{system.label}.state'
        unknown = set(initial_state) - {whole}
        if unknown:
            error_msg = (
                f'The initial state names {", ".join(sorted(unknown))}, which are not states of the system. Use the '
                f'dotted names of states, such as {whole}.'
            )
            raise ValidationError(error_msg)
        limit = getattr(self.solver, 'max_dimension', self.max_dimension)
        return self._compile_operator(system, initial=initial_state.get(whole), max_dimension=limit)

    @staticmethod
    def _get_view_of(element: GenericElement) -> _OperatorView:
        """Return the operator view of an element."""
        space = OperatorCompiler._get_hilbert_of(element)
        if space is None:
            error_msg = f'{type(element).__name__} {element.label!r} takes no Hilbert space.'
            raise ValidationError(error_msg)
        state = OperatorCompiler._get_hilbert_state(element)
        if state is None:
            error_msg = (
                f'{type(element).__name__} {element.label!r} takes a Hilbert space but has no complex state. Give its '
                "state complex allowed values, such as `psi: Annotated[object, CC] = 'up'`."
            )
            raise ValidationError(error_msg)
        OperatorCompiler._check_space(element, space)
        domain = (
            CC if OperatorCompiler._is_plain(element) else declarations_of(element, VariableKind.STATE)[state].domain
        )
        dimension = domain.dimension() if isinstance(domain, FreeModule_generic) else space.dimension
        if dimension != space.dimension:
            error_msg = (
                f'{type(element).__name__} {element.label!r} has its state {state} over CC^{dimension}, but its '
                f'Hilbert space has dimension {space.dimension}.'
            )
            raise ValidationError(error_msg)
        return _OperatorView(element, state, space)

    @staticmethod
    def _check_space(element: BaseElement, space: HilbertSpaceProtocol) -> None:
        """Raise an error for a dimension, operator, basis state, or display that misfits."""
        owner = f'{type(element).__name__} {element.label!r}'
        dimension, operators, basis = space.dimension, space.operators or {}, space.basis or {}
        if isinstance(dimension, bool) or not isinstance(dimension, int | np.integer) or dimension < 1:
            error_msg = f'The dimension of {owner} must be a positive integer, but it is {dimension!r}.'
            raise ValidationError(error_msg)
        for name, (matrix, _) in operators.items():
            if np.shape(matrix) != (dimension, dimension):
                error_msg = (
                    f'The operator {name!r} in the operators of {owner}, of dimension {dimension}, has the shape '
                    f'{np.shape(matrix)}. Give a square matrix of the dimension.'
                )
                raise ValidationError(error_msg)
        for label, index in basis.items():
            if not 0 <= index < dimension:
                error_msg = (
                    f'The basis state {label!r} in the basis of {owner} has the index {index}, outside the dimension '
                    f'{dimension}.'
                )
                raise ValidationError(error_msg)
        if space.display is not None and operators and space.display not in operators:
            error_msg = f'The display operator {space.display!r} of {owner} is not one of {", ".join(operators)}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_hilbert_of(element: BaseElement) -> HilbertSpaceProtocol | None:
        """Return the Hilbert space an element takes."""
        member = OperatorCompiler._get_member_of(element)
        if member is None:
            return None
        if isinstance(member, HilbertSpaceProtocol):
            return member if member.dimension is not None else None
        given = member._get_given_values() if isinstance(member, GenericElement) else member.values or {}
        values = [*member.get_params(deep=False).values(), *given.values()]
        return next((value for value in values if isinstance(value, HilbertSpaceProtocol)), None)

    @staticmethod
    def _is_operator(element: object) -> bool:
        """Check whether an element or a group is a subsystem."""
        return isinstance(element, BaseElement) and OperatorCompiler._get_hilbert_of(element) is not None

    @staticmethod
    def _get_hilbert_state(element: object) -> str | None:
        """Return the name of the complex state of an element or an element class."""
        if isinstance(element, GenericElement) and OperatorCompiler._is_plain(element):
            return OperatorCompiler._get_plain_state(element)
        element_type = element if isinstance(element, type) else type(element)
        for name, declaration in declarations_of(element_type, VariableKind.STATE).items():
            if OperatorCompiler._is_complex(declaration.domain):
                return name
        if not issubclass(element_type, GenericElement) or issubclass(element_type, DeclaredElement):
            return None
        parameters = inspect.signature(element_type, eval_str=True).parameters
        return next(
            (
                name
                for name, parameter in parameters.items()
                if name not in RESERVED
                and OperatorCompiler._is_complex(GenericElement._get_domain_of(parameter.annotation, 0.0))
            ),
            None,
        )

    @staticmethod
    def _is_complex(domain: object) -> bool:
        """Return whether a domain is `CC` or `CC^dimension`."""
        base_ring = getattr(domain, 'base_ring', None)
        return domain is CC or (callable(base_ring) and base_ring() is CC)

    @staticmethod
    def _get_plain_state(element: GenericElement) -> str | None:
        """Return the name of the state in the Hilbert space of a plain element, or `None`."""
        values = {
            name: value
            for name, value in _StateInference._get_values(element).items()
            if not isinstance(value, HilbertSpaceProtocol)
        }
        hints = element._get_hints()
        for name, value in values.items():
            annotation = hints.get(name, inspect.Parameter.empty)
            if OperatorCompiler._is_complex(GenericElement._get_domain_of(annotation, value)):
                return name
        return next(iter(values)) if len(values) == 1 else None

    @staticmethod
    def _is_plain(element: object) -> bool:
        """Return whether an element declares no states, so its values say what it holds."""
        if not isinstance(element, GenericElement) or isinstance(element, DeclaredElement):
            return False
        return not declarations_of(type(element), VariableKind.STATE)

    @staticmethod
    def _get_count(element: object) -> int | None:
        """Return the number of members of a plain element, or `None`."""
        if isinstance(element, GenericElement) and OperatorCompiler._is_plain(element):
            return _StateInference._get_count(element)
        return None

    @staticmethod
    def _get_plain_member(element: GenericElement, member: int, size: int) -> GenericElement:
        """Return one member of a plain element with many members."""
        params = element.get_params(deep=False)
        settings: dict[str, object] = {
            'label': f'{element.label}_{member}',
            'n_members': None,
            'space': None,
            'values': None,
        }
        for holder, given in element._get_mappings().items():
            if given:
                settings[holder] = {
                    name: OperatorCompiler._get_member_value(value, member, size)
                    for name, value in given.items()
                    if name != MEMBERS
                }
        settings |= {
            name: OperatorCompiler._get_member_value(params[name], member, size)
            for name in element._get_hints()
            if name in params
        }
        copied = clone(element).set_params(**{name: value for name, value in settings.items() if name in params})
        for name in ('n_members', 'values'):
            if name not in params:
                setattr(copied, name, settings[name])
        return copied

    @staticmethod
    def _get_member_of(element: BaseElement) -> GenericElement | None:
        """Return an element itself, or the first member of a group, or `None`."""
        count = OperatorCompiler._get_count(element)
        if isinstance(element, GenericElement) and count is not None:
            return OperatorCompiler._get_plain_member(element, 0, count)
        if isinstance(element, GenericElement):
            return element
        if not isinstance(element, GroupElement) or not isinstance(element.element, type):
            return None
        values = {
            name: OperatorCompiler._get_member_value(value, 0, None) for name, value in (element.values or {}).items()
        }
        return element.element(element.label).set_params(**values)

    @staticmethod
    def _is_operator_node(node: _Node) -> bool:
        """Check whether a node is an operator element or a group of operator elements."""
        return not isinstance(node.component, BaseInteraction) and OperatorCompiler._is_operator(node.component)

    @staticmethod
    def _get_member_value(value: object, member: int, size: int | None) -> object:
        """Return the value of one member."""
        if (
            isinstance(value, str | HilbertSpaceProtocol)
            or not isinstance(value, Iterable)
            or np.asarray(value, dtype=object).ndim == 0
        ):
            return value
        items = list(value)
        return items[member] if size is None or len(items) == size else value

    @staticmethod
    def _get_members_of(node: _Node) -> list[tuple[str, _OperatorView]]:
        """Return the key and the element of every member of an operator element or group."""
        component = node.as_element
        if isinstance(component, GenericElement) and node.members is None:
            return [(node.path, OperatorCompiler._get_view_of(component))]
        size = node.members or 0
        members = []
        for member in range(size):
            if isinstance(component, GenericElement):
                element = OperatorCompiler._get_plain_member(component, member, size)._prepare_in(None)
            else:
                values = {
                    name: OperatorCompiler._get_member_value(value, member, size)
                    for name, value in (component.values or {}).items()
                }
                element = component.element(f'{component.label}_{member}').set_params(**values)._prepare_in(None)
            members.append((f'{node.path}[{member}]', OperatorCompiler._get_view_of(element)))
        return members

    @staticmethod
    def _get_counted(node: _Node) -> _Node:
        """Return a node with the number of members of its plain element."""
        count = None if node.interaction else OperatorCompiler._get_count(node.component)
        return node if count is None else dataclasses.replace(node, members=count)

    @staticmethod
    def _check_classical(nodes: list[_Node]) -> None:
        """Raise an error for an operator system with classical components or states."""
        classical = [
            node.path
            for node in nodes
            if not isinstance(node.component, BaseInteraction) and not OperatorCompiler._is_operator_node(node)
        ]
        if classical:
            error_msg = (
                f'The system mixes operator elements with the classical elements {", ".join(classical)}, which no '
                'single form runs. Write the operator and the classical components as separate systems.'
            )
            raise IncompatibleLawsError(error_msg)
        for node in nodes:
            states = (
                declarations_of(node.component_type, VariableKind.STATE)
                if OperatorCompiler._is_operator_node(node)
                else {}
            )
            states = {
                name: item
                for name, item in states.items()
                if name != OperatorCompiler._get_hilbert_state(node.component_type)
            }
            if states:
                error_msg = (
                    f'Operator element {node.path} declares the states {", ".join(states)} besides its state in a '
                    'Hilbert space, which is its only state, so declare constants instead.'
                )
                raise ValidationError(error_msg)

    @staticmethod
    def _check_dimension(nodes: list[_Node], dimensions: list[int], limit: int) -> None:
        """Raise an error when the Hilbert space dimension exceeds the solver limit."""
        total = math.prod(dimensions)
        if total <= limit:
            return
        parts = []
        for node in nodes:
            if OperatorCompiler._is_operator_node(node):
                members = OperatorCompiler._get_members_of(node)
                parts.append(f'{node.path} of dimension {math.prod(element.dimension for _, element in members)}')
        error_msg = (
            f'The Hilbert space of {", ".join(parts)} has dimension {total}, above the limit max_dimension = {limit}. '
            'Use fewer or smaller subsystems, or raise max_dimension of the operator solver.'
        )
        raise HilbertSpaceError(error_msg)

    @staticmethod
    def _get_constant_symbols(
        node: _Node,
        symbols: Mapping[str, Expression],
        member: int | None,
    ) -> dict[str, Expression]:
        """Return the constant symbols of a component, of one member for a group."""
        found = {}
        for variable in declarations_of(node.component_type, VariableKind.CONSTANT):
            value = symbols[f'{node.path}.{variable}']
            found[variable] = value if member is None else value[member]
        return found

    @staticmethod
    def _get_role_namespace(
        node: _Node,
        label: str,
        members: Mapping[str, tuple[SimpleNamespace, ...]],
        groups: set[str],
    ) -> SimpleNamespace | tuple[SimpleNamespace, ...]:
        """Return the namespace a role binds to."""
        path = f'{node.scope}{label}'
        if path not in members:
            error_msg = f'Interaction {node.path} binds a role to {path}, which is not an operator element or group.'
            raise ValidationError(error_msg)
        return members[path] if path in groups else members[path][0]

    def _collect_laws(self, generators: Generators, dissipators: Dissipators, owner: str, items: object) -> None:
        """Add every law a component returns to the generator or the dissipators."""
        if not isinstance(items, Iterable):
            error_msg = f'{owner} returns a {type(items).__name__}, not a list of laws.'
            raise TypeError(error_msg)
        for law in items:
            self._add_law(law, owner, generators, dissipators)

    def _add_law(self, law: BaseTerm, owner: str, generators: Generators, dissipators: Dissipators) -> None:
        """Add a generator law to the generator and a dissipator law to the dissipators.

        Every other law raises an error. A compiler of a package may accept laws of its own before it calls this one.
        """
        if isinstance(law, GeneratorTerm | DissipatorTerm):
            law._check()
        if isinstance(law, GeneratorTerm):
            generators.append((owner, law.operator))
            return
        if isinstance(law, DissipatorTerm):
            dissipators.append((owner, law.operator, law.rate))
            return
        field = OperatorCompiler._get_field_of(law)
        label = law._get_fields().get('label')
        named = f' {label!r}' if label else ''
        error_msg = (
            f'{owner} returns the law{named} with `{field}`, which {type(self).__name__} cannot '
            'compile. A law on a state of a Hilbert space holds its generator in `rate` and its Lindblad terms as '
            "jumps whose `change` is a collapse operator, such as `jumps={'decay': {'frequency': 0.5, 'change': L}}`."
        )
        raise OperatorTermError(error_msg)

    @staticmethod
    def _get_field_of(law: BaseTerm) -> str:
        """Return the field of a dynamic or a static law that a term comes from."""
        if isinstance(law, UpdateTerm):
            return 'increment' if law.increment else 'update'
        fields: tuple[tuple[type[BaseTerm], str], ...] = (
            (RateTerm, 'rate'),
            (NoiseTerm, 'noise'),
            (JumpTerm, 'jumps'),
            (EventTerm, 'events'),
            (ConstraintTerm, 'constraint'),
            (ObjectiveTerm, 'objective'),
        )
        return next((field for kind, field in fields if isinstance(law, kind)), law._get_name())

    def _get_interaction_laws(
        self,
        node: _Node,
        interaction: BaseInteraction,
        *,
        symbols: Mapping[str, object],
        members: Mapping[str, tuple[SimpleNamespace, ...]],
        groups: dict[str, _Node],
        generators: Generators,
        dissipators: Dissipators,
    ) -> None:
        """Add the laws of an interaction of a node."""
        constants = {**OperatorCompiler._get_constant_symbols(node, symbols, None), 't': symbol('t')}
        if interaction._runs_on_edges():
            role_names = list(declarations_of(interaction, VariableKind.ROLE))
            if len(role_names) != 1:
                error_msg = (
                    f'Neighbour interaction {node.path} declares the roles {role_names}. Declare one role, bound to '
                    'the group whose neighbours it couples.'
                )
                raise ValidationError(error_msg)
            path = f"{node.scope}{interaction._get_binding(role_names[0])}"
            if path not in groups:
                error_msg = f'Neighbour interaction {node.path} binds {path}, which is not an operator group.'
                raise ValidationError(error_msg)
            space = groups[path].space
            if space is None:
                error_msg = f'Neighbour interaction {node.path} binds {path}, which lives in no space.'
                raise ValidationError(error_msg)
            for source, target in space.prepare()._get_neighbor_pairs(interaction._get_layer()):
                namespace = SimpleNamespace(source=members[path][source], target=members[path][target], **constants)
                self._collect_laws(
                    generators,
                    dissipators,
                    f'{node.path} on the pair ({source}, {target})',
                    BasePass.get_laws_of(interaction, namespace),
                )
            return
        roles = {
            name: OperatorCompiler._get_role_namespace(node, str(interaction._get_binding(name)), members, set(groups))
            for name in declarations_of(interaction, VariableKind.ROLE)
        }
        self._collect_laws(
            generators,
            dissipators,
            node.path,
            BasePass.get_laws_of(interaction, SimpleNamespace(**roles, **constants)),
        )

    @staticmethod
    def _get_terms(lowering: OperatorLowering, operator: Expression, owner: str) -> tuple[OperatorKernel, ...]:
        """Return the terms an operator lowers to."""
        return lowering.apply((operator, owner)).kernels_

    @staticmethod
    def _check_hermitian(generators: Generators, lowering: OperatorLowering, p: Array) -> None:
        """Raise an error when the generator is not Hermitian at sampled constant values."""
        size = math.prod(lowering.dimensions)
        rng = np.random.default_rng(0)
        sample = p * (1 + 0.1 * rng.random(p.size)) + 0.01 * rng.random(p.size)

        def asymmetry(terms: Iterable[OperatorKernel]) -> float:
            matrix = OperatorProblem._get_matrix_at(terms, SAMPLE_TIME, sample, size)
            difference = matrix - matrix.conj().T
            return float(abs(difference).max()) if difference.nnz else 0.0

        total = [
            term for owner, operator in generators for term in OperatorCompiler._get_terms(lowering, operator, owner)
        ]
        if asymmetry(total) <= HERMITIAN_TOLERANCE:
            return
        owners = [
            owner for owner, operator in generators if asymmetry(OperatorCompiler._get_terms(lowering, operator, owner))
        ]
        error_msg = (
            f'The operator rate of {", ".join(owners)} is not Hermitian. Add the adjoint of every non-Hermitian '
            'term, `dagger(term)`, to the `rate` of the `DynamicLaw`.'
        )
        raise ValidationError(error_msg)

    @staticmethod
    def _get_dissipator_terms(
        dissipators: Dissipators,
        lowering: OperatorLowering,
        p: Array,
    ) -> tuple[tuple[OperatorKernel, ...], ...]:
        """Return the terms of every collapse operator scaled by the root of its rate."""
        collapses = []
        for owner, collapse, rate in dissipators:
            value = SR(rate)
            initial = lowering._get_function(value, owner)(0.0, p) if value.variables() else complex(value)
            if initial.real < 0 or abs(initial.imag) > REAL_TOLERANCE:
                shown = initial.real if abs(initial.imag) <= REAL_TOLERANCE else initial
                error_msg = (
                    f'The collapse jump of {owner} has the frequency {shown:g}, which is not a non-negative number.'
                )
                raise ValidationError(error_msg)
            collapses.append(OperatorCompiler._get_terms(lowering, collapse * value.sqrt(), owner))
        return tuple(collapses)

    @staticmethod
    def _get_system_initial(
        system: CompositeSystem,
        initial: object,
        product: npt.NDArray[np.complex128],
        ground: Callable[[], npt.NDArray[np.complex128]],
    ) -> npt.NDArray[np.complex128]:
        """Return the initial state of the whole system."""
        if initial is None:
            return product
        if isinstance(initial, str):
            if initial != 'ground':
                error_msg = f"System {system.label!r} has initial = {initial!r}. Use 'ground', a vector, or a matrix."
                raise ValidationError(error_msg)
            return ground()
        state = np.asarray(initial, dtype=complex)
        size = product.size
        if state.shape not in {(size,), (size, size)}:
            error_msg = (
                f'The initial state of {system.label!r} has shape {state.shape}, but its space has dimension {size}.'
            )
            raise ValidationError(error_msg)
        norm = float(np.linalg.norm(state)) if state.ndim == 1 else float(np.real(np.trace(state)))
        if abs(norm - 1) > NORM_TOLERANCE:
            quantity = 'norm' if state.ndim == 1 else 'trace'
            error_msg = (
                f'The initial state of system {system.label!r} has {quantity} {norm:.6g}, but states have {quantity} '
                '1. Normalise it.'
            )
            raise ValidationError(error_msg)
        if state.ndim == MATRIX_NDIM and not np.allclose(state, state.conj().T, atol=NORM_TOLERANCE):
            error_msg = f'The initial density matrix of system {system.label!r} is not Hermitian.'
            raise ValidationError(error_msg)
        return state

    @staticmethod
    def _get_namespaces(
        system: CompositeSystem,
        members: Mapping[str, tuple[SimpleNamespace, ...]],
        groups: set[str],
    ) -> dict[str, SimpleNamespace]:
        """Return the namespace of every system of the tree by path."""
        namespaces: dict[str, SimpleNamespace] = {}

        def build(current: CompositeSystem, scope: str) -> SimpleNamespace:
            names: dict[str, object] = {'t': symbol('t')}
            for element in current.elements:
                path = f'{scope}{element.label}'
                names[element.label] = members[path] if path in groups else members[path][0]
            for child in current.systems:
                names[child.label] = build(child, f'{scope}{child.label}/')
            namespace = SimpleNamespace(**names)
            namespaces[scope.removesuffix('/')] = namespace
            return namespace

        build(system, '')
        return namespaces

    @staticmethod
    def _get_subsystems_of(operator_nodes: list[_Node]) -> dict[str, _Subsystem]:
        """Return the subsystems of the operator elements and groups in tensor order."""
        subsystems: dict[str, _Subsystem] = {}
        for node in operator_nodes:
            for key, element in OperatorCompiler._get_members_of(node):
                state = symbol(f'{element.state}_{OperatorCompiler._get_name_of(key)}', CC)
                subsystems[key] = _Subsystem(key, element, len(subsystems), state, element.get_local_operators())
        return subsystems

    @staticmethod
    def _get_arguments_of(entries: list[Entry], symbols: Mapping[str, Expression]) -> dict[Expression, int]:
        """Return the index in the constant vector of every constant symbol."""
        arguments = {}
        for entry in entries:
            components = symbols[entry.name]
            for offset, item in enumerate(components if entry.members is not None else [components]):
                arguments[item] = entry.start + offset
        return arguments

    @staticmethod
    def _get_member_namespaces(
        operator_nodes: list[_Node],
        subsystems: Mapping[str, _Subsystem],
        symbols: Mapping[str, object],
    ) -> dict[str, tuple[SimpleNamespace, ...]]:
        """Return the namespaces of every operator element and member, by path."""
        members: dict[str, tuple[SimpleNamespace, ...]] = {}
        for node in operator_nodes:
            namespaces = []
            for member, (key, element) in enumerate(OperatorCompiler._get_members_of(node)):
                index = member if node.members is not None else None
                state = {element.state: subsystems[key].symbol}
                namespace = SimpleNamespace(**state, **OperatorCompiler._get_constant_symbols(node, symbols, index))
                namespaces.append(namespace)
            members[node.path] = tuple(namespaces)
        return members

    @staticmethod
    def _get_stored_state(
        system: CompositeSystem,
        initial: object,
        *,
        subsystems: Mapping[str, _Subsystem],
        generator: tuple[OperatorKernel, ...],
        p: Array,
        is_open: bool,
    ) -> npt.NDArray[np.complex128]:
        """Return the initial state as stored."""
        product = np.ones(1, dtype=complex)
        for item in subsystems.values():
            product = np.kron(product, item.element.get_initial_vector())
        size = product.size

        def ground() -> npt.NDArray[np.complex128]:
            matrix = OperatorProblem._get_matrix_at(generator, 0.0, p, size)
            qutip = load_extra('qutip', 'physics-quantum', "The initial state 'ground' of an operator system")
            return np.asarray(qutip.Qobj(matrix).groundstate(sparse=size > DENSE_LIMIT)[1].full().ravel())

        state = OperatorCompiler._get_system_initial(system, initial, product, ground)
        return np.outer(state, state.conj()) if is_open and state.ndim == 1 else state

    @staticmethod
    def _get_compiled_element(node: _Node) -> CompiledElement:
        """Return the compiled element of an operator element or group."""
        component = node.as_element
        visual = ProblemPass._get_visual_of(node)
        constants = {
            name: f'{node.path}.{name}' for name in declarations_of(node.component_type, VariableKind.CONSTANT)
        }
        return CompiledElement(node.path, component, {}, constants, visual, node.members)

    @staticmethod
    def _get_compiled_interaction(node: _Node) -> _CompiledInteraction:
        """Return the compiled interaction of an operator system."""
        component = node.as_interaction
        roles = {
            name: f'{node.scope}{component._get_binding(name)}'
            for name in declarations_of(component, VariableKind.ROLE)
        }
        return _CompiledInteraction(node.path, component, roles)

    def _compile_operator(
        self,
        system: CompositeSystem,
        *,
        initial: object = None,
        max_dimension: int = DEFAULT_MAX_DIMENSION,
    ) -> OperatorProblem:
        """Compile a system of operator elements into a problem of the operator form."""
        time = symbol('t')
        nodes = [OperatorCompiler._get_counted(node) for node in FlattenPass.flatten_system(system)]
        OperatorCompiler._check_classical(nodes)
        operator_nodes = [node for node in nodes if OperatorCompiler._is_operator_node(node)]
        subsystems = OperatorCompiler._get_subsystems_of(operator_nodes)
        dimensions = tuple(item.element.dimension for item in subsystems.values())
        OperatorCompiler._check_dimension(nodes, list(dimensions), max_dimension)
        entries, values, symbols = OperatorCompiler._get_constants(nodes)
        p = np.concatenate(values) if values else np.zeros(0)
        arguments = OperatorCompiler._get_arguments_of(entries, symbols)
        lowering = OperatorLowering(time, subsystems, dimensions, arguments).prepare()
        groups = {node.path: node for node in operator_nodes if node.members is not None}
        generators: Generators = []
        dissipators: Dissipators = []
        members = OperatorCompiler._get_member_namespaces(operator_nodes, subsystems, symbols)
        for node in nodes:
            if isinstance(node.component, BaseInteraction):
                self._get_interaction_laws(
                    node,
                    node.component,
                    symbols=symbols,
                    members=members,
                    groups=groups,
                    generators=generators,
                    dissipators=dissipators,
                )
        OperatorCompiler._check_hermitian(generators, lowering, p)
        total = sum((item for _, item in generators), SR(0))
        generator = OperatorCompiler._get_terms(lowering, total, 'the generator')
        collapses = OperatorCompiler._get_dissipator_terms(dissipators, lowering, p)
        state = OperatorCompiler._get_stored_state(
            system,
            initial,
            subsystems=subsystems,
            generator=generator,
            p=p,
            is_open=bool(collapses),
        )
        pure = state.ndim == 1
        state_entry = Entry(f'{system.label}.state', 0, state.shape, CC, None, is_complex=True)
        elements = tuple(OperatorCompiler._get_compiled_element(node) for node in operator_nodes)
        interactions = tuple(
            OperatorCompiler._get_compiled_interaction(node)
            for node in nodes
            if isinstance(node.component, BaseInteraction)
        )
        return OperatorProblem(
            form=FormKind.OPERATOR,
            states=Layout((state_entry,)),
            constants=Layout(tuple(entries)),
            initial_state=state_entry.encode(state),
            initial_constants=p,
            time=time,
            symbols=symbols,
            elements=elements,
            interactions=interactions,
            system=system,
            dimensions=dimensions,
            subsystems=tuple(subsystems),
            generator=generator,
            dissipators=collapses,
            pure=pure,
            namespaces=OperatorCompiler._get_namespaces(system, members, set(groups)),
            members=members,
            lowering=lowering,
            generator_operator=total,
        )

    @staticmethod
    def _get_name_of(path: str) -> str:
        """Return a path, such as `chain[3]`, as a valid part of a symbol name."""
        return '_'.join(part for part in re.split(r'\W+', path) if part)

    @staticmethod
    def _get_constants(nodes: list[_Node]) -> tuple[list[Entry], list[Array], dict[str, Expression]]:
        """Return the constant entries, initial values, and symbols of every component."""
        entries: list[Entry] = []
        values: list[Array] = []
        symbols: dict[str, Expression] = {}
        for node in nodes:
            for variable, declaration in declarations_of(node.component_type, VariableKind.CONSTANT).items():
                name = f'{node.path}.{variable}'
                if declaration.vector:
                    error_msg = (
                        f'{name} is a vector constant, which operator systems do not hold. Use scalar constants.'
                    )
                    raise ValidationError(error_msg)
                members = node.members
                shape = () if members is None else (members,)
                values.append(
                    LayoutPass._coerce_value(
                        name,
                        LayoutPass._get_value_of(node, variable),
                        (),
                        declaration.domain,
                        members,
                    ),
                )
                entries.append(Entry(name, sum(item.size for item in entries), shape, declaration.domain, members))
                base = f'{variable}_{OperatorCompiler._get_name_of(node.path)}'
                if members is None:
                    symbols[name] = symbol(base, declaration.domain)
                else:
                    symbols[name] = vector(
                        [symbol(f'{base}_{member}', declaration.domain) for member in range(members)],
                    )
        return entries, values, symbols

    @staticmethod
    def _contains_operator(system: CompositeSystem) -> bool:
        """Check whether a system tree holds an operator element or group."""
        if any(OperatorCompiler._is_operator(element) for element in system.elements):
            return True
        return any(OperatorCompiler._contains_operator(child) for child in system.systems)
