"""List the laws that every component of a system states."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import operator
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement
from sage.structure.element import Matrix
from sage.symbolic.function import SymbolicFunction

from ...base import BaseConfig
from ...components.base import BaseComponent
from ...components.interactions import BaseInteraction
from ...components.laws.terms import (
    BaseTerm,
    ConstraintTerm,
    EventTerm,
    JumpTerm,
    NoiseTerm,
    ObjectiveTerm,
    RateTerm,
    UpdateTerm,
)
from ...components.laws.utils import laplacian, shifted
from ...components.laws.utils._history import derivative
from ...components.laws.utils._operators import is_library_operator
from ...components.laws.utils._relaxations import relaxation_of
from ...components.laws.utils._tensors import distribute_operators
from ...components.spaces import CellComplexSpace, LatticeSpace, Neighborhood
from ...enums import ElementKind, FormKind, VariableKind
from ...errors import (
    LabelError,
    RoleElementError,
    SkcomplexError,
    TensorShapeError,
    TensorSymmetryError,
    ValidationError,
)
from ...types import VALUE_READER, Call, ProcessKey
from .._enums import ReadKind
from .._utils import components_of, declarations_of, symbol, symbols_of, vector
from ..compile._laws import _BilinearLaw
from ..problems import Entry, TensorEntries
from ..problems._composite_system import CompositeSystem
from ..problems._field_element import FieldElement
from ..problems._group_element import GroupElement
from ..problems._kernel_scope import KernelScope
from ..problems._lowered_kernels import _BoundaryLaw
from ..problems._monte_carlo_kernel import _Move, _Sampler
from ..problems._problem import Problem
from ..problems._topology_kernel import TopologyKernel
from ._base import BasePass
from ._cells import DEGREES
from ._compilation import (
    Compilation,
    _Block,
    _Census,
    _CensusRecord,
    _Declarations,
    _HyperedgeReduction,
    _NeighborReduction,
    _Node,
    _Reduction,
)
from ._field_lowering import FieldLowering
from ._hyperedges import HYPEREDGE_LAWS, HyperedgeTables
from ._kernels import KernelsPass
from ._laws import (
    LocalRuleLaw,
    _ArrayUpdateLaw,
    _FlowTermLaw,
    _LinearObjective,
    _LinearProgramLaw,
    _OrderedRateLaw,
    _RelaxationLaw,
    _RenewalLaw,
    _RuleLaw,
    _SampleLaw,
    _SiteObjective,
)
from ._layout import LayoutPass
from ._noise import NoisePass
from ._observables import ObservableEvaluator
from ._observer import Observer
from ._rows import RowsPass
from ._scopes import ScopesPass

EDGE_REQUESTS = ('remove-edge', 'rewire')
SHIFT = 'shift_member'
SYMMETRY_TOLERANCE = 1e-9
SYMMETRY_TRIALS = 3
LAW_SETTINGS = {'schedules': 'schedule'}


class CensusPass(BasePass):
    """A pass that lists the laws of every component with the element each one changes.

    It asks every interaction for its laws and notes the element or group that each law changes, such as the growth of
    the prey. A component that fails to give its laws is noted, and the pass goes on with the others, so the report
    lists every failure at once.

    Read more in the user guide, under Extend the library.

    See Also:
        FlattenPass: Lists the components of the system.
        PlanPass: Splits the system by the laws it finds.

    Examples:
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems import Element, Interaction, System
        >>> from skcomplex.components.laws import DynamicLaw
        >>> prey, predators = Element('prey', states={'x': 40.0}), Element('predators', states={'x': 9.0})
        >>> growth = Interaction('growth', laws=lambda s: [DynamicLaw(target=(x := s.get_value('prey.x')), rate=x)])
        >>> predation = Interaction('predation', constants={'a': 0.1, 'b': 0.02}, laws=lambda s: [
        ...     DynamicLaw(target=(x := s.get_value('prey.x')),
        ...                rate=-s.get_value('a') * x * s.get_value('predators.x')),
        ...     DynamicLaw(target=(y := s.get_value('predators.x')), rate=s.get_value('b') * x * y)])
        >>> system = System(components=[prey, predators, growth, predation])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [(record.path, record.owner) for record in compilation.census.records]
        [('growth', 'prey'), ('predation', 'prey'), ('predation', 'predators')]
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('nodes',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('census',)

    def _apply(self, inputs: object = None) -> None:
        """Take the census of the laws of the nodes."""
        compilation = self.compilation_
        compilation.census = self._get_census_of(
            compilation.system,
            Compilation._get_required(compilation.nodes, 'nodes'),
            frozenset(compilation.trained),
            compilation.solver,
        )

    @staticmethod
    def _get_state_reads(scope: KernelScope, value: object) -> frozenset[tuple[str, int]]:
        """Return the state components that a law value depends on."""
        if not isinstance(value, Expression):
            return frozenset()
        return frozenset(
            (reference.entry.name, reference.column)
            for item in value.variables()
            if (reference := scope.references.get(item)) is not None and reference.is_state
        )

    @staticmethod
    def _get_noise_census(
        scope: KernelScope,
        law: object,
        declarations: _Declarations,
    ) -> tuple[tuple[ProcessKey | None, ...], tuple[tuple[str, int], ...], tuple[frozenset[tuple[str, int]], ...]]:
        """Return the processes, driven states, and read states of a noise law."""
        if not isinstance(law, NoiseTerm):
            return (), (), ()
        targets = components_of(law._get_targets()[0])
        values = (
            components_of(law.value)
            if isinstance(law.value, FreeModuleElement | list | tuple)
            else [law.value] * len(targets)
        )
        references = [scope.references.get(item) for item in targets]
        return (
            tuple(NoisePass._get_process_keys(scope, law, declarations)),
            tuple((item.entry.name, item.column) for item in references if item is not None),
            tuple(CensusPass._get_state_reads(scope, value) for value in values),
        )

    @staticmethod
    def _is_vector(entry: Entry, elements: dict[str, _Block]) -> bool:
        """Check whether the state of a layout entry is a vector of the space dimension."""
        path, _, name = entry.name.rpartition('.')
        block = elements.get(path)
        if block is None:
            return False
        declaration = declarations_of(block.node.component_type, VariableKind.STATE).get(name)
        return declaration is not None and (declaration.vector or declaration.tensor is not None)

    @staticmethod
    def _handle_uses(law: BaseTerm, handles: Mapping[Expression, tuple[str, int]]) -> tuple[str, ...]:
        """Return the Wiener handles that a law uses outside the process of a noise law."""
        if not handles:
            return ()
        symbols = symbols_of(
            [value for value in law._get_values(exclude=('process',)) if isinstance(value, Expression)],
        )
        return tuple(sorted(str(item) for item in symbols if item in handles))

    @staticmethod
    def _get_component_kind(node: _Node) -> ElementKind:
        """Return the kind of the component of a node."""
        if isinstance(node.component, GroupElement) and node.component.variable:
            return ElementKind.VARIABLE_GROUP
        if isinstance(node.component, GroupElement):
            parts = {'sites': ElementKind.SITE_GROUP, 'edges': ElementKind.EDGE_GROUP}
            parts['hyperedges'] = ElementKind.HYPEREDGE_GROUP
            return parts.get(node.component.on or '', ElementKind.GROUP)
        return ElementKind.ELEMENT

    @staticmethod
    def _get_equation_targets(scope: KernelScope, law: BaseTerm) -> tuple[Entry, ...]:
        """Return the entry of the state an equation names as its target."""
        target = law.target if isinstance(law, ConstraintTerm) else None
        reference = scope.references.get(target) if isinstance(target, Expression) else None
        return (reference.entry,) if reference is not None and reference.is_state else ()

    @staticmethod
    def _get_cell_degrees(scope: KernelScope, declarations: _Declarations) -> dict[str, int]:
        """Return the cell degree of every symbol of a scope reading a cell complex group."""
        if scope.pairs is not None:
            return {}
        degrees = {}
        for item, reference in scope.references.items():
            block = declarations.blocks.get(reference.entry.name.rpartition('.')[0])
            part = block.node.get_placement() if block is not None else None
            if block is not None and isinstance(block.node.space, CellComplexSpace) and part in DEGREES:
                degrees[str(item)] = DEGREES[part]
        return degrees

    @staticmethod
    def _get_records_of(
        block: _Block,
        elements: dict[str, _Block],
        observer: Observer,
        declarations: _Declarations,
        agents: set[str],
        *,
        solver: object = None,
        holder: str = '',
    ) -> list[_CensusRecord]:
        """Return the census records of the laws of one component."""
        records = []
        scopes, _ = ScopesPass._get_scopes_of(block, elements, declarations, observer)
        for scope in scopes:
            component = CensusPass._get_component_of(block.node)
            laws = CensusPass._get_declared_laws(scope, component, solver, holder)
            programs = any(isinstance(law, _LinearProgramLaw) for law in laws)
            rows = RowsPass._get_settled(scope, list(laws)).rows if programs else scope.rows
            for law in laws:
                items = [item for target in law._get_targets() for item in Problem.get_real_components_of(target)]
                references = [scope.references.get(item) for item in items if isinstance(item, Expression)]
                targets = tuple(dict.fromkeys(item.entry for item in references if item is not None))
                targets = targets or CensusPass._get_equation_targets(scope, law)
                owner = CensusPass._get_law_owner(scope, law, agents)
                vectors = frozenset(entry.name for entry in targets if CensusPass._is_vector(entry, elements))
                kind = CensusPass._get_component_kind(elements.get(owner, block).node)
                processes, driven, reads = CensusPass._get_noise_census(scope, law, declarations)
                records.append(
                    _CensusRecord(
                        block.node.path,
                        owner,
                        law,
                        targets,
                        vectors,
                        kind,
                        ScopesPass._get_group_space(elements.get(owner, block)),
                        members=rows if isinstance(law, _LinearProgramLaw) else scope.rows,
                        handles=CensusPass._handle_uses(law, declarations.handles),
                        degrees=CensusPass._get_cell_degrees(scope, declarations),
                        processes=processes,
                        driven=driven,
                        reads=reads,
                        differentiated=CensusPass._get_differentiated(scope, law),
                    ),
                )
        return records

    @staticmethod
    def _get_differentiated(scope: KernelScope, law: BaseTerm) -> frozenset[str]:
        """Return the elements and groups whose states an equation differentiates."""
        if not isinstance(law, ConstraintTerm):
            return frozenset()
        found = set()
        for value in law._get_values():
            if not isinstance(value, Expression):
                continue
            for call in value.find(derivative(SR.wild(0), SR.wild(1))):
                reference = scope.references.get(call.operands()[0])
                if reference is not None and reference.is_state:
                    found.add(reference.entry.name.rpartition('.')[0])
        return frozenset(found)

    @staticmethod
    def _get_census_of(
        system: CompositeSystem,
        nodes: list[_Node],
        trained: frozenset[str] = frozenset(),
        solver: object = None,
    ) -> _Census:
        """Return the census of the laws of a system."""
        declarations = _Declarations(time=symbol('t'))
        errors: list[tuple[str, SkcomplexError]] = []
        blocks = []
        groups = LayoutPass._get_group_sizes(nodes)
        actives = LayoutPass._get_active_sizes(nodes)
        for node in nodes:
            try:
                declarations, block = LayoutPass._declare_component(declarations, node, groups, trained, actives)
            except SkcomplexError as error:
                errors.append((node.path, error))
                continue
            blocks.append(block)
        elements = {block.node.path: block for block in blocks if not block.node.interaction}
        elements.update(declarations.processes)
        live = ObservableEvaluator._get_lowerable_observables(system, nodes)
        observer = Observer(declarations, live).prepare()
        agents = {block.node.path for block in blocks if block.node.is_agent}
        solvers = CensusPass._get_solvers(system, (solver, ''))
        records = []
        for block in blocks:
            nested, holder = solvers.get(block.node.scope, (solver, ''))
            try:
                records += CensusPass._get_records_of(
                    block,
                    elements,
                    observer,
                    declarations,
                    agents,
                    solver=nested,
                    holder=holder,
                )
            except SkcomplexError as error:
                errors.append((block.node.path, error))
        flowing = CensusPass._get_flowing(records)
        records = [
            replace(record, law=CensusPass._get_corrected(record.law, record.owner, flowing)) for record in records
        ]
        return _Census(system, records, errors, declarations.agents)

    @staticmethod
    def _get_solvers(
        system: CompositeSystem,
        held: tuple[object, str],
        holder: str = '',
    ) -> dict[str, tuple[object, str]]:
        """Return the solver of every system of a tree, with the path of its holder."""
        own = system.solver
        if own is not None and (holder or held[0] is None):
            held = (own, holder)
        solvers = {holder: held}
        for child in system.systems:
            solvers.update(CensusPass._get_solvers(child, held, f'{holder}{child.label}/'))
        return solvers

    @staticmethod
    def _get_flowing(records: Sequence[_CensusRecord]) -> frozenset[str]:
        """Return the paths of the elements and groups that flow."""
        rates = {record.owner for record in records if KernelsPass._get_kind_of(record.law) in (RateTerm, NoiseTerm)}
        return frozenset(rates.union(*(record.differentiated for record in records)))

    @staticmethod
    def _get_corrected(law: BaseTerm, owner: str, flowing: frozenset[str]) -> BaseTerm:
        """Return an update law of an element that flows as a correction after each step."""
        if not isinstance(law, UpdateTerm) or not isinstance(law.target, Expression | FreeModuleElement):
            return law
        plain = not law.increment and law.source is None and law._get_sequence() is None and law.phase is None
        if not plain or law.neighborhood is not None or owner not in flowing:
            return law
        return BasePass._get_checked_law(_BoundaryLaw(law.target, law.value, label=law.label))

    @staticmethod
    def _get_renewal_group(scope: KernelScope, law: _RenewalLaw) -> str:
        """Return the path of the element or group whose states a renewal law resets."""
        targets = [item for target in (law.reset or {}) for item in components_of(target)]
        reference = scope.references.get(targets[0]) if targets else None
        return scope.owner if reference is None else reference.entry.name.rpartition('.')[0]

    @staticmethod
    def _get_special_owner(scope: KernelScope, law: BaseTerm, agents: set[str]) -> str | None:
        """Return the owner of a renewal, a rule, a matching, or a topology request."""
        if isinstance(law, JumpTerm) and law.waiting is not None:
            return CensusPass._get_renewal_group(scope, _RenewalLaw(law.waiting, law.reset))
        if isinstance(law, _RenewalLaw):
            return CensusPass._get_renewal_group(scope, law)
        if isinstance(law, _RuleLaw):
            paths = [path for value in scope.roles.values() for path in ([value] if isinstance(value, str) else value)]
            if law.members is None:
                prefix = scope.owner.rpartition('/')[0]
                paths += sorted(path for path in agents if not prefix or path.startswith(f'{prefix}/'))
            return next((path for path in paths if path in agents), next(iter(paths), scope.owner))
        if TopologyKernel._request_of(law) is not None:
            return scope.group or next(iter(scope.groups), scope.owner)
        return None

    @staticmethod
    def _is_offset(target: object) -> bool:
        """Return whether a target is a member at an offset, such as `shift_member(n, 1)`."""
        operator = target.operator() if isinstance(target, Expression) else None
        return getattr(operator, 'name', lambda: '')() == SHIFT

    @staticmethod
    def _get_changed_target(scope: KernelScope, law: BaseTerm) -> object:
        """Return the target of a law, or the first state a jump changes."""
        if isinstance(law, JumpTerm):
            changed = list(law._get_changes())
            direct = [item for item in changed if not CensusPass._is_offset(item)]
            return next(iter(direct or changed))
        if not law._get_targets():
            error_msg = f'A {law._get_name()} of {scope.owner} changes no state of its component.'
            raise ValidationError(error_msg)
        return law._get_targets()[0]

    @staticmethod
    def _get_law_owner(scope: KernelScope, law: BaseTerm, agents: set[str]) -> str:
        """Return the path of the element or group a law belongs to."""
        owner = CensusPass._get_special_owner(scope, law, agents)
        if owner is not None:
            return owner
        if isinstance(law, ConstraintTerm | EventTerm) or (isinstance(law, _RelaxationLaw) and not law._get_targets()):
            return scope.owner
        lattice = isinstance(law, _RelaxationLaw | LocalRuleLaw | _SampleLaw)
        target = law._get_targets()[0] if lattice else CensusPass._get_changed_target(scope, law)
        return scope._get_target_references(target)[0].entry.name.rpartition('.')[0]

    @staticmethod
    def _get_expressions_of(law: BaseTerm) -> list[Expression]:
        """Return the symbolic components of the targets and values of a law."""
        found: list[Expression] = []
        for value in (*law._get_targets(), *law._get_values()):
            if isinstance(value, BaseTerm):
                found += CensusPass._get_expressions_of(value)
            elif isinstance(value, Expression | FreeModuleElement):
                found += [SR(item) for item in components_of(value)]
        return found

    @staticmethod
    def _get_outside_reductions(expression: Expression) -> Expression:
        """Return an expression with every reduction replaced by one placeholder."""
        calls = [item.call for item in _Reduction._get_all_in(expression)] + [
            item.call for item in _NeighborReduction._get_all_in(expression)
        ]
        calls += [item.call for item in _HyperedgeReduction._get_all_in(expression)]
        if not calls:
            return expression
        placeholder = symbol('_reduction')
        return SR(expression).subs(dict.fromkeys(calls, placeholder))

    @staticmethod
    def _get_end_of(edges: KernelScope, law: BaseTerm) -> str | None:
        """Return the end of an edge whose member alone a law reads."""
        request = TopologyKernel._request_of(law)
        if request is not None and request.kind in EDGE_REQUESTS:
            return None
        if request is None and not all(isinstance(item, Expression | FreeModuleElement) for item in law._get_targets()):
            return None
        expressions = CensusPass._get_expressions_of(law)
        references = edges.references
        reads = [references.get(item) for item in symbols_of(expressions)]
        if any(reference is not None and reference.source is ReadKind.MEMBER for reference in reads):
            return None
        sides = {ReadKind.FIRST: 'source', ReadKind.SECOND: 'target'}
        outside = symbols_of(CensusPass._get_outside_reductions(item) for item in expressions)
        ends = {
            sides[reference.source]
            for item in outside
            if (reference := references.get(item)) is not None and reference.source in sides
        }
        if not ends and request is not None:
            return 'source'
        return next(iter(ends)) if len(ends) == 1 else None

    @staticmethod
    def _get_substituted_items(
        value: Mapping[object, object] | list[object] | tuple[object, ...] | Call,
        mapping: Mapping[Expression, Expression],
    ) -> object:
        """Return a mapping, sequence, or call of a law with its item symbols replaced."""
        if isinstance(value, Mapping):
            return {
                CensusPass._get_substituted(key, mapping): CensusPass._get_substituted(item, mapping)
                for key, item in value.items()
            }
        if isinstance(value, Call):
            if value.arguments is None:
                return value
            return replace(
                value,
                arguments=tuple(CensusPass._get_substituted(item, mapping) for item in value.arguments),
            )
        return type(value)(CensusPass._get_substituted(item, mapping) for item in value)

    @staticmethod
    def _get_substituted(value: object, mapping: Mapping[Expression, Expression]) -> object:
        """Return a value of a law with symbols replaced."""
        if isinstance(value, BaseTerm):
            constants = value._get_fields()
            return BasePass._get_replaced(
                value,
                **{name: CensusPass._get_substituted(item, mapping) for name, item in constants.items()},
            )
        if isinstance(value, FreeModuleElement):
            return vector(SR(item).subs(mapping) for item in value)
        if isinstance(value, Expression):
            return value.subs(mapping)
        if isinstance(value, Mapping | list | tuple | Call):
            return CensusPass._get_substituted_items(value, mapping)
        return value

    @staticmethod
    def _get_end_law(edges: KernelScope, law: BaseTerm, end: str) -> BaseTerm:
        """Return a law of one end of an edge written for the member."""
        own = ReadKind.FIRST if end == 'source' else ReadKind.SECOND
        mapping = {}
        for item, reference in edges.references.items():
            if reference.source in {ReadKind.FIRST, ReadKind.SECOND}:
                member, other = ScopesPass._get_end_symbols(item)
                mapping[item] = member if reference.source is own else other
        substituted = CensusPass._get_substituted(law, mapping)
        if not isinstance(substituted, BaseTerm):
            error_msg = f'The law {law!r} of {edges.owner} is not a law once written for the member.'
            raise TypeError(error_msg)
        return BasePass._get_checked_law(substituted)

    @staticmethod
    def _get_own_end(edges: KernelScope, law: BaseTerm) -> str | None:
        """Return the end of an edge whose state a rate law per edge targets."""
        if not isinstance(law, RateTerm) or not isinstance(law.value, Expression):
            return None
        target = law._get_targets()[0]
        reference = edges.references.get(target) if isinstance(target, Expression) else None
        if reference is None:
            return None
        return {ReadKind.FIRST: 'source', ReadKind.SECOND: 'target'}.get(reference.source)

    @staticmethod
    def _get_ends_of(edges: KernelScope) -> dict[Expression, tuple[Expression, bool]]:
        """Return the symbol of the member and whether it is a state."""
        found = {}
        for item, reference in edges.references.items():
            if reference.source in {ReadKind.FIRST, ReadKind.SECOND}:
                member, other = ScopesPass._get_end_symbols(item)
                found[other] = (member, reference.is_state)
        return found

    @staticmethod
    def _get_difference(edges: KernelScope, value: Expression) -> tuple[Expression, Expression] | None:
        """Return the coefficient and state of a rate that scales the ends' difference."""
        ends = CensusPass._get_ends_of(edges)
        states = {member for member, is_state in ends.values() if is_state}
        found = [item for item in value.variables() if item in ends]
        if len(found) != 1 or not ends[found[0]][1]:
            return None
        other, member = found[0], ends[found[0]][0]
        coefficient = SR(value.diff(other))
        if any(item in ends or item in states for item in coefficient.variables()):
            return None
        if not SR(value - coefficient * (other - member)).expand().is_zero():
            return None
        return coefficient, member

    @staticmethod
    def _get_squared_spacing(place: FieldElement) -> float | None:
        """Return the factor that turns a field Laplacian into a sum over neighbours."""
        space = place.space
        if not isinstance(space, LatticeSpace):
            return 1.0
        spacings = set(space.prepare().spacings_)
        return spacings.pop() ** 2 if len(spacings) == 1 else None

    @staticmethod
    def _get_shifted_law(edges: KernelScope, law: RateTerm, end: str, space: LatticeSpace) -> RateTerm:
        """Return a rate per edge of a lattice field as a sum of shifted reads."""
        value = SR(law.value)
        ends = {
            other: member for other, (member, _) in CensusPass._get_ends_of(edges).items() if other in value.variables()
        }
        sign = 1 if end == 'source' else -1
        dimensions = space.prepare().n_dim_
        total = SR(0)
        for axis, step in enumerate(space.spacings_):
            offset = [sign * step if index == axis else 0 for index in range(dimensions)]
            total += value.subs({other: shifted(member, offset) for other, member in ends.items()})
        return BasePass._get_checked_law(BasePass._get_replaced(law, value=total))

    @staticmethod
    def _get_field_laws(edges: KernelScope, laws: list[BaseTerm]) -> tuple[list[BaseTerm], list[BaseTerm]]:
        """Return the rates per edge of a field lowered to member laws, and the rest."""
        place = edges.place
        if place is None:
            return [], laws
        written: dict[int, tuple[str, RateTerm]] = {}
        for index, law in enumerate(laws):
            end = CensusPass._get_own_end(edges, law)
            item = CensusPass._get_end_law(edges, law, end) if end is not None else None
            if end is not None and isinstance(item, RateTerm):
                written[index] = (end, item)
        scale = CensusPass._get_squared_spacing(place)
        lowered: list[BaseTerm] = []
        taken: set[int] = set()
        for index, (end, law) in written.items():
            partner = next(
                (
                    other
                    for other, (side, item) in written.items()
                    if other not in taken
                    and side != end
                    and str(item._get_targets()[0]) == str(law._get_targets()[0])
                    and SR(SR(item.value) - SR(law.value)).is_zero()
                ),
                None,
            )
            difference = CensusPass._get_difference(edges, SR(law.value))
            if index in taken or partner is None or difference is None or scale is None:
                continue
            coefficient, member = difference
            lowered.append(
                BasePass._get_checked_law(BasePass._get_replaced(law, value=coefficient * scale * laplacian(member))),
            )
            taken |= {index, partner}
        if isinstance(place.space, LatticeSpace):
            lowered += [
                CensusPass._get_shifted_law(edges, law, end, place.space)
                for index, (end, law) in written.items()
                if index not in taken
            ]
            taken |= set(written)
        return lowered, [law for index, law in enumerate(laws) if index not in taken]

    @staticmethod
    def _get_hyperedge_laws(scope: KernelScope, laws: list[BaseTerm]) -> list[BaseTerm]:
        """Return the laws of one kind of a hyperedge interaction."""
        path = scope.roles.get('hyperedge', scope.roles.get('edge'))
        kept = []
        for law in laws:
            targets = [item for item in law._get_targets() if isinstance(item, Expression | FreeModuleElement)]
            second = any(
                reference.entry.name.rpartition('.')[0] == path
                for target in targets
                for reference in scope._get_target_references(target)
            )
            if second != (scope.hyperedge == HYPEREDGE_LAWS):
                continue
            expansions = HyperedgeTables._get_expansions(scope, CensusPass._get_expressions_of(law))
            expanded = CensusPass._get_substituted(law, expansions) if expansions else law
            if not isinstance(expanded, BaseTerm):
                error_msg = f'The law {law!r} of {scope.owner} is not a law once its reductions are written out.'
                raise TypeError(error_msg)
            kept.append(HyperedgeTables._get_masked(scope, BasePass._get_checked_law(expanded)))
        return kept

    @staticmethod
    def _get_opaque_calls(expression: Expression) -> dict[Expression, Expression]:
        """Return a symbol per outermost call of an unknown function or library operator."""
        if isinstance(expression.operator(), SymbolicFunction) or is_library_operator(expression.operator()):
            return {expression: SR.symbol(f'_call_{abs(hash(str(expression)))}')}
        found: dict[Expression, Expression] = {}
        for operand in expression.operands():
            found.update(CensusPass._get_opaque_calls(operand))
        return found

    @staticmethod
    def _breaks_symmetry(residual: Expression) -> bool:
        """Check whether an expression a symmetry needs to be 0 is not 0."""
        opaque = residual.subs(CensusPass._get_opaque_calls(residual))
        symbols = opaque.variables()
        generator = np.random.default_rng(len(symbols))
        for _ in range(SYMMETRY_TRIALS):
            values = dict(zip(symbols, generator.uniform(0.1, 1.0, len(symbols)).tolist(), strict=True))
            value = opaque.subs(values)
            if not value.is_numeric() or abs(complex(value)) > SYMMETRY_TOLERANCE:
                return bool(value.is_numeric())
        return False

    @staticmethod
    def _check_tensor_rate(law: RateTerm, name: str, tensor: TensorEntries, value: Matrix) -> None:
        """Raise an error for a matrix rate with inconsistent dependent entries."""
        expected = tensor.get_matrix_of(value[row, column] for row, column in tensor.indices)
        size = tensor.n_dim
        for row in range(size):
            for column in range(size):
                residual = distribute_operators(SR(value[row, column] - expected[row, column])).expand()
                if residual.is_zero() or residual.simplify_full().is_zero():
                    continue
                if not CensusPass._breaks_symmetry(residual):
                    continue
                last = row == column == size - 1 and tensor.symmetry == 'traceless'
                where = f'the trace {value.trace()}' if last else f'the entry [{row}, {column}]'
                error_msg = (
                    f'The rate law {law.label or repr(law.value)} on the tensor state {name} breaks its symmetry '
                    f'{tensor.symmetry!r} at {where}, by the comparison at random component values, since Sage does '
                    'not simplify the difference to 0.'
                )
                raise TensorSymmetryError(error_msg)

    @staticmethod
    def _get_array_update(law: BaseTerm) -> BaseTerm:
        """Return the array update of an update law of a whole array, or the law itself."""
        function = law.value if isinstance(law, UpdateTerm) else None
        if not isinstance(law, UpdateTerm) or not law.arrays or not callable(function):
            return law
        return _ArrayUpdateLaw(law.target, function, label=law.label, score=law.score, stochastic=law.stochastic)

    @staticmethod
    def _get_relaxation(law: BaseTerm) -> BaseTerm:
        """Return the relaxation law of an update law of a relaxation, or the law itself."""
        relaxation = relaxation_of(law.value) if isinstance(law, UpdateTerm) else None
        if relaxation is None or not isinstance(law, UpdateTerm):
            return CensusPass._get_array_update(law)
        rules = tuple(
            (
                LocalRuleLaw._get_local_rule_of(rule)
                if isinstance(rule, UpdateTerm) and rule.neighborhood is not None
                else CensusPass._get_array_update(rule)
            )
            for rule in relaxation.rules
        )
        return _RelaxationLaw(
            tuple(CensusPass._get_array_update(item) for item in relaxation.drive),
            rules,
            relaxation.stable,
            relaxation.max_iter,
            relaxation.activity,
            label=law.label,
        )

    @staticmethod
    def _get_component_rates(scope: KernelScope, law: BaseTerm) -> list[BaseTerm]:
        """Return a rate law on a tensor or vector state as one rate per component."""
        if not isinstance(law, RateTerm):
            return [law]
        if isinstance(law.target, FreeModuleElement) and isinstance(law.value, FreeModuleElement):
            if not any(FieldLowering._has_operators(item) for item in law.value):
                return [law]
            pairs = zip(law.target, law.value, strict=True)
            return [_OrderedRateLaw(target, rate, law._get_order(), label=law.label) for target, rate in pairs]
        if not isinstance(law.target, Matrix):
            return [law]
        references = [scope.references.get(item) for item in law.target.variables()]
        entry = next((item.entry for item in references if item is not None and item.entry.tensor is not None), None)
        if entry is None or entry.tensor is None:
            error_msg = f'A rate law of {scope.owner} targets the matrix {law.target}, which is no tensor state.'
            raise TensorShapeError(error_msg)
        tensor = entry.tensor
        targets = [law.target[row, column] for row, column in tensor.indices]
        if BaseTerm._is_function(law.value):
            return [_OrderedRateLaw(vector(targets), law.value, law._get_order(), label=law.label)]
        if not isinstance(law.value, Matrix) or law.value.dimensions() != law.target.dimensions():
            error_msg = (
                f'A rate law of {scope.owner} on the tensor state {entry.name} has the value {law.value}. Give a '
                f'matrix of {tensor.n_dim} rows and {tensor.n_dim} columns.'
            )
            raise TensorShapeError(error_msg)
        CensusPass._check_tensor_rate(law, entry.name, tensor, law.value)
        rates = [law.value[row, column] for row, column in tensor.indices]
        return [
            _OrderedRateLaw(target, rate, law._get_order(), label=law.label)
            for target, rate in zip(targets, rates, strict=True)
        ]

    @staticmethod
    def _get_role_of(namespace: SimpleNamespace, holder: SimpleNamespace) -> str | None:
        """Return the name in a namespace that holds a namespace or a copy of it."""
        for name, value in vars(namespace).items():
            for item in value if isinstance(value, tuple) else (value,):
                if not isinstance(item, SimpleNamespace):
                    continue
                if item is holder or vars(item).keys() == vars(holder).keys() or CensusPass._get_role_of(item, holder):
                    return name
        return None

    @staticmethod
    def _get_returned_laws(
        scope: KernelScope,
        component: BaseComponent,
        settings: Mapping[str, Mapping[str, object]] | None = None,
    ) -> Sequence[BaseTerm]:
        """Return the laws a component returns, with the settings of the run by label."""
        try:
            if not isinstance(component, BaseInteraction):
                return []
            return BasePass.get_laws_of(component, scope.namespace, settings)
        except AttributeError as error:
            holder = error.obj
            if not isinstance(component, BaseInteraction) or not isinstance(holder, SimpleNamespace):
                raise
            names = [
                name
                for name, value in vars(holder).items()
                if not isinstance(value, SimpleNamespace | tuple) and name != VALUE_READER
            ]
            carried = ', '.join(sorted(names)) or 'nothing'
            if vars(holder).keys() - {VALUE_READER} == vars(scope.namespace).keys():
                carried = ', '.join(sorted(name for name in names if name != 't')) or 'none'
                labels = [name for name, value in vars(holder).items() if isinstance(value, SimpleNamespace)]
                error_msg = (
                    f'The laws of {scope.owner} read {error.name!r}, which is neither a constant, a label argument, '
                    f'nor the label of an interaction of its system. It reads the constants {carried}, and the '
                    f'label arguments and interactions {", ".join(sorted(labels)) or "none"}.'
                )
                raise LabelError(error_msg) from error
            role = CensusPass._get_role_of(scope.namespace, holder)
            if role is None:
                raise
            if role not in scope.roles and role not in declarations_of(component, VariableKind.ROLE):
                error_msg = (
                    f'The laws of {scope.owner} read {f"{role}.{error.name}"!r}, but the interaction {role!r} has no '
                    f'constant {error.name!r}. Its constants are: {carried}.'
                )
                raise LabelError(error_msg) from error
            label = component._get_participant_label(role) if isinstance(component, BaseInteraction) else None
            error_msg = (
                f'The label argument {role!r} of {scope.owner} reads the state {error.name!r}, but the element it '
                f'names carries {carried}.'
                if label is None
                else f'The laws of {scope.owner} read the path {f"{label}.{error.name}"!r}, but {label} carries '
                f'{carried}.'
            )
            named = scope.roles.get(role)
            element = named if isinstance(named, str) else next(iter(named or ()), '')
            raise RoleElementError(error_msg, element=element, missing=error.name or '') from error

    @staticmethod
    def _get_law_settings(solver: object) -> dict[str, dict[str, object]]:
        """Return the settings of the run a solver gives each law, by label."""
        if not isinstance(solver, BaseConfig):
            return {}
        params = solver.get_params(deep=False)
        settings: dict[str, dict[str, object]] = {}
        for name, field in LAW_SETTINGS.items():
            for label, value in (params.get(name) or {}).items():
                settings.setdefault(label, {})[field] = value
        for phase, given in (params.get('phases') or {}).items():
            for label in given.get('laws', ()):
                settings.setdefault(label, {})['phase'] = phase
        return settings

    @staticmethod
    def _get_declared_laws(
        scope: KernelScope,
        component: BaseComponent,
        solver: object = None,
        holder: str = '',
    ) -> list[BaseTerm]:
        """Return the laws a component returns for its namespace."""
        settings = CensusPass._get_law_settings(solver)
        returned = CensusPass._get_returned_laws(scope, component, settings)
        laws = [law for law in returned if isinstance(law, BaseTerm)]
        if not isinstance(returned, list | tuple) or len(laws) < len(returned):
            error_msg = f'The `laws_` of {scope.owner} must be a list of laws.'
            raise ValidationError(error_msg)
        laws = [CensusPass._get_sampled(scope, law, solver, holder) for law in laws]
        laws = [item for law in laws for item in CensusPass._get_mean_jumps(law, solver)]
        programs = CensusPass._get_programs([CensusPass._get_checked_sides(law) for law in laws], scope.owner)
        lowered = [_BilinearLaw._get_lowered(law) for law in programs]
        split = [item for law in lowered for item in CensusPass._get_component_rates(scope, law)]
        declared = [BasePass._get_checked_law(CensusPass._get_relaxation(law)) for law in split]
        if scope.hyperedge is not None:
            declared = CensusPass._get_hyperedge_laws(scope, declared)
        searched = scope.pairs is not None and scope.edges is None
        alone = scope.edges is not None and scope.edges.pairs is None
        rules = [law for law in declared if (searched or alone) and isinstance(law, _RuleLaw)]
        declared = [law for law in declared if all(law is not rule for rule in rules)]
        if (
            scope.pairs is not None
            and scope.pairs.method == 'pairs'
            and not all(isinstance(law, RateTerm) for law in declared)
        ):
            error_msg = (
                f'Pair interaction {scope.owner} returns laws other than Rate, which pair interactions do not take.'
            )
            raise ValidationError(error_msg)
        if scope.pairs is not None and scope.pairs.method == 'edges':
            declared = CensusPass._get_field_laws(
                scope,
                [law for law in declared if CensusPass._get_end_of(scope, law) is None],
            )[1]
        if scope.edges is not None:
            edges = scope.edges
            lowered, kept = CensusPass._get_field_laws(
                edges,
                [law for law in declared if CensusPass._get_end_of(edges, law) is None],
            )
            if edges.pairs is None and kept:
                error_msg = (
                    f'Interaction {scope.owner} over neighbours has laws per edge, but its members live on a space '
                    'without edges. Give the group a lattice or network space, write laws of one end, or on a field '
                    'write a constant times the difference of the ends.'
                )
                raise ValidationError(error_msg)
            declared = [
                *(
                    CensusPass._get_end_law(edges, law, end)
                    for law in declared
                    if (end := CensusPass._get_end_of(edges, law)) is not None
                ),
                *lowered,
            ]
        edge_kinds = (RateTerm, NoiseTerm, JumpTerm, UpdateTerm, _BoundaryLaw)
        if (
            scope.pairs is not None
            and scope.pairs.method == 'edges'
            and not all(isinstance(law, edge_kinds) for law in declared)
        ):
            error_msg = (
                f'Interaction {scope.owner} over neighbours returns laws other than Rate, Noise, Jump, Update, or '
                'Boundary laws for its edges. Its edges take these laws, and the laws that read one end of an edge '
                'run once per member.'
            )
            raise ValidationError(error_msg)
        checked = []
        for law in declared:
            try:
                checked.append(BasePass._get_checked_law(law))
            except ValidationError as error:
                error_msg = f'{law._get_name()} of {scope.owner}: {error}'
                raise ValidationError(error_msg) from error
        return [*rules, *checked]

    @staticmethod
    def _get_checked_sides(law: BaseTerm) -> BaseTerm:
        """Return a law, checking it first when it is an equation or an objective."""
        if isinstance(law, ConstraintTerm | ObjectiveTerm):
            law._check()
        return law

    @staticmethod
    def _get_programs(laws: Sequence[BaseTerm], owner: str) -> list[BaseTerm]:
        """Return the laws of a component, its linear objectives as linear programs."""
        programs = {
            id(law): law
            for law in laws
            if isinstance(law, ObjectiveTerm) and law.controls is None and CensusPass._is_linear_objective(law)
        }
        targets = {str(item) for law in programs.values() for item in law._get_targets()}
        kept: list[BaseTerm] = []
        constraints: list[Expression] = []
        for law in laws:
            if id(law) in programs:
                continue
            objective = isinstance(law, ObjectiveTerm) and law.controls is None
            value = law.value if isinstance(law, ObjectiveTerm) else None
            if objective and not isinstance(value, Expression) and isinstance(value, Sequence):
                error_msg = (
                    f'The objective of {owner} is a sequence of values, which is minimised in order as a linear '
                    'program, so every value is linear in the targets or a sum of their absolute values.'
                )
                raise ValidationError(error_msg)
            if not isinstance(law, ConstraintTerm):
                kept.append(law)
                continue
            relation = SR(law.lhs) if law.rhs is None else SR(law.lhs) == SR(law.rhs)
            inequality = relation.operator() is not operator.eq
            if targets & {str(item) for item in relation.variables()}:
                constraints.append(relation)
            elif inequality and law.target is None:
                error_msg = (
                    f'The inequality {relation} of {owner} holds in a linear program, so it names the value it bounds '
                    'in `over`, such as `StaticLaw(constraint=flux >= -uptake, over=flux)`.'
                )
                raise ValidationError(error_msg)
            elif inequality:
                kept.append(_LinearProgramLaw([SR(law.target)], [relation], label=law.label))
            else:
                kept.append(law)
        converted = [
            _LinearProgramLaw(
                list(law._get_targets()),
                constraints if position == 0 else [],
                [_LinearObjective(value, sense='min') for value in law._get_values_in_order()],
                active=law.active,
                infeasible=law.infeasible,
                duals=law.duals,
                label=law.label,
            )
            for position, law in enumerate(programs.values())
        ]
        return [*kept, *converted]

    @staticmethod
    def _is_linear_objective(law: ObjectiveTerm) -> bool:
        """Return whether an objective is linear or sums absolute values of its targets."""
        targets = {str(item) for item in law._get_targets()}
        for value in law._get_values_in_order():
            expression = SR(value)
            absolutes = {
                item: symbol(f'_absolute_{index}')
                for index, item in enumerate(BasePass._get_calls_of(expression, 'abs'))
                if str(item.operands()[0]) in targets
            }
            expression = expression.subs(absolutes)
            for item in expression.variables():
                if str(item) in targets and targets & {str(other) for other in expression.diff(item).variables()}:
                    return False
        return True

    @staticmethod
    def _get_sampled(scope: KernelScope, law: BaseTerm, solver: object, holder: str = '') -> BaseTerm:
        """Return the objective of members a Metropolis solver moves, as a sweep."""
        metropolis = getattr(solver, 'metropolis', solver)
        moves = getattr(metropolis, 'moves', None)
        if not isinstance(law, ObjectiveTerm) or not moves or not isinstance(law.targets, Expression):
            return law
        reference = scope.references.get(law.targets)
        name = reference.entry.name.removeprefix(holder) if reference is not None else None
        if name not in moves:
            return law
        kind = moves[name]
        if callable(kind):
            move = _Move(law.targets, 'function', function=kind)
        else:
            values = tuple((getattr(metropolis, 'values', None) or {}).get(name, ()))
            move = _Move(law.targets, kind, values, getattr(metropolis, 'width', 1.0))
        over = getattr(metropolis, 'neighborhood', None) or Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})
        sampler = _Sampler(
            getattr(metropolis, 'rule', 'metropolis'),
            1.0,
            getattr(metropolis, 'schedule', 'checkerboard'),
        )
        label = law.label or scope.owner.rpartition('/')[2]
        return _SampleLaw(_SiteObjective(law.value, over), move, sampler, label=label)

    @staticmethod
    def _get_mean_jumps(law: BaseTerm, solver: object) -> list[BaseTerm]:
        """Return a jump as the rate laws of its mean under an ODE solver, else as it is."""
        held = solver.get_tags().solver_tags if isinstance(solver, BaseConfig) else None
        ode = held is not None and held.form == FormKind.ODE
        if not ode or not isinstance(law, JumpTerm) or law.waiting is not None or not isinstance(law.rate, Expression):
            return [law]
        changes = law._get_changes()
        signs = list(changes.values())
        if law.label and all(sign in (-1, 1) for sign in signs) and len(set(signs)) == len(signs):
            return list(_FlowTermLaw._get_terms(RateTerm(dict(changes), law.rate, label=law.label), law.label))
        return [RateTerm(target, SR(change) * law.rate) for target, change in changes.items()]

    @staticmethod
    def _get_component_of(node: _Node) -> BaseComponent:
        """Return the component whose laws describe a node, a member for a group."""
        if isinstance(node.component, GroupElement):
            group = node.component
            return group.element(group.label).set_params(**(group.values or {}))._prepare_in(None)
        if not isinstance(node.component, BaseComponent):
            error_msg = f'The component {node.path} is a {type(node.component).__name__}, which declares no laws.'
            raise TypeError(error_msg)
        return node.component
