"""Rewrite derivatives and past values of states as states of their own."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, matrix, solve
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws import BaseLaw, ConstraintLaw, EventLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from ...enums import VariableKind
from ...errors import ValidationError
from ...types import Array, Call
from .._utils import components_of, declarations_of, symbol, vector
from ..problems._kernel_scope import KernelScope
from ..problems._lowered_kernels import _BoundaryLaw
from ._base import BasePass
from ._compilation import Compilation, _Block, _Reduction
from ._complex import LowerComplexPass
from ._equation_blocks import EquationBlocksLowering, _Relation
from ._issue import Issue
from ._laws import KERNEL_FREE_LAWS, _RenewalLaw

EQUATION_UNKNOWNS = 6


@dataclass(frozen=True)
class _Orders:
    """Orders and lags of the states of a system by entry name.

    It also holds the entry names of its algebraic states and the orders of its states of a fractional order.
    """

    orders: dict[str, int]
    lags: dict[str, int]
    algebraic: frozenset[str] = frozenset()
    fractional: dict[str, float] = field(default_factory=dict)


class OrdersPass(BasePass):
    """A pass that rewrites derivatives and past values as states of their own.

    The solvers step first derivatives only, so a law of a second derivative, such as the acceleration of a mass on a
    spring, becomes two laws: the position moves with the velocity, a new state, and the velocity moves with the force.
    A past value of a map becomes a state that keeps it. The pass also solves the equations that fix algebraic states.

    Read more in the user guide, under Extend the library.

    See Also:
        EquationBlocksLowering: Solves the equations of algebraic states.
        DelaysPass: Reads states in the past by a delay.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.physics.mechanics import HarmonicOscillatorSystem
        >>> compilation = PassCompiler().prepare(HarmonicOscillatorSystem()).compilation_
        >>> [law.target for _, laws in compilation.ordered for law in laws]
        [x_mass, x_d1_mass]
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('lowered', 'layout', 'programs')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('ordered',)

    def _apply(self, inputs: object = None) -> None:
        """Lower the orders and lags of the laws and solve their equations."""
        compilation = self.compilation_
        blocks = list(Compilation._get_required(compilation.layout, 'layout').blocks.values())
        orders = self._get_orders_of(blocks, self._get_program_variables(compilation))
        scopes = self._get_scopes_of(compilation, orders)
        if compilation.is_static():
            compilation.ordered = self._solve_static(scopes)
        elif orders.algebraic:
            relations, unknowns = self._get_unknowns_of(scopes, blocks, orders)
            lowering = EquationBlocksLowering(relations, unknowns).prepare(compilation)
            compilation.ordered = lowering.apply(scopes).lowered_
        else:
            compilation.ordered = self._solve_equations(scopes)

    @staticmethod
    def _get_scopes_of(
        compilation: Compilation,
        orders: _Orders,
    ) -> list[tuple[KernelScope, list[BaseLaw | _Relation]]]:
        """Return the laws of every scope with orders and lags read.

        Equations become relations.
        """
        return [
            (
                scope,
                [*OrdersPass._copy_with_orders(scope, laws, block, orders)],
            )
            for scope, laws, block in Compilation._get_required(compilation.lowered, 'lowered')
        ]

    @staticmethod
    def _get_program_variables(compilation: Compilation) -> set[str]:
        """Return the dotted names of the algebraic states linear programs determine.

        Linear programs, rather than equations, determine them.
        """
        return {
            reference.entry.name
            for scope, laws in Compilation._get_required(compilation.programs, 'programs')
            for law in laws
            for target in law._get_targets()
            if (reference := scope.references.get(target)) is not None
        }

    @staticmethod
    def _get_algebraic_symbols(blocks: list[_Block], orders: _Orders) -> list[Expression]:
        """Return the symbols of every algebraic state that equations determine.

        The states are those of the blocks.
        """
        symbols: list[Expression] = []
        for block in blocks:
            if block.node.interaction or block.node.is_agent:
                continue
            declarations = declarations_of(block.node.component_type, VariableKind.STATE)
            symbols += [
                item
                for variable in block.entries
                if variable in declarations and block.entries[variable].name in orders.algebraic
                for item in components_of(block.symbols[variable])
            ]
        return symbols

    @staticmethod
    def _get_unknowns_of(
        scopes: list[tuple[KernelScope, list[BaseLaw | _Relation]]],
        blocks: list[_Block],
        orders: _Orders,
    ) -> tuple[list[_Relation], dict[Expression, Expression]]:
        """Return the relations with those of one target added, and their unknowns.

        It gives the state of every unknown they solve for.
        """
        relations = OrdersPass._get_summed(
            [item for _, laws in scopes for item in laws if isinstance(item, _Relation)],
        )
        unknowns = {item: item for item in OrdersPass._get_algebraic_symbols(blocks, orders)}
        for relation in relations:
            unknowns.update(relation.highest)
        return relations, unknowns

    @staticmethod
    def _get_structure_issues(compilation: Compilation) -> list[Issue]:
        """Return the issue of a system with unmatched algebraic equations.

        Its equations of algebraic states cannot be matched to their unknowns.

        Args:
            compilation:
                The compilation, lowered as far as the pass reads.

        Returns:
            issues:
                The issue, or none for a system that matches or holds no algebraic state.
        """
        blocks = list(Compilation._get_required(compilation.layout, 'layout').blocks.values())
        orders = OrdersPass._get_orders_of(blocks, OrdersPass._get_program_variables(compilation))
        if not orders.algebraic:
            return []
        scopes = OrdersPass._get_scopes_of(compilation, orders)
        relations, unknowns = OrdersPass._get_unknowns_of(scopes, blocks, orders)
        references = {key: value for scope, _ in scopes for key, value in scope.references.items()}
        return EquationBlocksLowering._get_structure_issues(relations, unknowns, references, compilation.system.label)

    @staticmethod
    def _get_orders_of(blocks: list[_Block], programmed: set[str]) -> _Orders:
        """Return the orders above 1 and lags of every state, and the solved states.

        The states are those of the blocks, and the solved states are those equations determine.
        """
        orders, lags, algebraic, fractional = {}, {}, set(), {}
        for block in blocks:
            if block.node.interaction or block.node.is_agent:
                continue
            declarations = declarations_of(block.node.component_type, VariableKind.STATE)
            for variable, entry in block.entries.items():
                declaration = declarations.get(variable)
                if declaration is not None and declaration.derivatives:
                    orders[entry.name] = declaration.derivatives + 1
                if declaration is not None and declaration.is_fractional:
                    fractional[entry.name] = float(declaration.order)
                if declaration is not None and declaration.lags:
                    lags[entry.name] = declaration.lags
                if declaration is not None and declaration.algebraic and entry.name not in programmed:
                    algebraic.add(entry.name)
        return _Orders(orders, lags, frozenset(algebraic), fractional)

    @staticmethod
    def _get_companion_symbol(scope: KernelScope, item: Expression, suffix: str) -> Expression:
        """Return the symbol of a companion state of the state a symbol reads.

        It is in the same namespace and column, and read under the same alias, such as the neighbour `other` or the
        second other member `others[1]` of a hyperedge.
        """
        reference = scope.references[item]
        name = f'{reference.entry.name}{suffix}'
        alias = str(item).rpartition('__')[2] if '__' in str(item) else ''
        for other, candidate in scope.references.items():
            if (
                candidate.entry.name == name
                and candidate.column == reference.column
                and candidate.source == reference.source
                and (str(other).rpartition('__')[2] if '__' in str(other) else '') == alias
            ):
                return other
        error_msg = f'A law of {scope.owner} reads {name}, which is not a state or parameter it can read.'
        raise ValidationError(error_msg)

    @staticmethod
    def _substitute(
        value: object,
        scope: KernelScope,
        orders: _Orders,
        owner: str,
        highest: dict[Expression, Expression] | None = None,
    ) -> object:
        """Return a law value with derivatives and lags replaced by companion symbols.

        When `highest` is given, derivatives of a state's own order become placeholders that map to the symbol of the
        state's highest derivative, which an equation solves for. A parameter is constant in time, so its derivatives
        are zero, such as in `(m * v).diff(t)` for a constant mass `m`.
        """
        if isinstance(value, FreeModuleElement):
            return vector(OrdersPass._substitute(item, scope, orders, owner, highest) for item in value)
        if not isinstance(value, Expression):
            return value
        replacements = {}
        for call in BasePass._get_calls_of(value, 'derivative'):
            item, degree = call.operands()
            reference = scope.references.get(item)
            if reference is not None and not reference.is_state:
                replacements[call] = SR(0)
                continue
            order = orders.orders.get(reference.entry.name, 1) if reference is not None else 1
            if highest is not None and reference is not None and degree.is_integer() and int(degree) == order:
                top = item if order == 1 else OrdersPass._get_companion_symbol(scope, item, f'_d{order - 1}')
                placeholder = symbol(f'_highest_{top}')
                highest[placeholder] = top
                replacements[call] = placeholder
                continue
            if reference is None or not degree.is_integer() or not 0 < int(degree) < order:
                error_msg = (
                    f'{owner} uses {call}, but laws read the derivatives of a state only below its declared order, '
                    f'here {order}, the highest derivative its rate laws give. Give the state a rate law of a higher '
                    'derivative, such as RateLaw(x.diff(t, 2), ...), or state the derivative with a ConstraintLaw.'
                )
                raise ValidationError(error_msg)
            replacements[call] = OrdersPass._get_companion_symbol(scope, item, f'_d{int(degree)}')
        for call in BasePass._get_calls_of(value, 'lag'):
            item, steps = call.operands()
            reference = scope.references.get(item)
            kept = orders.lags.get(reference.entry.name, 0) if reference is not None else 0
            if reference is None or not steps.is_integer() or not 0 < int(steps) <= kept:
                error_msg = (
                    f'{owner} uses {call}, but the state keeps {kept} past values. Write a past value as `x(t=t - k)` '
                    'with a whole number of steps `k` of at least 1.'
                )
                raise ValidationError(error_msg)
            replacements[call] = OrdersPass._get_companion_symbol(scope, item, f'_lag{int(steps)}')
        return value.subs(replacements) if replacements else value

    @staticmethod
    def _get_state_order(law: RateLaw | NoiseLaw, scope: KernelScope, orders: _Orders) -> int:
        """Return the declared order of the state of a rate or noise law."""
        references = [scope.references.get(item) for item in components_of(law._get_targets()[0])]
        declared = {orders.orders.get(reference.entry.name, 1) for reference in references if reference is not None}
        return max(declared, default=1)

    @staticmethod
    def _check_order(law: RateLaw | NoiseLaw, scope: KernelScope, orders: _Orders) -> None:
        """Raise an error for a rate or noise law of another order than its state.

        Args:
            law:
                The rate or noise law.

            scope:
                The kernel scope of the owner of the law.

            orders:
                The declared orders and lags of the states.

        Raises:
            ValidationError:
                The law gives a derivative of another order than the order of its state.
        """
        references = [scope.references.get(item) for item in components_of(law._get_targets()[0])]
        names = ', '.join(sorted({reference.entry.name for reference in references if reference is not None}))
        order: float = OrdersPass._get_state_order(law, scope, orders)
        given = law._get_order()
        if given is not None and not float(given).is_integer():
            declared = {
                orders.fractional.get(reference.entry.name, 1.0) for reference in references if reference is not None
            }
            order = max(declared, default=1.0)
        if given is not None and given != order:
            stated = 'NoiseLaw' if isinstance(law, NoiseLaw) else 'RateLaw'
            error_msg = (
                f'A {stated} of {scope.owner} on {names} gives the derivative of order {given}, but the '
                f'state has order {order}. Write the law on the derivative of that order, such as `x.diff(t, {order})`.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _retarget(law: RateLaw | NoiseLaw, scope: KernelScope, orders: _Orders) -> RateLaw | NoiseLaw:
        """Return a rate or noise law that targets the highest derivative of its state."""
        items = components_of(law._get_targets()[0])
        order = OrdersPass._get_state_order(law, scope, orders)
        if order == 1:
            return law
        tops = [OrdersPass._get_companion_symbol(scope, item, f'_d{order - 1}') for item in items]
        target = vector(tops) if isinstance(law._get_targets()[0], FreeModuleElement) else tops[0]
        return BasePass._get_replaced(law, target=target)

    @staticmethod
    def _get_intrinsic_laws(scope: KernelScope, block: _Block, orders: _Orders) -> list[BaseLaw]:
        """Return the chains of higher-order states and the shifts of lagged states.

        The chain of every higher-order state is `x' = x_d1, ...`.
        """
        laws: list[BaseLaw] = []
        for variable, entry in block.entries.items():
            names = [variable, *(f'{variable}_d{index}' for index in range(1, orders.orders.get(entry.name, 1)))]
            laws += [
                RateLaw(getattr(scope.namespace, lower), getattr(scope.namespace, upper))
                for lower, upper in itertools.pairwise(names)
            ]
            shifted = [variable, *(f'{variable}_lag{index}' for index in range(1, orders.lags.get(entry.name, 0) + 1))]
            laws += [
                UpdateLaw(getattr(scope.namespace, older), getattr(scope.namespace, newer))
                for newer, older in itertools.pairwise(shifted)
            ]
        return laws

    @staticmethod
    def _get_relation(scope: KernelScope, law: ConstraintLaw, orders: _Orders) -> _Relation:
        """Return an equation law as a relation in highest derivative placeholders.

        The placeholders stand for the highest derivatives it contains.
        """
        left, right = law._get_sides()
        description = f'the equation {left} == {right} of {scope.owner}'
        if scope.pairs is not None:
            error_msg = f'Pair interaction {scope.owner} returns {description}. Pair interactions take only rate laws.'
            raise ValidationError(error_msg)
        highest: dict[Expression, Expression] = {}
        lhs = OrdersPass._substitute(SR(left), scope, orders, f'In {description}, it', highest)
        rhs = OrdersPass._substitute(SR(right), scope, orders, f'In {description}, it', highest)
        reference = scope.references.get(law.target) if isinstance(law.target, Expression) else None
        key = None if reference is None else (reference.entry.name, reference.column)
        target = None if key is None else law.target
        expression = SR(lhs) - SR(rhs)
        highest.update(
            {
                item: item
                for item in expression.variables()
                if item in scope.references and scope.references[item].entry.name in orders.algebraic
            },
        )
        return _Relation(scope, expression, highest, description, key, target)

    @staticmethod
    def _check_relation(relation: _Relation) -> None:
        """Raise an error for a relation with no highest state derivative to solve for."""
        if not relation.highest:
            description = relation.description
            error_msg = (
                f'{description[0].upper()}{description[1:]} contains no highest derivative of a state to solve for.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_summed(relations: list[_Relation]) -> list[_Relation]:
        """Return the relations with those of one target added into one."""
        groups: dict[tuple[str, int] | int, list[_Relation]] = {}
        for index, relation in enumerate(relations):
            groups.setdefault(index if relation.key is None else relation.key, []).append(relation)
        summed = []
        for group in groups.values():
            first = group[0]
            if len(group) > 1:
                references = {key: value for item in group for key, value in item.scope.references.items()}
                owner = ', '.join(dict.fromkeys(item.scope.owner for item in group))
                scope = KernelScope(owner, SimpleNamespace(), references, max(item.scope.rows for item in group))
                first = _Relation(
                    scope,
                    sum((item.expression for item in group), SR(0)),
                    {key: value for item in group for key, value in item.highest.items()},
                    ' + '.join(item.description for item in group),
                    first.key,
                    first.target,
                )
            summed.append(first)
        return summed

    @staticmethod
    def _get_ordered_law(scope: KernelScope, law: BaseLaw, orders: _Orders) -> BaseLaw:
        """Return a jump, event, renewal, or assignment law with orders lowered.

        Derivatives and lags are replaced and rates retargeted.
        """
        owner = f'A {law._get_name()} of {scope.owner}'
        if isinstance(law, JumpLaw):
            return JumpLaw(
                OrdersPass._substitute(law.rate, scope, orders, owner),
                law.changes,
                request=law.request,
                request_params=law.request_params,
            )
        if isinstance(law, EventLaw | _RenewalLaw):
            reset = {
                OrdersPass._substitute(SR(target), scope, orders, owner): (
                    value if BaseLaw._is_function(value) else OrdersPass._substitute(SR(value), scope, orders, owner)
                )
                for target, value in (law.reset or {}).items()
            }
            reset_value = reset if law.reset is not None else None
            if isinstance(law, _RenewalLaw):
                return BasePass._get_replaced(
                    law,
                    waiting=(
                        law.waiting
                        if BaseLaw._is_function(law.waiting)
                        else OrdersPass._substitute(SR(law.waiting), scope, orders, owner)
                    ),
                    reset=reset_value,
                )
            return BasePass._get_replaced(
                law,
                guard=(
                    law.guard
                    if BaseLaw._is_function(law.guard)
                    else OrdersPass._substitute(SR(law.guard), scope, orders, owner)
                ),
                reset=reset_value,
            )
        if not isinstance(law, RateLaw | NoiseLaw | UpdateLaw | _BoundaryLaw):
            return law
        value = OrdersPass._substitute(law.value, scope, orders, owner)
        if isinstance(law, RateLaw | NoiseLaw):
            return OrdersPass._retarget(BasePass._get_replaced(law, value=value), scope, orders)
        return BasePass._get_replaced(law, value=value)

    @staticmethod
    def _reads_derivatives(law: BaseLaw) -> bool:
        """Return whether a value of a law reads a derivative, such as `derivative(x, 1)`."""
        if isinstance(law, KERNEL_FREE_LAWS):
            return False
        values = [SR(item) for item in law._get_values() if isinstance(item, Expression)]
        return any(BasePass._get_calls_of(value, 'derivative') for value in values)

    @staticmethod
    def _copy_with_orders(
        scope: KernelScope,
        laws: list[BaseLaw],
        block: _Block,
        orders: _Orders,
    ) -> list[BaseLaw | _Relation]:
        """Return laws with derivatives and lags replaced and rates retargeted.

        Equations become relations, and chains are added.
        """
        for law in laws:
            if isinstance(law, RateLaw | NoiseLaw):
                OrdersPass._check_order(law, scope, orders)
        lowered = any(isinstance(law, ConstraintLaw) or OrdersPass._reads_derivatives(law) for law in laws)
        if not orders.orders and not orders.lags and not lowered:
            return list(laws)
        result: list[BaseLaw | _Relation] = []
        for law in laws:
            if isinstance(law, KERNEL_FREE_LAWS):
                result.append(law)
            elif isinstance(law, ConstraintLaw):
                result.append(OrdersPass._get_relation(scope, law, orders))
            else:
                result.append(OrdersPass._get_ordered_law(scope, law, orders))
        if not block.node.interaction:
            result += [
                item
                for law in OrdersPass._get_intrinsic_laws(scope, block, orders)
                for item in LowerComplexPass._split_law(
                    law,
                    scope.owner,
                    scope._get_state_name,
                )
            ]
        return result

    @staticmethod
    def _get_numeric_solution(rows: int, size: int, index: int) -> Callable[..., Array]:
        """Return a function that solves the linear system for one unknown.

        The function takes the matrix and right side entries.
        """

        def solve(t: float, *entries: npt.ArrayLike) -> Array:
            del t
            values = [np.broadcast_to(np.asarray(entry, dtype=float), (rows,)) for entry in entries]
            matrix_ = np.stack(values[: size * size], axis=-1).reshape(rows, size, size)
            right = np.stack(values[size * size :], axis=-1)
            return np.linalg.solve(matrix_, right[..., None])[..., 0][:, index]

        return solve

    @staticmethod
    def _get_checked_relations(scopes: list[tuple[KernelScope, list[BaseLaw | _Relation]]]) -> list[_Relation]:
        """Return the relations of scopes with those of one target added.

        Each is checked for a highest derivative.
        """
        relations = OrdersPass._get_summed(
            [item for _, laws in scopes for item in laws if isinstance(item, _Relation)],
        )
        for relation in relations:
            OrdersPass._check_relation(relation)
        return relations

    @staticmethod
    def _solve_equations(
        scopes: list[tuple[KernelScope, list[BaseLaw | _Relation]]],
    ) -> list[tuple[KernelScope, list[BaseLaw]]]:
        """Return scopes whose equations are replaced by rate laws on highest derivatives.

        They are the highest derivatives the equations solve for jointly.
        """
        relations = OrdersPass._get_checked_relations(scopes)
        kept = [(scope, [law for law in laws if not isinstance(law, _Relation)]) for scope, laws in scopes]
        if not relations:
            return kept
        highest: dict[Expression, Expression] = {}
        for relation in relations:
            highest.update(relation.highest)
        unknowns = list(highest)
        for relation in relations:
            for first in unknowns:
                for second in unknowns:
                    if not relation.expression.diff(first).diff(second).is_trivial_zero():
                        error_msg = (
                            f'{relation.description[0].upper()}{relation.description[1:]} is not linear in the highest '
                            f'derivative {highest[first]}. Write the equation so that highest derivatives appear '
                            'linearly.'
                        )
                        raise ValidationError(error_msg)
        descriptions = ', '.join(relation.description for relation in relations)
        if len(relations) != len(unknowns):
            error_msg = (
                f'{len(relations)} equations give {len(unknowns)} highest derivatives, '
                f'{", ".join(str(highest[item]) for item in unknowns)}, in {descriptions}. Give one equation per '
                'derivative.'
            )
            raise ValidationError(error_msg)
        zero = dict.fromkeys(unknowns, 0)
        coefficients = [[relation.expression.diff(item) for item in unknowns] for relation in relations]
        right = [-relation.expression.subs(zero) for relation in relations]
        references = {key: value for relation in relations for key, value in relation.scope.references.items()}
        rows = max(relation.scope.rows for relation in relations)
        owner = ', '.join(dict.fromkeys(relation.scope.owner for relation in relations))
        merged = KernelScope(owner, SimpleNamespace(), references, rows)
        laws: list[BaseLaw]
        if len(unknowns) <= EQUATION_UNKNOWNS:
            system = matrix(SR, coefficients)
            if system.det().simplify_full().is_trivial_zero():
                error_msg = f'The highest derivatives of {descriptions} cannot be solved for: the system is singular.'
                raise ValidationError(error_msg)
            solution = system.solve_right(vector([SR(item) for item in right]), check=False)
            laws = [RateLaw(highest[item], value) for item, value in zip(unknowns, solution, strict=True)]
        else:
            entries = [entry for row in coefficients for entry in row] + right
            laws = [
                RateLaw(
                    highest[item],
                    Call(OrdersPass._get_numeric_solution(rows, len(unknowns), index), tuple(entries)),
                )
                for index, item in enumerate(unknowns)
            ]
        return [*kept, (merged, laws)]

    @staticmethod
    def _get_exact_solution(relations: list[_Relation]) -> list[Expression] | None:
        """Return the unique explicit solution of static equations for their targets.

        It is `None` when Sage finds none.
        """
        unknowns = [item.target for item in relations]
        reduced = {
            name
            for item in relations
            for call in _Reduction._get_all_in(item.expression)
            for name in call.call.variables()
        }
        if len(relations) > EQUATION_UNKNOWNS or reduced & set(unknowns):
            return None
        known = {name for item in relations for name in item.expression.variables()}
        try:
            solutions = solve([item.expression == 0 for item in relations], unknowns, solution_dict=True)
        except TypeError:
            return None
        if len(solutions) != 1 or any(item not in solutions[0] for item in unknowns):
            return None
        values = [SR(solutions[0][item]) for item in unknowns]
        explicit = all(set(value.variables()) <= known - set(unknowns) for value in values)
        return values if explicit else None

    @staticmethod
    def _solve_static(
        scopes: list[tuple[KernelScope, list[BaseLaw | _Relation]]],
    ) -> list[tuple[KernelScope, list[BaseLaw]]]:
        """Return scopes whose equations are replaced by updates or residual rates.

        The updates are those of an exact solution, and else the rates are those of their residuals. An equation without
        a state as its target is left out, since the compiler reports it.
        """
        declared = [item for _, laws in scopes for item in laws if isinstance(item, _Relation)]
        relations = OrdersPass._get_summed([item for item in declared if item.key is not None])
        kept = [(scope, [law for law in laws if not isinstance(law, _Relation)]) for scope, laws in scopes]
        if not relations:
            return kept
        values = OrdersPass._get_exact_solution(relations)
        solved: list[tuple[KernelScope, list[BaseLaw]]]
        if values is None:
            solved = [(item.scope, [RateLaw(item.target, item.expression)]) for item in relations]
        else:
            pairs = zip(relations, values, strict=True)
            solved = [(item.scope, [UpdateLaw(item.target, value)]) for item, value in pairs]
        return [*kept, *solved]
