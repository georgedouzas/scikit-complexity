"""Give a problem with a state of fractional order the fractional kind."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from dataclasses import dataclass

from ....components.spaces._continuous_time import _ContinuousTime
from ....enums import FormKind, OrderKind, VariableKind
from ....errors import BackendError, SolverError
from ..._utils import declarations_of
from ...backends import BaseBackend
from ...problems._composite_system import _CompositeSystem
from .._base import BaseCompiler, BasePass
from .._compilation import Compilation, _CensusRecord, _Node
from .._forms import FORMS
from .._issue import Issue


@dataclass(frozen=True)
class _FractionalState:
    """State of fractional order with the path of its component.

    Args:
        path:
            The path of the element or group.

        name:
            The dotted name of the state.

        order:
            The order of the state.
    """

    path: str
    name: str
    order: float


class FractionalFormPass(BasePass):
    """A pass that makes a problem with a state of fractional order fractional.

    A state of order `alpha` in `(0, 1)` changes with a memory of its whole past, such as the relaxation of a
    viscoelastic material. The pass checks the order, the time, and the solver and backend, and makes the problem
    fractional.

    Read more in the user guide, under Extend the library.

    See Also:
        FormPass: Finds the kind of other problems.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.mathematics.fractional_dynamics import FractionalRelaxationSystem
        >>> compilation = PassCompiler().prepare(FractionalRelaxationSystem()).run().compilation_
        >>> compilation.form.value
        'fractional differential equations'
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('form', 'nodes', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('form',)

    def _run(self, inputs: object = None) -> None:
        """Give the problem the fractional form when an owned state has a fractional order."""
        compilation = self.compilation_
        if compilation.form == FormKind.ODE and self._get_owned_fractional(compilation):
            compilation.form = FormKind.FRACTIONAL

    @staticmethod
    def _get_declared_times(
        system: _CompositeSystem,
        scope: str = '',
        inherited: type | None = None,
    ) -> dict[str, type | None]:
        """Return the class of the declared time of every system of a tree by path.

        A nested system without a time of its own inherits the time of its parent.

        Args:
            system:
                The root of the tree.

            scope:
                The path of the system.

            inherited:
                The time of the parent system.

        Returns:
            times:
                The time class of every system by path, such as continuous time, or `None` for a system without one.
        """
        time = type(system.time) if system.time is not None else inherited
        times = {scope: time}
        for child in system.systems:
            path = f'{scope}/{child.label}' if scope else child.label
            times.update(FractionalFormPass._get_declared_times(child, path, time))
        return times

    @staticmethod
    def _get_fractional_states(nodes: list[_Node]) -> list[_FractionalState]:
        """Return every state of a fractional order of the elements and groups of a system.

        Args:
            nodes:
                The nodes of the system.

        Returns:
            states:
                The states of a fractional order, in tree order.
        """
        found = []
        for node in nodes:
            if node.interaction:
                continue
            for name, declaration in declarations_of(node.component_type, VariableKind.STATE).items():
                if declaration.is_fractional:
                    found.append(_FractionalState(node.path, f'{node.path}.{name}', declaration.order))
        return found

    @staticmethod
    def _get_owned_fractional(compilation: Compilation) -> list[_FractionalState]:
        """Return the fractional states of the owners that the layout declares.

        Agents are left out.
        """
        declared = {entry.name for entry in Compilation._get_required(compilation.layout, 'layout').states}
        owners = compilation.owners
        return [
            item
            for item in FractionalFormPass._get_fractional_states(Compilation._get_required(compilation.nodes, 'nodes'))
            if item.name in declared and (owners is None or item.path in owners)
        ]

    @staticmethod
    def _support_issues(
        states: list[_FractionalState],
        solver: object,
        backend: BaseBackend | None,
    ) -> list[Issue]:
        """Return the fractional states the solver or backend passed does not integrate."""
        issues = []
        for item in states:
            orders = BaseCompiler._get_solver_tags(solver).orders if solver is not None else frozenset()
            if orders and OrderKind.FRACTIONAL not in orders:
                message = (
                    f'The solver {type(solver).__name__} does not integrate {item.name}, a state of order {item.order}.'
                )
                fix = 'Pass a solver that integrates fractional orders, such as `FractionalABMSolver`.'
                issues.append(Issue('order-unsupported', item.path, message, fix, error=SolverError))
            orders = BaseCompiler._get_backend_tags(backend).orders if backend is not None else frozenset()
            if orders and OrderKind.FRACTIONAL not in orders:
                message = (
                    f'The backend {type(backend).__name__} does not run {item.name}, a state of order {item.order}.'
                )
                fix = 'Pass a backend that runs fractional orders.'
                issues.append(Issue('order-unsupported', item.path, message, fix, error=BackendError))
        return issues

    @staticmethod
    def _get_law_issues(states: list[_FractionalState], records: list[_CensusRecord]) -> list[Issue]:
        """Return the laws on fractional states that take the problem off its forms.

        The class of the law takes the problem off the ODE and fractional forms.
        """
        names = {item.name for item in states}
        ode = set().union(*(kinds for kinds, form in FORMS.items() if form == FormKind.ODE))
        others = tuple(set().union(*(kinds for kinds, form in FORMS.items() if form != FormKind.ODE)) - ode)
        issues = []
        for record in records:
            targets = sorted({entry.name for entry in record.targets} & names)
            if not targets or not isinstance(record.law, others):
                continue
            name = record.law._get_name()
            message = (
                f'The {name} of {record.path} targets {", ".join(targets)}, a state of a fractional order, but no '
                f'fractional solver runs {name}.'
            )
            fix = 'Declare an integer order, or change the state with rate laws alone.'
            issues.append(Issue('solver-unsupported', record.path, message, fix, error=SolverError))
        return issues

    @staticmethod
    def _get_order_issues(compilation: Compilation) -> list[Issue]:
        """Return the fractional states with a bad order, time, or support.

        The order is outside `(0, 1)`, the time is not continuous, or there is no support.

        Args:
            compilation:
                The compilation state after planning.

        Returns:
            issues:
                The issues.
        """
        states = FractionalFormPass._get_fractional_states(Compilation._get_required(compilation.nodes, 'nodes'))
        if not states:
            return []
        times = FractionalFormPass._get_declared_times(compilation.system)
        issues = []
        for item in states:
            if not 0 < item.order < 1:
                message = (
                    f'The state {item.name} declares the order {item.order}, which is neither an integer nor in (0, 1).'
                )
                fix = 'Declare a fractional order in the interval (0, 1), or an integer order of at least 1.'
                issues.append(Issue('fractional-order', item.path, message, fix))
            time = times.get(item.path.rpartition('/')[0])
            if time is not None and time is not _ContinuousTime:
                message = (
                    f'The state {item.name} has the fractional order {item.order}, but the system declares {time} time.'
                )
                fix = 'Declare continuous time, the only time in which fractional derivatives are defined.'
                issues.append(Issue('fractional-time', item.path, message, fix))
        issues += FractionalFormPass._get_law_issues(
            states,
            Compilation._get_required(compilation.census, 'census').records,
        )
        return issues + FractionalFormPass._support_issues(states, compilation.solver, compilation.backend)
