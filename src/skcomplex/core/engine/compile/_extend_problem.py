"""Add the encounters, flows, topology, fields, or fractional rows to a problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression

from ...components.laws import NoiseLaw
from ...enums import FormKind
from ...errors import PipelineError, ValidationError
from ...types import Array, Observable
from ..problems import Layout
from ..problems._field_element import FieldElement
from ..problems._kernel_scope import KernelScope
from ..problems._law_kernel import LawKernel, _Output
from ..problems._lowered_kernels import LoweredKernels
from ..problems._problem import _FractionalRows
from ._base import BaseCompiler, BasePass
from ._check_fractional_noise import CheckFractionalNoisePass
from ._compilation import Compilation
from ._field_lowering import FieldLowering
from ._fractional_form import FractionalFormPass, _FractionalState
from ._observer import Observer

FORMS = ('encounters', 'fields', 'flows', 'fractional', 'topology')


class ExtendProblemPass(BasePass):
    """A pass that adds what one form needs to the problem.

    The problem that `ProblemPass` assembles holds what every form shares, and this pass adds what a form needs. With
    `form='encounters'` it adds the encounter laws, for a solver of densities of classes. With `form='flows'` it adds
    the network of stocks and flows, so a run records the amount every flow moves, such as the water that leaves a tub
    through its drain. With `form='topology'` it adds the changes of the shape of networks, such as the newcomer of a
    growing network and the links it makes. With `form='fields'` it adds the largest stable time step, the linear
    terms, the finite volumes, the fixed nodes, and the observables of fields that apply an operator, such as the
    gradient of a temperature. With `form='fractional'` it adds the rows that every fractional noise law drives and the
    order of every state, which a fractional solver reads.

    Read more in the user guide, under Extend the library.

    Args:
        form:
            The form whose needs the pass adds, `'encounters'`, `'fields'`, `'flows'`, `'fractional'`, or `'topology'`.

    See Also:
        ProblemPass: Assembles the problem the pass extends.

    Examples:
        >>> from typing import Annotated
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Quantity
        >>> class Tub(Element):
        ...     def __init__(self, label, *, water: Annotated[float, Quantity('water')] = 50.0):
        ...         super().__init__(label)
        ...         self.water = water
        >>> flows = Interaction('flows', roles={'target': 'tub'}, laws=lambda s: [
        ...     RateLaw({s.target.water: 1}, 5.0, label='faucet'), RateLaw({s.target.water: -1}, 5.0, label='drain')])
        >>> system = System(elements=[Tub('tub')], interactions=[flows])
        >>> PassCompiler().prepare(system).apply().compilation_.problem.transfer_network.quantities
        {'water': ('tub.water',)}
    """

    def __init__(self, form: str = 'encounters') -> None:
        self.form = form

    def _check(self) -> None:
        """Raise an error for an unknown form."""
        super()._check()
        if self.form not in FORMS:
            error_msg = f'The form of ExtendProblemPass is {self.form!r}. Choose one of {", ".join(map(repr, FORMS))}.'
            raise ValidationError(error_msg)

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        reads = {
            'encounters': ('encounters',),
            'flows': ('transfer_network',),
            'topology': ('topology',),
            'fields': ('limits', 'volume_limits', 'linear', 'volumes', 'constrained', 'layout', 'scopes'),
            'fractional': ('kernels', 'nodes', 'layout'),
        }
        return ('problem', *reads[self.form])

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('problem',)

    @staticmethod
    def _get_observed_kernel(
        compilation: Compilation,
        scope: KernelScope,
        path: str,
        observable: Observable,
        holder: str,
    ) -> LawKernel | None:
        """Return the kernel of an observable of a field."""
        declarations = Compilation._get_required(compilation.layout, 'layout')
        system, shared = Observer(declarations, {})._get_scalars(holder, scope.owner)
        namespace = SimpleNamespace(**{**vars(system), **vars(scope.namespace)})
        expression = observable.expression(namespace) if callable(observable.expression) else observable.expression
        if not isinstance(expression, Expression) or not FieldLowering._has_operators(expression):
            return None
        references = {**shared, **scope.references}
        observed = replace(scope, owner=f'observable {path}', namespace=namespace, references=references)
        lowering = FieldLowering(observed).prepare(compilation)
        lowered = lowering._lower(expression)
        _, added = lowering.added_.get(id(observed), (observed, {}))
        return LawKernel(
            path,
            declarations.time,
            {**observed.references, **added},
            scope.rows,
            Layout(tuple(declarations.states)),
            layout_parameters=Layout(tuple(declarations.parameters)),
            outputs=[_Output(None, SR(lowered))],
        ).prepare()

    @staticmethod
    def _get_observed(compilation: Compilation) -> dict[str, LawKernel]:
        """Return the kernel of every field observable that applies field operators."""
        scopes = {
            scope.owner: scope
            for scope, block in Compilation._get_required(compilation.scopes, 'scopes')
            if scope.owner == block.node.path and isinstance(block.node.component, FieldElement)
        }
        kernels = {}
        for holder, observable in BaseCompiler._get_observables_of(compilation.system):
            path = f'{holder}/{observable.label}' if holder else observable.label
            group = f'{holder}/{observable.group}' if holder else observable.group
            scope = scopes.get(group or '')
            if scope is not None:
                kernel = ExtendProblemPass._get_observed_kernel(compilation, scope, path, observable, holder)
                if kernel is not None:
                    kernels[path] = kernel
        return kernels

    @staticmethod
    def _get_hurst_function(kernel: LawKernel, hurst: object) -> Callable[[Array], Array]:
        """Return the function of the parameter vector that gives the Hurst index."""
        rows = kernel.rows
        if SR(hurst).is_numeric():
            value = float(SR(hurst))
            return lambda p: np.full(rows, value)
        reference = kernel.references[SR(hurst)]
        empty = np.zeros(0)
        return lambda p: np.broadcast_to(np.asarray(reference.get_column_of(empty, p), dtype=float), (rows,)).copy()

    @staticmethod
    def _get_fractional_rows(lowered: LoweredKernels) -> tuple[_FractionalRows, ...]:
        """Return the noise rows that noise laws with a Hurst index drive."""
        rows, position = [], 0
        for kernel in lowered.kernels[NoiseLaw]:
            for item in kernel.outputs:
                scope, law = lowered.laws[id(item)]
                if isinstance(law, NoiseLaw) and law.hurst is not None:
                    if not isinstance(scope, KernelScope):
                        error_msg = f'The fractional noise law of output {id(item)} has no kernel scope.'
                        raise TypeError(error_msg)
                    positions = position + np.arange(kernel.rows, dtype=np.intp)
                    description = CheckFractionalNoisePass._get_fractional_description(scope, law)
                    rows.append(
                        _FractionalRows(
                            description,
                            positions,
                            ExtendProblemPass._get_hurst_function(kernel, law.hurst),
                        ),
                    )
                position += kernel.rows
        return tuple(rows)

    @staticmethod
    def _get_state_orders(states: list[_FractionalState], layout: Layout) -> Array:
        """Return the order of every state component."""
        orders = np.ones(layout.size)
        for item in states:
            orders[layout.get_entry(item.name).indices] = item.order
        return orders

    def _add_fields(self) -> None:
        """Add the discretizations of the fields to the problem."""
        compilation = self.compilation_
        problem = Compilation._get_required(compilation.problem, 'problem')
        constrained, limits, volume_limits = compilation.constrained, compilation.limits, compilation.volume_limits
        linear, volumes = compilation.linear, compilation.volumes
        if constrained is None or limits is None or volume_limits is None or linear is None or volumes is None:
            error_msg = 'ExtendProblemPass reads the fields of the field functions, which no pass wrote.'
            raise PipelineError(error_msg)
        indices, values = constrained
        initial_state = problem.initial_state.copy()
        initial_state[indices] = values
        compilation.problem = replace(
            problem,
            initial_state=initial_state,
            stable_step=min(limits, default=None),
            diffusive_limits=tuple(volume_limits),
            linear=tuple(linear),
            volumes=volumes,
            constrained=indices,
            observed=self._get_observed(compilation),
        )

    def _add_fractional(self) -> None:
        """Add the fractional noise rows and the state orders to the problem."""
        compilation = self.compilation_
        problem = Compilation._get_required(compilation.problem, 'problem')
        lowered = Compilation._get_required(compilation.kernels, 'kernels')
        compilation.problem = replace(
            problem,
            fractional=self._get_fractional_rows(lowered) if problem.form == FormKind.SDE else (),
            orders=(
                self._get_state_orders(FractionalFormPass._get_owned_fractional(compilation), problem.states)
                if problem.form == FormKind.FRACTIONAL
                else np.zeros(0)
            ),
        )

    def _apply(self, inputs: object = None) -> None:
        """Add what the form of the pass needs to the problem."""
        compilation = self.compilation_
        problem = Compilation._get_required(compilation.problem, 'problem')
        if self.form == 'fields':
            self._add_fields()
        elif self.form == 'fractional':
            self._add_fractional()
        elif self.form == 'encounters' and compilation.encounters:
            compilation.problem = replace(problem, encounters=compilation.encounters)
        elif self.form == 'flows':
            compilation.problem = replace(
                problem,
                transfer_network=Compilation._get_required(compilation.transfer_network, 'transfer_network'),
            )
        elif self.form == 'topology':
            compilation.problem = replace(problem, topology=compilation.topology)
