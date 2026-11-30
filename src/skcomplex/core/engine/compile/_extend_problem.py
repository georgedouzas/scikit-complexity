"""Add the part of one form to the problem, such as the encounters, the flows, or the fields."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression

from ...components import Observable
from ...components.laws import NoiseLaw
from ...enums import FormKind
from ...errors import PipelineError, ValidationError
from ...types import Array
from ..problems import Layout
from ..problems._field_element import _FieldElement
from ..problems._kernel_scope import KernelScope
from ..problems._law_kernel import LawKernel, _Output
from ..problems._lowered_kernels import LoweredKernels
from ..problems._problem import _FractionalRows
from ._base import BaseCompiler, BasePass
from ._check_fractional_noise import CheckFractionalNoisePass
from ._compilation import Compilation
from ._field_lowering import FieldLowering
from ._fractional_form import FractionalFormPass, _FractionalState

PARTS = ('encounters', 'fields', 'flows', 'fractional', 'topology')


class ExtendProblemPass(BasePass):
    """A pass that adds the part of one form to the problem.

    The problem that `ProblemPass` assembles holds what every form shares, and this pass adds the part of a form. With
    `part='encounters'` it adds the encounter laws, for a solver of densities of classes. With `part='flows'` it adds
    the network of stocks and flows, so a run records the amount every flow moves, such as the water that leaves a tub
    through its drain. With `part='topology'` it adds the changes of the shape of networks, such as the newcomer of a
    growing network and the links it makes. With `part='fields'` it adds the largest stable time step, the linear
    terms, the finite volumes, the fixed nodes, and the observables of fields that apply an operator, such as the
    gradient of a temperature. With `part='fractional'` it adds the rows that every fractional noise law drives and the
    order of every state, which a fractional solver reads.

    Read more in the user guide, under Extend the library.

    Args:
        part:
            The part the pass adds, `'encounters'`, `'fields'`, `'flows'`, `'fractional'`, or `'topology'`.

    See Also:
        ProblemPass: Assembles the problem the pass extends.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.engineering.processes import BathtubSystem
        >>> from skcomplex.systems.mathematics.fractional_dynamics import FractionalRelaxationSystem
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> from skcomplex.systems.physics.heat import HeatDiffusionSystem
        >>> from skcomplex.systems.social.opinion_dynamics import KineticOpinionSystem
        >>> len(PassCompiler().prepare(KineticOpinionSystem()).run().compilation_.problem.encounters)
        1
        >>> PassCompiler().prepare(BathtubSystem()).run().compilation_.problem.transfer_network.quantities
        {'water': ('tub.water',)}
        >>> compilation = PassCompiler().prepare(BarabasiAlbertSystem()).run().compilation_
        >>> [request.owner for request in compilation.problem.topology.requests]
        ['growth']
        >>> PassCompiler().prepare(HeatDiffusionSystem()).run().compilation_.problem.stable_step
        0.25
        >>> PassCompiler().prepare(FractionalRelaxationSystem()).run().compilation_.problem.orders.tolist()
        [0.6]
    """

    def __init__(self, part: str = 'encounters') -> None:
        self.part = part

    def _check(self) -> None:
        """Raise an error for an unknown part.

        Raises:
            ValidationError:
                The part is not one of the choices.
        """
        super()._check()
        if self.part not in PARTS:
            error_msg = f'The part of ExtendProblemPass is {self.part!r}. Choose one of {", ".join(map(repr, PARTS))}.'
            raise ValidationError(error_msg)

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        reads = {
            'encounters': ('encounters',),
            'flows': ('transfer_network',),
            'topology': ('topology',),
            'fields': ('limits', 'volume_limits', 'linear', 'volumes', 'constrained', 'layout', 'specs'),
            'fractional': ('kernels', 'nodes', 'layout'),
        }
        return ('problem', *reads[self.part])

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('problem',)

    @staticmethod
    def _get_observed_kernel(
        compilation: Compilation,
        spec: KernelScope,
        path: str,
        observable: Observable,
    ) -> LawKernel | None:
        """Return the kernel of an observable of a field.

        It is `None` when its expression applies no field operator.
        """
        expression = observable.expression(spec.namespace) if callable(observable.expression) else observable.expression
        if not isinstance(expression, Expression) or not FieldLowering._has_operators(expression):
            return None
        observed = replace(spec, owner=f'observable {path}')
        lowering = FieldLowering(observed).prepare(compilation)
        lowered = lowering._lower(expression)
        _, added = lowering.added_.get(id(observed), (observed, {}))
        declarations = Compilation._get_required(compilation.layout, 'layout')
        return LawKernel(
            path,
            declarations.time,
            {**observed.references, **added},
            spec.rows,
            Layout(tuple(declarations.states)),
            layout_parameters=Layout(tuple(declarations.parameters)),
            outputs=[_Output(None, SR(lowered))],
        ).prepare()

    @staticmethod
    def _get_observed(compilation: Compilation) -> dict[str, LawKernel]:
        """Return the kernel of every field observable that applies field operators.

        The kernels are given by path.
        """
        specs = {
            spec.owner: spec
            for spec, block in Compilation._get_required(compilation.specs, 'specs')
            if spec.owner == block.node.path and isinstance(block.node.component, _FieldElement)
        }
        kernels = {}
        for scope, observable in BaseCompiler._get_observables_of(compilation.system):
            path = f'{scope}/{observable.label}' if scope else observable.label
            group = f'{scope}/{observable.group}' if scope else observable.group
            spec = specs.get(group or '')
            if spec is not None:
                kernel = ExtendProblemPass._get_observed_kernel(compilation, spec, path, observable)
                if kernel is not None:
                    kernels[path] = kernel
        return kernels

    @staticmethod
    def _get_hurst_function(kernel: LawKernel, hurst: object) -> Callable[[Array], Array]:
        """Return the function of the parameter vector that gives the Hurst index.

        It gives the index of every row of a noise kernel.
        """
        rows = kernel.rows
        if SR(hurst).is_numeric():
            value = float(SR(hurst))
            return lambda p: np.full(rows, value)
        reference = kernel.references[SR(hurst)]
        empty = np.zeros(0)
        return lambda p: np.broadcast_to(np.asarray(reference.get_column_of(empty, p), dtype=float), (rows,)).copy()

    @staticmethod
    def _get_fractional_rows(lowered: LoweredKernels) -> tuple[_FractionalRows, ...]:
        """Return the noise rows that noise laws with a Hurst index drive.

        They are in the order of the noise rows.
        """
        rows, position = [], 0
        for kernel in lowered.kernels[NoiseLaw]:
            for item in kernel.outputs:
                spec, law = lowered.laws[id(item)]
                if isinstance(law, NoiseLaw) and law.hurst is not None:
                    if not isinstance(spec, KernelScope):
                        error_msg = f'The fractional noise law of output {id(item)} has no kernel spec.'
                        raise TypeError(error_msg)
                    positions = position + np.arange(kernel.rows, dtype=np.intp)
                    description = CheckFractionalNoisePass._get_fractional_description(spec, law)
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
        """Return the order of every state component.

        It is 1 for the states outside the fractional ones.
        """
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

    def _run(self, inputs: object = None) -> None:
        """Add the part of the pass to the problem."""
        compilation = self.compilation_
        problem = Compilation._get_required(compilation.problem, 'problem')
        if self.part == 'fields':
            self._add_fields()
        elif self.part == 'fractional':
            self._add_fractional()
        elif self.part == 'encounters' and compilation.encounters:
            compilation.problem = replace(problem, encounters=compilation.encounters)
        elif self.part == 'flows':
            compilation.problem = replace(
                problem,
                transfer_network=Compilation._get_required(compilation.transfer_network, 'transfer_network'),
            )
        elif self.part == 'topology':
            compilation.problem = replace(problem, topology=compilation.topology)
