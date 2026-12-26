"""Define the backend that evaluates laws with NumPy, the default."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import replace

from ..._tags import BackendTags, Tags
from ...components.laws.terms import JumpTerm, NoiseTerm, RateTerm, UpdateTerm
from ...enums import FormKind
from ...errors import ValidationError
from ...types import VectorFunction
from ..problems._law_kernel import LawKernel
from ..problems._lowered_kernels import LoweredKernels, _BoundaryLaw
from ..problems._neighborhood_kernel import _ReductionSchedule
from ._base import LAW_FORMS, NOISE_KINDS, BaseBackend, _LoweredFunctions


class NumpyBackend(BaseBackend):
    """A backend that evaluates every law with NumPy array operations, the default.

    It writes the rate function `f(t, x, p)` of `x' = f(t, x, p)`, or the next state of a map, as NumPy operations on
    whole arrays, so it needs no compiling and runs any law the system can compile, as in
    `System(..., backend=NumpyBackend())`. It suits small systems and checks the results of the other backends. A
    reaction network, a predator and its prey, and a small market all run on it by default.

    Read more in the user guide, under Backends.

    See Also:
        NumbaBackend: Compiles the functions to machine code for large groups.
        JaxBackend: Writes functions that JAX differentiates.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.engine.backends import NumpyBackend
        >>> from skcomplex.systems import System
        >>> system = System(elements=[Element('herd', values={'x': 2.0})], backend=NumpyBackend())
        >>> system.prepare().simulate(horizon=0).problem.backend
        'numpy'
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the backend runs and can do."""
        return Tags(
            'backend',
            backend_tags=BackendTags(
                time=frozenset({'continuous', 'discrete', 'static'}),
                law_forms=LAW_FORMS,
                noise=NOISE_KINDS,
                orders=frozenset({'fractional', 'integer'}),
                neighbor_sets=True,
            ),
        )

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the backend that problems record."""
        return 'numpy'

    def _apply(self, inputs: LoweredKernels | None) -> None:
        """Set the numeric functions of the form of the kernels, evaluated with NumPy.

        Args:
            inputs:
                The kernels of a problem.

        Raises:
            ValidationError:
                No kernels are passed.
        """
        if inputs is None:
            error_msg = f'{type(self).__name__} runs on the kernels of a problem. Pass a `LoweredKernels` to `apply`.'
            raise ValidationError(error_msg)
        form, size, kernels = inputs.form, inputs.size, inputs.kernels
        boundary = kernels.get(_BoundaryLaw)
        lowering = _LoweredFunctions(
            drift=(
                BaseBackend._get_adding_function(kernels.get(RateTerm, []), size)
                if form in (FormKind.ODE, FormKind.FRACTIONAL, FormKind.SDE, FormKind.STATIC)
                else None
            ),
            diffusion=(
                BaseBackend._get_concatenating_function(kernels.get(NoiseTerm, [])) if form == FormKind.SDE else None
            ),
            propensities=(
                BaseBackend._get_concatenating_function(kernels.get(JumpTerm, [])) if form == FormKind.JUMP else None
            ),
            jumps=(
                LawKernel._jump_channels(kernels.get(JumpTerm, []), inputs.jump_changes)
                if form == FormKind.JUMP
                else ()
            ),
            update=(
                BaseBackend._get_assigning_function(kernels.get(UpdateTerm, []))
                if form in (FormKind.DISCRETE, FormKind.STATIC)
                else None
            ),
            boundary=BaseBackend._get_assigning_function(boundary) if boundary else None,
        )
        if form == FormKind.SDE:
            rows, columns, processes, blocks = LawKernel._lower_noise(kernels.get(NoiseTerm, []))
            lowering = replace(
                lowering,
                noise_rows=rows,
                noise_columns=columns,
                n_processes=processes,
                noise_blocks=blocks,
            )
        self.functions_ = self._copy_with_reductions(lowering, inputs.reductions, kernels)

    @staticmethod
    def _copy_with_reductions(
        lowering: _LoweredFunctions,
        reductions: _ReductionSchedule | None,
        kernels: Mapping[type, list[LawKernel]] | None = None,
    ) -> _LoweredFunctions:
        """Return a lowering whose functions evaluate the reductions before their kernels."""
        if reductions is None or not reductions.steps:
            return lowering
        return replace(
            lowering,
            drift=NumpyBackend._get_wrapped(lowering.drift, RateTerm, reductions, kernels),
            diffusion=NumpyBackend._get_wrapped(lowering.diffusion, NoiseTerm, reductions, kernels),
            propensities=NumpyBackend._get_wrapped(lowering.propensities, JumpTerm, reductions, kernels),
            update=NumpyBackend._get_wrapped(lowering.update, UpdateTerm, reductions, kernels),
            boundary=NumpyBackend._get_wrapped(lowering.boundary, _BoundaryLaw, reductions, kernels),
        )

    @staticmethod
    def _get_wrapped(
        function: VectorFunction | None,
        kind: type,
        reductions: _ReductionSchedule,
        kernels: Mapping[type, list[LawKernel]] | None,
    ) -> VectorFunction | None:
        """Return a function that evaluates the reductions before it."""
        if kernels is None or any(kernel.reads_reductions for kernel in kernels.get(kind, [])):
            return reductions.wrap(function)
        return function
