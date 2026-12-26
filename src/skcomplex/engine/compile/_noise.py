"""Add to the drift the correction of every noise law that is not in the Itô form."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Number

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws._noise import NOISE_CONVENTIONS
from ...components.laws.terms import BaseTerm, NoiseTerm, RateTerm
from ...errors import ValidationError
from ...types import ProcessKey
from .._utils import _WienerProcess, components_of
from ..problems._kernel_scope import KernelScope
from ._base import BasePass
from ._compilation import Compilation, _Declarations


@dataclass(frozen=True)
class _NoiseTerm:
    """Amplitude of a noise law on one state component, with the process it draws."""

    scope: KernelScope
    law: NoiseTerm
    target: Expression
    state: tuple[str, int]
    amplitude: object
    process: object


class NoisePass(BasePass):
    """A pass that adds the drift correction of every noise law of another convention.

    The solvers integrate noise in the Itô form. A noise law in the Stratonovich form, whose amplitude depends on the
    state, adds a drift, and the pass writes that drift as a rate law, so the solver gives the same paths.

    Read more in the user guide, under Extend the library.

    See Also:
        ConservedNoisePass: Writes noise that conserves a field.

    Examples:
        >>> from sage.all__sagemath_symbolics import sqrt
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems import System
        >>> drift = Interaction('drift', roles={'target': 'variables'}, constants={'D': 0.5},
        ...     laws=lambda s: [DynamicLaw(
        ...         target=s.target.x, noise=sqrt(2 * s.D) * s.target.x, noise_params={'convention': 'stratonovich'})])
        >>> system = System(elements=[Element('variables', values={'x': 1.0})], interactions=[drift])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [law.value for _, laws in compilation.corrected for law in laws][-1]
        1.0*D_drift*x_variables
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('delayed', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('corrected',)

    def _apply(self, inputs: object = None) -> None:
        """Add the drift corrections of the noise laws."""
        compilation = self.compilation_
        compilation.corrected = self._copy_with_noise_corrections(
            Compilation._get_required(compilation.delayed, 'delayed'),
            Compilation._get_required(compilation.layout, 'layout'),
        )

    @staticmethod
    def _reads_state(term: _NoiseTerm, state: tuple[str, int]) -> bool:
        """Check whether the amplitude of a noise term depends on a state component."""
        amplitude = SR(term.amplitude)
        return any(
            (reference.entry.name, reference.column) == state and not amplitude.diff(item).is_zero()
            for item in amplitude.variables()
            if (reference := term.scope.references.get(item)) is not None and reference.is_state
        )

    @staticmethod
    def _get_noise_correction(
        term: _NoiseTerm,
        terms: list[_NoiseTerm],
        wieners: Mapping[str, _WienerProcess],
    ) -> BaseTerm | None:
        """Return the drift correction `alpha sum C_jl G_kl dG_ij/dx_k` of a noise term."""
        alpha = NOISE_CONVENTIONS[term.law.convention]
        if not alpha:
            return None
        if not isinstance(term.amplitude, Expression | Number):
            error_msg = (
                f'The {term.law.convention} noise law of {term.scope.owner} has an amplitude that is not symbolic, so '
                'the drift correction of its convention, which needs the derivative of the amplitude, is unknown. '
                "Write the amplitude as an expression, or use convention='ito' and add the correction "
                '`alpha g dg/dx` as a rate law.'
            )
            raise ValidationError(error_msg)
        amplitude = SR(term.amplitude)
        parts = []
        for other in terms:
            covariance = NoisePass._get_process_covariance(term.process, other.process, wieners)
            if not covariance:
                continue
            if other.scope is not term.scope:
                if NoisePass._reads_state(term, other.state):
                    error_msg = (
                        f'The {term.law.convention} noise law of {term.scope.owner} depends on {other.state[0]}, which '
                        f'a noise law of {other.scope.owner} drives through a shared process, so its drift correction '
                        'is out of scope. Use the Itô convention, or write both laws in one component.'
                    )
                    raise ValidationError(error_msg)
                continue
            derivative = amplitude.diff(other.target)
            if derivative.is_zero():
                continue
            if not isinstance(other.amplitude, Expression | int | float):
                error_msg = (
                    f'The {term.law.convention} noise law of {term.scope.owner} shares a process with a noise law '
                    'whose amplitude is not symbolic, so its drift correction is unknown. Write the amplitude as an '
                    'expression.'
                )
                raise ValidationError(error_msg)
            parts.append(alpha * covariance * SR(other.amplitude) * derivative)
        if not parts:
            return None
        correction = sum(parts[1:], parts[0])
        return None if correction.is_zero() else RateTerm(term.target, correction)

    @staticmethod
    def _copy_with_noise_corrections(
        scopes: list[tuple[KernelScope, list[BaseTerm]]],
        declarations: _Declarations,
    ) -> list[tuple[KernelScope, list[BaseTerm]]]:
        """Return laws with the drift correction of every noise law of a convention."""
        terms = NoisePass._get_noise_terms(scopes, declarations)
        by_law: dict[int, list[_NoiseTerm]] = defaultdict(list)
        for term in terms:
            by_law[id(term.law)].append(term)
        result = []
        for scope, laws in scopes:
            corrected: list[BaseTerm] = []
            for law in laws:
                corrected.append(law)
                for term in by_law.get(id(law), []):
                    correction = NoisePass._get_noise_correction(term, terms, declarations.wieners)
                    if correction is not None:
                        corrected.append(correction)
            result.append((scope, corrected))
        return result

    @staticmethod
    def _get_noise_terms(
        scopes: list[tuple[KernelScope, list[BaseTerm]]],
        declarations: _Declarations,
    ) -> list[_NoiseTerm]:
        """Return every component of every noise law."""
        terms = []
        for scope, laws in scopes:
            for law in laws:
                if not isinstance(law, NoiseTerm):
                    continue
                targets = components_of(law._get_targets()[0])
                values = (
                    components_of(law.value)
                    if isinstance(law.value, FreeModuleElement | list | tuple)
                    else [law.value] * len(targets)
                )
                keys = NoisePass._get_process_keys(scope, law, declarations)
                for index, (target, value, key) in enumerate(zip(targets, values, keys, strict=True)):
                    reference = scope.references[target]
                    process = key if key is not None else ('independent', id(law), index)
                    terms.append(
                        _NoiseTerm(scope, law, target, (reference.entry.name, reference.column), value, process),
                    )
        return terms

    @staticmethod
    def _get_process_key(scope: KernelScope, item: object, declarations: _Declarations) -> ProcessKey:
        """Return the process a label or a handle of a noise law names."""
        if isinstance(item, str):
            return ('local', scope.owner, item)
        found = declarations.handles.get(item) if isinstance(item, Expression) else None
        if found is None:
            error_msg = (
                f'A noise law of {scope.owner} names the process {item!r}, which is not a label or the handle `dW` of '
                'a Wiener processes bound to a role.'
            )
            raise ValidationError(error_msg)
        return ('wiener', *found)

    @staticmethod
    def _get_process_keys(scope: KernelScope, law: NoiseTerm, declarations: _Declarations) -> list[ProcessKey | None]:
        """Return the process of every component of the target of a noise law."""
        count = len(components_of(law._get_targets()[0]))
        process = law.process
        if process is None:
            return [None] * count
        items = list(process) if isinstance(process, tuple) else components_of(process)
        if len(items) == 1:
            items = items * count
        if len(items) != count:
            error_msg = (
                f'A noise law of {scope.owner} names {len(items)} processes for a target of {count} components. Name '
                'one process, or one per component.'
            )
            raise ValidationError(error_msg)
        return [NoisePass._get_process_key(scope, item, declarations) for item in items]

    @staticmethod
    def _get_process_covariance(first: object, second: object, wieners: Mapping[str, _WienerProcess]) -> float:
        """Return the covariance per unit time of the increments of two processes."""
        if not (isinstance(first, tuple) and isinstance(second, tuple) and first[0] == 'wiener' == second[0]):
            return 1.0 if first == second else 0.0
        if first[1] != second[1]:
            return 0.0
        covariance = wieners[first[1]].covariance
        if covariance is None:
            return 1.0 if first[2] == second[2] else 0.0
        return float(np.asarray(covariance, dtype=float)[first[2], second[2]])
