"""Derive the exact Jacobian and complete it for fields and encounters."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...components.laws import RateLaw
from ...enums import FormKind
from ...errors import PipelineError, ValidationError
from ..problems._jacobian_kernel import JacobianKernel
from ._base import BasePass
from ._compilation import Compilation

FORMS = ('rates', 'fields', 'encounters')


class JacobianPass(BasePass):
    """A pass that derives the Jacobian, or completes it for fields and encounters.

    The Jacobian holds how fast every rate changes with every state, which implicit solvers of stiff problems use. With
    `form='rates'` the pass derives it exactly from the laws of a problem of rates or of a static problem, and derives
    none for others. With `form='fields'` it adds the fluxes of finite volumes, the mirror symmetries, and the fixed
    nodes of the fields, so an implicit solver of a stiff field sees them too. With `form='encounters'` it drops the
    Jacobian of a problem with encounter laws or nonlocal fluxes, which it cannot derive, so a solver of such a problem
    estimates it if it needs one.

    Read more in the user guide, under Extend the library.

    Args:
        form:
            What the pass does to the Jacobian, by the form it serves, `'rates'`, `'fields'`, or `'encounters'`.

    See Also:
        FunctionsPass: Builds the functions the Jacobian differentiates.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> prey, predators = Element('prey', values={'x': 40.0}), Element('predators', values={'x': 9.0})
        >>> growth = Interaction('growth', roles={'target': 'prey'}, params={'r': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x)])
        >>> predation = Interaction('predation', roles={'prey': 'prey', 'predators': 'predators'},
        ...     params={'a': 0.1, 'b': 0.02}, laws=lambda s: [RateLaw(s.prey.x, -s.a * s.prey.x * s.predators.x),
        ...     RateLaw(s.predators.x, s.b * s.prey.x * s.predators.x)])
        >>> death = Interaction('death', roles={'target': 'predators'}, params={'d': 0.5},
        ...     laws=lambda s: [RateLaw(s.target.x, -s.d * s.target.x)])
        >>> system = System(elements=[prey, predators], interactions=[growth, predation, death])
        >>> PassCompiler().prepare(system).apply().compilation_.jacobian.size
        2
    """

    def __init__(self, form: str = 'rates') -> None:
        self.form = form

    def _check(self) -> None:
        """Raise an error for an unknown form."""
        super()._check()
        if self.form not in FORMS:
            error_msg = f'The form of JacobianPass is {self.form!r}. Choose one of {", ".join(map(repr, FORMS))}.'
            raise ValidationError(error_msg)

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        if self.form == 'fields':
            return ('jacobian', 'volumes', 'symmetries', 'constrained')
        if self.form == 'encounters':
            return ('jacobian', 'encounters', 'volumes')
        return ('kernels', 'form', 'reductions', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('jacobian',)

    def _derive(self) -> None:
        """Derive the Jacobian of the drift."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        compilation.jacobian = (
            JacobianKernel(
                tuple(Compilation._get_required(compilation.kernels, 'kernels').kernels[RateLaw]),
                Compilation._get_required(compilation.reductions, 'reductions'),
                declarations.ends[True],
                declarations.time,
            )
            if compilation.form in (FormKind.ODE, FormKind.STATIC)
            else None
        )

    def _add_fields(self) -> None:
        """Add the discretizations of the fields to the Jacobian."""
        compilation = self.compilation_
        if compilation.jacobian is None:
            return
        if compilation.constrained is None:
            error_msg = 'JacobianPass reads the fixed nodes of the fields, which no pass wrote.'
            raise PipelineError(error_msg)
        settings = compilation.jacobian.get_params(deep=False)
        compilation.jacobian = JacobianKernel(
            **settings
            | {
                'volumes': compilation.volumes,
                'symmetries': compilation.symmetries,
                'constrained': compilation.constrained[0],
            },
        )

    def _drop_for_encounters(self) -> None:
        """Drop the Jacobian of a problem with encounter laws or nonlocal fluxes."""
        compilation = self.compilation_
        nonlocal_fluxes = any(read is not None for volume in compilation.volumes or () for read in volume.reads)
        if compilation.encounters or nonlocal_fluxes:
            compilation.jacobian = None

    def _apply(self, inputs: object = None) -> None:
        """Derive, complete, or drop the Jacobian, by the form of the pass."""
        if self.form == 'fields':
            self._add_fields()
        elif self.form == 'encounters':
            self._drop_for_encounters()
        else:
            self._derive()
