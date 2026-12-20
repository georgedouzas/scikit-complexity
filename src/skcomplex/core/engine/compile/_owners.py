"""Keep the laws of the components that a compilation compiles."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import defaultdict

from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws import BaseLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from .._utils import vector
from ..problems._kernel_scope import KernelScope
from ._base import BasePass
from ._census import CensusPass
from ._compilation import Compilation, Laws, _Declarations
from ._fractional_form import FractionalFormPass
from ._kernels import KernelsPass
from ._laws import _LinearProgramLaw
from ._requests import MaskRequestsPass


class OwnersPass(BasePass):
    """A pass that keeps the laws of the components that a compilation compiles.

    A system split into partitions compiles each partition apart, and the pass keeps the laws of the elements and groups
    of the partition. A group that grows and shrinks keeps free rows, and the pass makes its laws leave them unchanged.
    It also notes the classes of the laws of every element, which choose the kind of problem.

    Read more in the user guide, under Extend the library.

    See Also:
        PlanPass: Splits the system into partitions.
        FormPass: Reads the classes of the laws.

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
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> {owner: [kind.__name__ for kind in kinds] for owner, kinds in compilation.kinds.items()}
        {'prey': ['RateLaw'], 'predators': ['RateLaw']}
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('shifted', 'apart', 'programs', 'nodes', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('drawn', 'kinds', 'drawn_apart')

    def _apply(self, inputs: object = None) -> None:
        """Keep the laws of the owners of the compilation and find their kinds."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        agents = {node.path for node in Compilation._get_required(compilation.nodes, 'nodes') if node.is_agent}
        owned = self._get_owned(Compilation._get_required(compilation.shifted, 'shifted'), compilation.owners, agents)
        compilation.drawn = [(scope, self._get_masked(scope, laws, declarations)) for scope, laws in owned]
        apart = Compilation._get_required(compilation.apart, 'apart')
        compilation.drawn_apart = self._get_owned(apart, compilation.owners, agents)
        programs = self._get_owned(
            Compilation._get_required(compilation.programs, 'programs'),
            compilation.owners,
            agents,
        )
        compilation.kinds = self._get_law_kinds([*compilation.drawn, *compilation.drawn_apart, *programs], agents)
        self._set_program_steps(compilation.kinds, FractionalFormPass._get_declared_times(compilation.system))

    @staticmethod
    def _get_kept_update(law: UpdateLaw, mask: Expression) -> UpdateLaw:
        """Return an update law that keeps the value of its target on the free rows."""
        value, kept = (
            MaskRequestsPass._get_masked_value(law.value, mask),
            MaskRequestsPass._get_masked_value(law._get_targets()[0], 1 - mask),
        )
        if isinstance(value, FreeModuleElement) and isinstance(kept, FreeModuleElement):
            return BasePass._get_replaced(law, value=vector(a + b for a, b in zip(value, kept, strict=True)))
        return BasePass._get_replaced(law, value=SR(value) + SR(kept))

    @staticmethod
    def _get_masked(scope: KernelScope, laws: list[BaseLaw], declarations: _Declarations) -> list[BaseLaw]:
        """Return laws that leave the free rows of a capacity layout unchanged."""
        mask = MaskRequestsPass._mask_of(scope, declarations)
        if mask is None:
            return laws
        masked: list[BaseLaw] = []
        for law in laws:
            if isinstance(law, RateLaw | NoiseLaw):
                masked.append(BasePass._get_replaced(law, value=MaskRequestsPass._get_masked_value(law.value, mask)))
            elif isinstance(law, JumpLaw) and law.rate is not None:
                masked.append(BasePass._get_replaced(law, rate=MaskRequestsPass._get_masked_value(law.rate, mask)))
            elif isinstance(law, UpdateLaw) and isinstance(law.value, Expression | FreeModuleElement | int | float):
                masked.append(OwnersPass._get_kept_update(law, mask))
            else:
                masked.append(law)
        return masked

    @staticmethod
    def _get_owned(scopes: Laws, owners: frozenset[str] | None, agents: set[str]) -> Laws:
        """Return the laws of the components in `owners`, or every law."""
        return [
            (
                scope,
                (
                    laws
                    if owners is None
                    else [law for law in laws if CensusPass._get_law_owner(scope, law, agents) in owners]
                ),
            )
            for scope, laws in scopes
        ]

    @staticmethod
    def _set_program_steps(kinds: dict[str, set[type[BaseLaw]]], times: dict[str, str | None]) -> None:
        """Count a linear program as an update where it is solved once per step."""
        systems = {owner.rpartition('/')[0] for owner in kinds}
        alone = {
            path
            for path in systems
            if path
            and times.get(path) is None
            and all(
                classes <= {_LinearProgramLaw} for owner, classes in kinds.items() if owner.rpartition('/')[0] == path
            )
        }
        for owner, classes in kinds.items():
            path = owner.rpartition('/')[0]
            time = times.get(path)
            if _LinearProgramLaw in classes and (path in alone or time == 'discrete'):
                classes.add(UpdateLaw)

    @staticmethod
    def _get_law_kinds(
        scopes: list[tuple[KernelScope, list[BaseLaw]]],
        agents: set[str],
    ) -> dict[str, set[type[BaseLaw]]]:
        """Return the kinds of the laws of every component."""
        kinds: dict[str, set[type[BaseLaw]]] = defaultdict(set)
        for scope, laws in scopes:
            for law in laws:
                kinds[CensusPass._get_law_owner(scope, law, agents)].add(KernelsPass._get_kind_of(law))
        return kinds
