"""Gather the laws that every component states."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ._base import BasePass
from ._census import CensusPass
from ._compilation import Compilation
from ._laws import _LinearProgramLaw


class CollectPass(BasePass):
    """A pass that gathers the laws of every component.

    It takes the laws the census found and groups them by the component that states them, and keeps the linear programs
    aside, since they are solved apart from the other laws.

    Read more in the user guide, under Extend the library.

    See Also:
        CensusPass: Finds the laws.
        LinearProgramsPass: Solves the linear programs.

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
        >>> [(scope.owner, len(laws)) for scope, laws, _ in compilation.collected]
        [('prey', 0), ('predators', 0), ('growth', 1), ('predation', 2), ('death', 1)]
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('scopes', 'census', 'nodes')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('collected', 'apart', 'programs')

    def _apply(self, inputs: object = None) -> None:
        """Collect the laws of every kernel scope."""
        compilation = self.compilation_
        scopes = Compilation._get_required(compilation.scopes, 'scopes')
        census = Compilation._get_required(compilation.census, 'census')
        flowing = CensusPass._get_flowing(census.records)
        agents = {node.path for node in Compilation._get_required(compilation.nodes, 'nodes') if node.is_agent}
        solvers = CensusPass._get_solvers(compilation.system, (compilation.solver, ''))
        declared = []
        for scope, block in scopes:
            solver, holder = solvers.get(block.node.scope, (compilation.solver, ''))
            laws = CensusPass._get_declared_laws(scope, CensusPass._get_component_of(block.node), solver, holder)
            corrected = [
                CensusPass._get_corrected(law, CensusPass._get_law_owner(scope, law, agents), flowing) for law in laws
            ]
            declared.append((scope, corrected, block))
        compilation.collected = [
            (scope, [law for law in laws if not isinstance(law, _LinearProgramLaw)], block)
            for scope, laws, block in declared
        ]
        compilation.apart = []
        compilation.programs = [
            (scope, [law for law in laws if isinstance(law, _LinearProgramLaw)]) for scope, laws, _ in declared
        ]
