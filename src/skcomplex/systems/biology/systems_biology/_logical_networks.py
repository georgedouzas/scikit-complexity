"""Multi-valued logical networks and Petri nets.

They model regulatory and metabolic processes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from itertools import product
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, SR, Expression

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import JumpLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.elements import NonnegativeElement
from ...general.reactions import ReactionInteraction

GENE_EXPRESSION_PLACES = {'gene_off': 1, 'gene_on': 0, 'mRNA': 0, 'protein': 0}
NEGATIVE_CIRCUIT: Mapping[str, tuple[Sequence[str], Sequence[int], Mapping[tuple[bool, ...], int]]] = {
    'x': (('y',), (1,), {(False,): 2, (True,): 0}),
    'y': (('x',), (2,), {(False,): 0, (True,): 1}),
}
POSITIVE_CIRCUIT: Mapping[str, tuple[Sequence[str], Sequence[int], Mapping[tuple[bool, ...], int]]] = {
    'x': (('y',), (1,), {(False,): 2, (True,): 0}),
    'y': (('x',), (1,), {(False,): 1, (True,): 0}),
}
GENE_EXPRESSION_TRANSITIONS: Sequence[tuple[str, Mapping[str, int], Mapping[str, int], float]] = (
    ('activation', {'gene_off': 1}, {'gene_on': 1}, 0.5),
    ('repression', {'gene_on': 1, 'protein': 1}, {'gene_off': 1, 'protein': 1}, 0.05),
    ('transcription', {'gene_on': 1}, {'gene_on': 1, 'mRNA': 1}, 10.0),
    ('translation', {'mRNA': 1}, {'mRNA': 1, 'protein': 1}, 2.0),
    ('mRNA_decay', {'mRNA': 1}, {}, 1.0),
    ('protein_decay', {'protein': 1}, {}, 0.1),
)


type Regulations = Mapping[str, tuple[Sequence[str], Sequence[int], Mapping[tuple[bool, ...], int]]]

type Transitions = Sequence[tuple[str, Mapping[str, int], Mapping[str, int], float]]


class LogicalVariableElement(Element):
    """Variable of a generalised logical network.

    It is a discrete level from zero to its largest level.

    The levels stand for qualitative concentrations, such as absent, basal, medium, or high, cut at the thresholds at
    which the variable acts on its targets.

    Args:
        label:
            The label of the variable.

        level:
            The initial level.

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import LogicalVariableElement
        >>> LogicalVariableElement('x', level=2.0).level
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[float, NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.level = level


class LogicalRegulationInteraction(Interaction):
    """Regulation of a logical variable.

    It steps one level at a time towards the focal level its regulators set.

    In the formalism of Thomas, every regulator acts when its level reaches its threshold. The logical parameters map
    every combination of acting regulators, a tuple of truth values in the order of the regulators, to the focal level
    of the target. The target rises or falls by one level towards its focal level at the unit rate, so the transitions
    of all variables are asynchronous random events.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the regulated variable.

        regulators:
            The paths of the regulating variables.

        thresholds:
            The level at which every regulator acts, in the order of the regulators.

        parameters:
            The focal level of the target for every combination of acting regulators.

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import LogicalRegulationInteraction
        >>> regulation = LogicalRegulationInteraction(
        ...     'x_regulation', target='x', regulators=['y'], thresholds=(1,), parameters={(False,): 2, (True,): 0}
        ... )
        >>> regulation.parameters[(True,)]
        0
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        regulators: tuple[Role, ...] = (),
        thresholds: Sequence[int] = (),
        parameters: Mapping[tuple[bool, ...], int] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.regulators = regulators
        self.thresholds = thresholds
        self.parameters = parameters

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the steps of the target up and down towards its focal level.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        level = s.target.level
        focal = self._get_focal(s.regulators)
        self.laws_ = [
            JumpLaw(where(focal > level, 1, 0), {level: 1}),
            JumpLaw(where(focal < level, 1, 0), {level: -1}),
        ]

    def _get_focal(self, regulators: Sequence[SimpleNamespace]) -> Expression:
        """Return the focal level of the target.

        It is the logical parameter of the regulators that act.
        """
        parameters = self.parameters or {}
        focal: Expression = SR(0)
        for acting in product((False, True), repeat=len(regulators)):
            indicator: Expression = SR(1)
            for regulator, threshold, active in zip(regulators, self.thresholds, acting, strict=True):
                indicator *= (
                    where(regulator.level >= threshold, 1, 0) if active else where(regulator.level < threshold, 1, 0)
                )
            focal += parameters.get(acting, 0) * indicator
        return focal


class GeneralizedLogicalNetworkSystem(BaseSystem):
    """A generalised logical network of Thomas.

    Its variables step asynchronously towards focal levels.

    Every variable takes discrete levels, and each of its regulators acts once its level reaches a threshold. The
    logical parameters give the focal level of the variable for every combination of acting regulators, and the variable
    rises or falls one level at a time towards it, each step a random event, so the dynamics explores the asynchronous
    state transition graph. The default is the negative circuit of a three-level `x` that activates `y` at its second
    threshold and a Boolean `y` that represses `x`, whose state graph is a cycle, a sustained oscillation. A positive
    circuit, two mutual repressors, has two stable states instead. The system has the levels `<variable>.level`.

    `simulate()` runs to time 50 in frames 0.25 apart by default.

    Args:
        regulations:
            For every variable, its regulators, their thresholds, and the logical parameters of its focal level, or
            `None` for the negative circuit.

        levels:
            The initial level of every variable, or `None` for 0.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Thomas 1991
        - Raman 2021

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import GeneralizedLogicalNetworkSystem
        >>> [element.label for element in GeneralizedLogicalNetworkSystem().prepare().system_.elements]
        ['x', 'y']
    """

    _horizon = np.arange(201) * 0.25

    _topics = ('logical network', 'multi-valued', 'asynchronous', 'thomas', 'jumps')

    def __init__(
        self,
        *,
        regulations: Regulations | None = None,
        levels: Mapping[str, int] | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.regulations = regulations
        self.levels = levels

    def _build_system(self) -> System:
        """Return the system of a generalised logical network of Thomas."""
        network = NEGATIVE_CIRCUIT if self.regulations is None else self.regulations
        start = self.levels or {}
        return System(
            self.label,
            elements=[LogicalVariableElement(name, level=float(start.get(name, 0))) for name in network],
            interactions=[
                LogicalRegulationInteraction(
                    f'{name}_regulation',
                    target=name,
                    regulators=tuple(regulators),
                    thresholds=tuple(thresholds),
                    parameters=dict(parameters),
                )
                for name, (regulators, thresholds, parameters) in network.items()
            ],
        )


class PetriNetSystem(BaseSystem):
    """A Petri net of places and transitions.

    Places hold tokens, and transitions consume and produce them when they fire.

    Every transition is a pair of input and output arcs with weights and a rate. In a stochastic Petri net it fires at
    random times with the mass-action propensity of its input places, consuming the tokens of its input arcs and
    producing those of its output arcs, and otherwise it is a continuous Petri net of rate equations. Every place
    invariant, a weighted sum of tokens that no transition changes, is conserved. The default net is the expression of a
    gene that switches on, is transcribed and translated, and is switched off by its own protein, with the invariant
    `gene_on + gene_off = 1`. The system has the tokens `<place>.x` of every place.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

    Args:
        places:
            The initial tokens of every place, or `None` for the gene expression net.

        transitions:
            For every transition, its label, input arcs, output arcs, and rate, or `None` for the gene expression net.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Petri 1962
        - Reddy et al. 1993
        - Raman 2021

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import PetriNetSystem
        >>> [element.label for element in PetriNetSystem().prepare().system_.elements]
        ['gene_off', 'gene_on', 'mRNA', 'protein']
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('petri net', 'stochastic simulation', 'gene expression', 'invariants', 'jumps')

    def __init__(
        self,
        *,
        places: Mapping[str, int] | None = None,
        transitions: Transitions | None = None,
        mode: str = 'jump',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.places = places
        self.transitions = transitions
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of a Petri net."""
        marking = GENE_EXPRESSION_PLACES if self.places is None else self.places
        arcs = GENE_EXPRESSION_TRANSITIONS if self.transitions is None else self.transitions
        mode = self.mode
        return System(
            self.label,
            elements=[NonnegativeElement(name, x=float(tokens)) for name, tokens in marking.items()],
            interactions=[
                ReactionInteraction(
                    label,
                    reactants={(place, 'x'): weight for place, weight in inputs.items()} or None,
                    products={(place, 'x'): weight for place, weight in outputs.items()} or None,
                    k=rate,
                    mode=mode,
                )
                for label, inputs, outputs, rate in arcs
            ],
        )
