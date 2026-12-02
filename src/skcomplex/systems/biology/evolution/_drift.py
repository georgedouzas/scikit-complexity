"""Evolution systems: allele frequencies under selection and genetic drift.

The frequencies are in the diffusion limit.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import NoiseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import clip
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role

KIMURA_DIFFUSION_SOLVER = SDESolver(dt=0.001)


class AlleleFrequencyElement(Element):
    """Frequency `x` of an allele in a population, with the scaled selection `Ns` of the allele.

    Args:
        label:
            The label of the allele or of the group of replicate populations.

        x:
            The initial frequency.

        Ns:
            The scaled selection, the population size times the excess fitness.

        n_members:
            The number of replicate populations, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.evolution import AlleleFrequencyElement
        >>> AlleleFrequencyElement('allele', Ns=2.0).Ns
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        Ns: float = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.Ns = Ns


class KimuraDriftInteraction(Interaction):
    """Selection and genetic drift of an allele frequency, Kimura's diffusion.

    The population is large. The frequency follows the Itô equation `dx = N s x (1 - x) dt + sqrt(2 x (1 - x)) dW`,
    the continuum limit of the Moran process with the scaled selection `N s` of the target, in units of `N`
    generations. The frequencies 0 and 1, loss and fixation, are absorbing, and a boundary keeps the frequency between
    them.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the alleles, whose values are `x` and `Ns`.

    Examples:
        >>> from skcomplex.systems.biology.evolution import KimuraDriftInteraction
        >>> KimuraDriftInteraction('drift', target='alleles').target
        'alleles'
    """

    _law_classes = (
        UpdateLaw,
        NoiseLaw,
        RateLaw,
    )

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the selection, the drift, and the absorbing boundaries of the frequency.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, Ns = context.target.x, context.target.Ns
        variance = clip(x * (1 - x), low=0)
        self.laws_ = [
            RateLaw(x, Ns * variance),
            NoiseLaw(x, sqrt(2 * variance)),
            UpdateLaw(x, clip(x, low=0, high=1)),
        ]


class KimuraDiffusionSystem(BaseSystem):
    """Replicate populations whose allele frequencies diffuse by drift.

    The frequencies diffuse until the allele is lost or fixed.

    Each replicate follows `dx = N s x (1 - x) dt + sqrt(2 x (1 - x)) dW`, whose density obeys Kimura's diffusion
    equation `dp/dt = -N s d/dx [x (1 - x) p] + d^2/dx^2 [x (1 - x) p]`. Every replicate ends at loss or fixation, and
    an allele that starts at the frequency `x` fixes with the probability `(1 - exp(-N s x)) / (1 - exp(-N s))`, or `x`
    for a neutral allele. The system has the frequencies `alleles.x` of the replicates.

    Args:
        x:
            The initial frequency of the allele.

        Ns:
            The scaled selection, the population size times the excess fitness.

        replicates:
            The number of independent replicate populations.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Kimura 1955
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.biology.evolution import KimuraDiffusionSystem
        >>> KimuraDiffusionSystem(replicates=10).prepare().system_.elements[0].n_members
        10
    """

    _topics = ('population genetics', 'genetic drift', 'fixation', 'sde', 'diffusion')

    def __init__(
        self,
        *,
        x: float = 0.1,
        Ns: float = 2.0,
        replicates: int = 500,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 10.0,
        dt: float | None = 0.05,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = KIMURA_DIFFUSION_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.x = x
        self.Ns = Ns
        self.replicates = replicates

    def _prepare(self, context: None = None) -> None:
        """Set the system of replicate populations.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        alleles = AlleleFrequencyElement('alleles', x=self.x, Ns=self.Ns, n_members=self.replicates)
        self.system_ = System(
            self.label,
            elements=[alleles],
            interactions=[KimuraDriftInteraction('drift', target='alleles')],
        )
