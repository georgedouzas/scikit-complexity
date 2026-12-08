"""Microbial communities of species that grow and interact in pairs."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role

COMMUNITY_GROWTH = (1.0, 0.8, 0.6)
COMMUNITY_INTERACTIONS = ((-1.0, -0.3, 0.2), (-0.2, -1.0, -0.3), (0.1, -0.2, -1.0))


class MicrobeElement(Element):
    """Species of a microbial community.

    It has an abundance, which `MicrobialGrowthInteraction` grows at an intrinsic rate.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The initial abundance.

        n_members:
            The number of species, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.ecology import MicrobeElement
        >>> MicrobeElement('species', x=0.1).x
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 0.1,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class MicrobialGrowthInteraction(Interaction):
    """Growth of every species of a group at its own intrinsic rate, `dx_i/dt += b_i x_i`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species, whose members hold the abundance `x`.

        b:
            The intrinsic growth rate, one per species.

    Examples:
        >>> from skcomplex.systems.biology.ecology import MicrobialGrowthInteraction
        >>> MicrobialGrowthInteraction('growth', target='species', b=[1.0, 0.8]).b
        [1.0, 0.8]
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        b: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the abundance of every species.

        Args:
            context:
                The namespace of the species, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [RateLaw(context.target.x, context.b * context.target.x)]


class GeneralizedLotkaVolterraInteraction(Interaction):
    """Interactions of the species of a group, `dx_i/dt += x_i sum_j a_ij x_j`.

    They act through an interaction matrix `a`.

    Every species `i` couples to every species `j` of the group, itself included, through the term `x_i x_j` weighted
    by the entry `a_ij` of the interaction matrix, a parameter with one row and one column per species, so a schedule or
    an experiment changes it. The diagonal entries are the interactions of a species with itself, negative for
    self-limitation. With the growth `b_i x_i` as a rate, it gives the generalized Lotka-Volterra equations
    `dx_i/dt = x_i (b_i + sum_j a_ij x_j)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species.

        a:
            The interaction matrix, where `a_ij` is the effect of species `j` on the growth of species `i`, or a number
            for every entry.

        state:
            The name of the state that holds the abundance of a species.

    Examples:
        >>> from skcomplex.systems.biology.ecology import GeneralizedLotkaVolterraInteraction
        >>> matrix = ((-1.0, 0.5), (0.5, -1.0))
        >>> GeneralizedLotkaVolterraInteraction('glv', target='species', a=matrix).a
        ((-1.0, 0.5), (0.5, -1.0))
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: object = -1.0,
        state: str = 'x',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.state = state

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of the abundance of every species to the abundances of the group.

        Args:
            context:
                The namespace of the species, the time `t`, and the matrix.
        """
        super()._prepare(context)
        abundance = getattr(context.target, self.state)
        self.laws_ = [RateLaw(abundance, abundance * reduction(abundance, weights=context.a))]


class GeneralizedLotkaVolterraSystem(BaseSystem):
    """The generalized Lotka-Volterra system of a microbial community.

    It follows `dx_i/dt = x_i (b_i + sum_j a_ij x_j)`.

    Every species grows at its intrinsic rate `b_i` and its growth changes with the abundance of every species through
    the pairwise interaction `a_ij`. A feasible interior fixed point solves `b + a x = 0`. The book gives no parameter
    values. The default is a choice, a community of three self-limiting species with weak competition and one weak
    mutualism, whose fixed point `x = -a^-1 b` is positive and stable, so the species coexist. Abundances and time are
    in arbitrary units. The system has the abundances `species.x` of the members of the group `species`, the growth
    `growth`, and the interactions `glv`, whose matrix is the parameter `glv.a`.

    `simulate()` runs to time 30 in frames 0.1 apart by default.

    Args:
        x:
            The initial abundances, or `None` for 0.1 each.

        b:
            The intrinsic growth rates.

        a:
            The interaction matrix, one row per species.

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

    Raises:
        ValidationError:
            The growth rates, the matrix, and the abundances do not have one entry per species.

    References:
        - Raman 2021
        - Stein et al. 2013

    Examples:
        >>> from skcomplex.systems.biology.ecology import GeneralizedLotkaVolterraSystem
        >>> GeneralizedLotkaVolterraSystem().prepare().system_.elements[0].n_members
        3
    """

    _horizon = np.arange(301) * 0.1

    _topics = ('microbial community', 'Lotka-Volterra', 'interaction matrix', 'ode')

    def __init__(
        self,
        *,
        x: Sequence[float] | None = None,
        b: Sequence[float] = COMMUNITY_GROWTH,
        a: Sequence[Sequence[float]] = COMMUNITY_INTERACTIONS,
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
        self.x = x
        self.b = b
        self.a = a

    def _check(self) -> None:
        """Raise an error for abundances or an interaction matrix of the wrong size.

        Raises:
            ValidationError:
                The abundances or the interaction matrix do not have one entry per growth rate.
        """
        super()._check()
        size = len(self.b)
        abundances = size if self.x is None else len(self.x)
        if abundances != size or len(self.a) != size or any(len(row) != size for row in self.a):
            error_msg = (
                f'GeneralizedLotkaVolterraSystem {self.label!r}: x and a must have one entry per species, {size} '
                'growth rates in b.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the generalized Lotka-Volterra microbial community."""
        size = len(self.b)
        abundances = [0.1] * size if self.x is None else [float(value) for value in self.x]
        species = MicrobeElement('species', x=abundances, n_members=size)
        matrix = np.asarray(self.a, dtype=float)
        return System(
            self.label,
            elements=[species],
            interactions=[
                MicrobialGrowthInteraction('growth', target='species', b=[float(value) for value in self.b]),
                GeneralizedLotkaVolterraInteraction('glv', target='species', a=matrix),
            ],
        )
