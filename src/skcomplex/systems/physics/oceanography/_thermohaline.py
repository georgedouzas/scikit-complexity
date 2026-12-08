"""Thermohaline circulation between ocean boxes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import abs_symbolic

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class StommelInteraction(Interaction):
    """Relaxation and mixing of the temperature and salinity differences of two ocean boxes.

    The differences `T` and `S` of the target follow `T' = eta1 - T (1 + |T - S|)` and `S' = eta2 - S (eta3 + |T -
    S|)`, a relaxation to their forcing and a mixing by a flow proportional to the density difference.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the boxes.

        eta1:
            The thermal forcing.

        eta2:
            The freshwater forcing.

        eta3:
            The ratio of the relaxation times of temperature and salinity.

    Examples:
        >>> from skcomplex.systems.physics.oceanography import StommelInteraction
        >>> StommelInteraction('circulation', target='ocean', eta2=1.0).eta2
        1.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta1: float = 3.0,
        eta2: float = 1.2,
        eta3: float = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the temperature and salinity differences.

        Args:
            context:
                The namespace of the boxes, the time `t`, and the parameters.
        """
        super()._prepare(context)
        T, S, t = context.target.T, context.target.S, context.t
        flow = abs_symbolic(T - S)
        self.laws_ = [
            RateLaw(T.diff(t), context.eta1 - T * (1 + flow)),
            RateLaw(S.diff(t), context.eta2 - S * (context.eta3 + flow)),
        ]


class StommelSystem(BaseSystem):
    """Stommel's two-box thermohaline circulation.

    The circulation is bistable between a thermal and a haline mode.

    The dimensionless differences of temperature `T` and salinity `S` between an equatorial and a polar box relax to
    their forcing and are mixed by a flow proportional to the density difference `|T - S|`: `dT/dt = eta1 - T (1 + |T -
    S|)` and `dS/dt = eta2 - S (eta3 + |T - S|)`. For the default parameters a strong circulation driven by temperature
    and a weak one driven by salinity are both stable. The system has the differences `ocean.T` and `ocean.S`.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        T:
            The initial temperature difference.

        S:
            The initial salinity difference.

        eta1:
            The thermal forcing.

        eta2:
            The freshwater forcing.

        eta3:
            The ratio of the relaxation times of temperature and salinity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Stommel 1961
        - Cessi 1994
        - Ghil and Lucarini 2020

    Examples:
        >>> from skcomplex.systems.physics.oceanography import StommelSystem
        >>> StommelSystem(eta2=1.0).prepare().system_.interactions[0].eta2
        1.0
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('ode', 'bistability', 'thermohaline circulation', 'tipping')

    def __init__(
        self,
        *,
        T: float = 3.0,
        S: float = 0.0,
        eta1: float = 3.0,
        eta2: float = 1.2,
        eta3: float = 0.3,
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
        self.T = T
        self.S = S
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3

    def _build_system(self) -> System:
        """Return the system of the two ocean boxes and their circulation."""
        return System(
            self.label,
            elements=[Element('ocean', values={'T': self.T, 'S': self.S})],
            interactions=[
                StommelInteraction('circulation', target='ocean', eta1=self.eta1, eta2=self.eta2, eta3=self.eta3),
            ],
        )
