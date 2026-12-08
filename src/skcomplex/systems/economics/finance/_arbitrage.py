"""Finance systems: goods moved by randomly walking traders.

The traders follow arbitrage opportunities.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import advection, laplacian
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class ArbitrageDensityElement(Element):
    """Density of a good carried by random-walk traders.

    It is minimally coupled to an exchange rate connection, which `CovariantDiffusionInteraction` holds.

    Args:
        label:
            The label of the density.

        rho:
            The density of the good.

        space:
            The line whose sites hold the density, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.economics.finance import ArbitrageDensityElement
        >>> ArbitrageDensityElement('market', rho=1.0).rho
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho


class CovariantDiffusionInteraction(Interaction):
    """Diffusion of a density by random-walk traders, minimally coupled to an exchange rate connection.

    The density follows `(d_t - A_t) rho = D (d_x - A_x(t))^2 rho`, with the connection `A_x(t) = A_x + E t`, so it
    diffuses at the rate `D`, drifts at the velocity `2 D A_x(t)`, and grows at the rate `D A_x(t)^2 + A_t`.

    Args:
        label:
            The label of the interaction.

        target:
            The density of the good.

        D:
            The diffusion constant of the traders.

        A_x:
            The initial spatial component of the exchange rate connection.

        E:
            The arbitrage field strength, the growth rate of the spatial component.

        A_t:
            The temporal component of the exchange rate connection.

    Examples:
        >>> from skcomplex.systems.economics.finance import CovariantDiffusionInteraction
        >>> CovariantDiffusionInteraction('transport', E=1.0).E
        1.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'market',
        D: Annotated[float, RealSet.open(0, oo)] = 0.5,
        A_x: float = 0.0,
        E: float = 0.5,
        A_t: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D
        self.A_x = A_x
        self.E = E
        self.A_t = A_t

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the covariant diffusion of the density as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s, market = context, context.target
        connection = s.A_x + s.E * s.t
        rate = (
            s.D * laplacian(market.rho)
            - advection(market.rho, [2 * s.D * connection])
            + (s.D * connection**2 + s.A_t) * market.rho
        )
        self.laws_: list[BaseLaw] = [RateLaw(market.rho, rate)]


class ArbitrageTradersSystem(BaseSystem):
    """Schwichtenberg's diffusion of a good by random-walk traders.

    It is minimally coupled to exchange rates. The density of the good follows
    `(d_t - A_t) rho = D (d_x - A_x(t))^2 rho` on a periodic line, with the exchange rate connection
    `A_x(t) = A_x + E t`. The arbitrage opportunity is the field strength `F_tx = E`. Without it, the traders diffuse
    the good symmetrically, and with it, they drift at the velocity `2 D A_x(t)`. The system has the density of the good
    `market.rho`.

    `simulate()` runs to time 2 in frames 0.1 apart by default.

    Args:
        n_sites:
            The number of sites of the line.

        length:
            The length of the line.

        D:
            The diffusion constant of the traders.

        A_x:
            The initial spatial component of the exchange rate connection.

        E:
            The arbitrage field strength, the growth rate of the spatial component.

        A_t:
            The temporal component of the exchange rate connection.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Schwichtenberg 2020

    Examples:
        >>> from skcomplex.systems.economics.finance import ArbitrageTradersSystem
        >>> ArbitrageTradersSystem(n_sites=50).prepare().system_.get_params()['transport__E']
        0.5
    """

    _horizon = np.arange(21) * 0.1

    _topics = ('arbitrage', 'diffusion', 'gauge field', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 200,
        length: float = 20.0,
        D: float = 0.5,
        A_x: float = 0.0,
        E: float = 0.5,
        A_t: float = 0.0,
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
        self.n_sites = n_sites
        self.length = length
        self.D = D
        self.A_x = A_x
        self.E = E
        self.A_t = A_t

    def _build_system(self) -> System:
        """Return the system of a Gaussian density of the good on a periodic line and its transport."""
        spacing = self.length / self.n_sites
        positions = (np.arange(self.n_sites) + 0.5) * spacing - self.length / 2
        rho = np.exp(-(positions**2)) / np.sqrt(np.pi)
        line = LatticeSpace(self.n_sites, spacing=spacing, boundary='periodic')
        market = ArbitrageDensityElement('market', rho=rho, space=line)
        transport = CovariantDiffusionInteraction(
            'transport',
            target='market',
            D=self.D,
            A_x=self.A_x,
            E=self.E,
            A_t=self.A_t,
        )

        return System(self.label, elements=[market], interactions=[transport])
