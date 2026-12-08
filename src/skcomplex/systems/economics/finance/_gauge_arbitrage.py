"""Gauge arbitrage: exchange rates on links as lattice electrodynamics.

Traders who move a good on sites source them.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import codifferential, exterior_derivative
from ....core.components.spaces import BaseSpace, CellComplexSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

SOLVER_TOLERANCE = 1e-15
SOLVER = RungeKuttaSolver(dt=0.02)


class GoodSiteElement(Element):
    """Site of a lattice with a density `rho` of a good.

    Args:
        label:
            The label of the site or the group on the sites.

        rho:
            The initial density of the good.

        space:
            The space whose sites hold the members, or `None` for one site.

    Attributes:
        default_visual_:
            How the site is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.economics.finance import GoodSiteElement
        >>> GoodSiteElement('site', rho=2.0).rho
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        rho: object = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho


class ExchangeLinkElement(Element):
    """Link of a lattice with an exchange-rate potential `A` and its rate `E`.

    The rate `E` is the rate of change of the potential.

    Args:
        label:
            The label of the link or the group on the links.

        A:
            The initial exchange-rate potential.

        E:
            The initial value of `F_0i` of Schwichtenberg (2020 Eq. 2.22), the rate of change of the potential.

        space:
            The space whose links hold the members, or `None` for one link.

        on:
            `'edges'` for one member on every link of the space, or `None` for one per site.

    Attributes:
        default_visual_:
            How the link is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.economics.finance import ExchangeLinkElement
        >>> ExchangeLinkElement('link', A=0.5).A
        0.5
    """

    _visual = ('cell', {'state': 'A'})

    def __init__(
        self,
        label: str,
        *,
        A: object = 0.0,
        E: object = 0.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.A = A
        self.E = E


class TraderCurrentInteraction(Interaction):
    """Trader current along the links, down the covariant gradient.

    The current is `J = -D (rho_t - rho_s - q A (rho_s + rho_t) / 2)`. The covariant derivative is `D_mu = d_mu - A_mu`
    of Schwichtenberg (2020 Eq. 2.55), with the charge `q` of its Eq. 4.24, and the current is minus the diffusion
    constant times this derivative of the good, as in Eq. 2.56. The current moves the good from the source of a link to
    its target (footnote 18 of §2.1), and it is the source of the field of the link with the sign of the Ampere-Maxwell
    law of Eq. 2.39, `E' = ... - J`, so the Gauss law holds as the good moves. These signs give the potential a mass,
    `A'' = ... - D q rho A`, for a positive density and charge, so the fields stay bounded.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group on the sites, whose links the laws run on, reading the potential `A` of the element on
            the links.

        D:
            The diffusivity of the good.

        q:
            The charge of the good.

        along:
            The edges the laws run on, `'edges'` for the links of the space of the sites.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

    Examples:
        >>> from skcomplex.systems.economics.finance import TraderCurrentInteraction
        >>> TraderCurrentInteraction('current', among='sites', q=0.5).q
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        q: float = 0.2,
        along: str | None = 'edges',
        along_params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.D = D
        self.q = q

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the good at both ends of a link and of its electric field as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        source, target, edge = context.source, context.target, context.edge
        middle = (source.rho + target.rho) / 2
        current = -context.D * (target.rho - source.rho - context.q * edge.A * middle)
        self.laws_: list[BaseLaw] = [
            RateLaw(source.rho, -current),
            RateLaw(target.rho, current),
            RateLaw(edge.E, -current),
        ]


class GaugeArbitrageMarketSystem(BaseSystem):
    """Exchange-rate potentials on links as lattice Maxwell fields.

    Traders who move a good on sites source them.

    The potentials follow `A_t = E` and `E_t = -codifferential(dA) - J`, and the good follows `rho_t =
    -codifferential(J)` with the current `J = -D (d rho - q A rho)` along its covariant gradient, after Schwichtenberg
    (2020 §2.1 and §2.2.1). Here `E` is `F_0i` of the book, so `codifferential(E)` equals the excess of the good over
    its mean, as in its Gauss law, Eq. 2.37, with a uniform background of the mean density that keeps the periodic
    lattice neutral. The system departs from the book in two places. The book writes Eq. 2.39 with no metric, which
    gives `A_tt = +codifferential(dA) - J`, where every mode with a curl grows, so the system takes the sign of a wave.
    And Eq. 2.56 applies the covariant derivative twice, which does not conserve the good, so the system applies it once
    inside the divergence of the current. The book gives no values of `D` and `q` and sets `mu_0` by no number, so `D`,
    `q`, and `mu_0 = 1` are choices of this system.

    `simulate()` runs to time 20 in frames 0.5 apart by default.

    Args:
        shape:
            The number of sites along the two axes.

        D:
            The diffusivity of the good.

        q:
            The charge of the good.

        bump:
            The height of the random part of the initial density above a density of 1.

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
        - Schwichtenberg 2020

    Examples:
        >>> from skcomplex.systems.economics.finance import GaugeArbitrageMarketSystem
        >>> [element.label for element in GaugeArbitrageMarketSystem(shape=(4, 4)).prepare().system_.elements]
        ['sites', 'links']
    """

    _horizon = np.arange(41) * 0.5

    _topics = ('gauge', 'arbitrage', 'exchange rates', 'lattice', 'maxwell', 'cell complex')

    @staticmethod
    def _get_total_good(t: float, values: Mapping[str, object]) -> float:
        """Return the total of the good."""
        del t
        return float(np.sum(np.asarray(values['sites.rho'], dtype=float)))

    @staticmethod
    def _get_gauss_residual(edges: scipy.sparse.csr_array, t: float, values: Mapping[str, object]) -> float:
        """Return the largest absolute difference of the codifferential and the excess.

        The codifferential is that of the field, and the excess that of the good.

        The excess is that of the good.
        """
        del t
        density = np.ravel(np.asarray(values['sites.rho'], dtype=float))
        electric = np.ravel(np.asarray(values['links.E'], dtype=float))
        return float(np.abs(-(edges.T @ electric) - (density - density.mean())).max())

    @staticmethod
    def _get_market_observables(system: System) -> list[Observable]:
        """Return the total of the good and the Gauss residual against its excess density."""
        space = system.elements[0].space.prepare()
        return [
            Observable('total_good', function=GaugeArbitrageMarketSystem._get_total_good),
            Observable(
                'gauss_residual',
                function=partial(GaugeArbitrageMarketSystem._get_gauss_residual, space.incidences_[0]),
            ),
        ]

    def __init__(
        self,
        *,
        shape: Sequence[int] = (16, 16),
        D: float = 0.5,
        q: float = 0.2,
        bump: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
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
        self.shape = shape
        self.D = D
        self.q = q
        self.bump = bump

    @staticmethod
    def _get_potential_rate(namespace: SimpleNamespace) -> Expression:
        """Return the rate of the potential, the field `F_0i` of the link."""
        return namespace.target.E

    @staticmethod
    def _get_field_rate(namespace: SimpleNamespace) -> Expression:
        """Return the rate of the field without the current.

        It is minus the codifferential of the exterior derivative.
        """
        return -codifferential(exterior_derivative(namespace.target.A))

    @staticmethod
    def _get_initial_field(edges: scipy.sparse.csr_array, excess: Array) -> Array:
        """Return the electric field of the smallest norm with a given codifferential.

        Its codifferential is the excess of the good.
        """
        field = scipy.sparse.linalg.lsqr(
            -edges.T,
            excess,
            atol=SOLVER_TOLERANCE,
            btol=SOLVER_TOLERANCE,
            conlim=0.0,
            iter_lim=100 * excess.size,
        )[0]
        return np.asarray(field, dtype=float)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        space = CellComplexSpace(LatticeSpace(tuple(self.shape))).prepare()
        density = 1.0 + self.bump * check_random_state(self.random_state).random(int(np.prod(self.shape)))
        field = self._get_initial_field(space.incidences_[0], density - density.mean())
        sites = GoodSiteElement('sites', rho=density, space=space)
        links = ExchangeLinkElement('links', E=field, space=space, on='edges')
        interactions = [
            Interaction(
                'potential',
                roles={'target': 'links'},
                laws=lambda s: [RateLaw(s.target.A.diff(s.t), self._get_potential_rate(s))],
            ),
            Interaction(
                'field',
                roles={'target': 'links'},
                laws=lambda s: [RateLaw(s.target.E.diff(s.t), self._get_field_rate(s))],
            ),
            TraderCurrentInteraction('current', among='sites', D=self.D, q=self.q),
        ]
        system = System(
            self.label,
            elements=[sites, links],
            interactions=interactions,
        )
        return system.set_params(observables=tuple(GaugeArbitrageMarketSystem._get_market_observables(system)))
