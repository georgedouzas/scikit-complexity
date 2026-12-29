"""
# Gauge arbitrage market

Exchange-rate potentials on the links of a lattice evolve by the discrete Maxwell equations, and traders move a good on
the sites down its covariant gradient. Their current is the source of the field, so the excess of the good stays equal
to the codifferential of the field at every time.
"""

# %%
# A run from a random density shows the good spreading and the field following it.

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import codifferential, exterior_derivative
from skcomplex.components.spaces import BaseSpace, CellComplexSpace, CellSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, check_random_state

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

        group:
            The label of the group the laws read at the positions of a cell.

        D:
            The diffusivity of the good.

        q:
            The charge of the good.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        q: float = 0.2,
        space: CellSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.D = D
        self.q = q

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the good at both ends of a link and of its electric field as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        source, target, edge = (
            context.get_value(self.group, at='source'),
            context.get_value(self.group, at='target'),
            context.get_value(self.group, at='edge'),
        )
        middle = (source.rho + target.rho) / 2
        current = -context.D * (target.rho - source.rho - context.q * edge.A * middle)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=source.rho, rate=-current),
            DynamicLaw(target=target.rho, rate=current),
            DynamicLaw(target=edge.E, rate=-current),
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
    """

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
        space = system.components[0].space.prepare()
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
        return namespace.get_value('links.E')

    @staticmethod
    def _get_field_rate(namespace: SimpleNamespace) -> Expression:
        """Return the rate of the field without the current.

        It is minus the codifferential of the exterior derivative.
        """
        return -codifferential(exterior_derivative(namespace.get_value('links.A')))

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
        """Return the system of the components built from the model constants."""
        space = CellComplexSpace(LatticeSpace(tuple(self.shape))).prepare()
        density = 1.0 + self.bump * check_random_state(self.random_state).random(int(np.prod(self.shape)))
        field = self._get_initial_field(space.incidences_[0], density - density.mean())
        sites = GoodSiteElement('sites', rho=density, space=space)
        links = ExchangeLinkElement('links', E=field, space=space.get_cells('edges'))
        interactions = [
            Interaction(
                'potential',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('links.A').diff(s.get_value('time')),
                        rate=self._get_potential_rate(s),
                    ),
                ],
            ),
            Interaction(
                'field',
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('links.E').diff(s.get_value('time')), rate=self._get_field_rate(s)),
                ],
            ),
            TraderCurrentInteraction('current', group='sites', D=self.D, q=self.q),
        ]
        system = System(
            self.label,
            components=[sites, links, *interactions],
        )
        return system.set_params(observables=tuple(GaugeArbitrageMarketSystem._get_market_observables(system)))


SYSTEM = 'gauge_arbitrage_market'

system = GaugeArbitrageMarketSystem(solver=RungeKuttaSolver(dt=0.02), random_state=0).prepare()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.simulate(horizon=np.arange(41) * 0.5, observers=[observer])

# %%
# Conservation in the market
# --------------------------
# The Gauss residual stays at roundoff while the density relaxes.

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(trajectory.times, trajectory.get_values('gauss_residual') + 1e-16, label='Gauss residual')
ax.semilogy(trajectory.times, trajectory.get_values('sites.rho').std(axis=1), label='spread of the density')
ax.set_xlabel('time')
ax.set_title('The field tracks the good')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. The market conserves the good and the Gauss law, moves the good and the exchange
# rates, and its rates follow the signs of the book.


check_system(GaugeArbitrageMarketSystem(solver=RungeKuttaSolver(dt=0.02), random_state=0))

market = GaugeArbitrageMarketSystem(random_state=0).prepare().simulate(horizon=np.arange(41) * 0.5)
total = market.get_values('total_good')
assert np.abs(total - total[0]).max() / total[0] < 1e-10
assert market.get_values('gauss_residual').max() < 1e-8
density = market.get_values('sites.rho')
assert density[-1].std() < density[0].std()
assert np.abs(market.get_values('links.A')[-1]).max() > 0.01

diffusion, charge = 0.5, 0.2
built = GaugeArbitrageMarketSystem(shape=(4, 4), D=diffusion, q=charge, random_state=0).prepare().system_
problem = PassCompiler().prepare(built).apply().problem_
edges, faces = built.components[0].space.incidences_[:2]
state = problem.initial_state.copy()
n_sites, n_links = edges.shape[1], edges.shape[0]
state[n_sites : n_sites + n_links] = np.random.default_rng(1).normal(size=n_links)
density = state[:n_sites]
potential, field = state[n_sites : n_sites + n_links], state[n_sites + n_links :]
rates = problem.drift(0.0, state, problem.initial_constants)
current = -diffusion * (edges @ density - charge * potential * (np.abs(edges) @ density / 2))
assert np.allclose(rates[:n_sites], edges.T @ current)
assert np.allclose(rates[n_sites : n_sites + n_links], field)
assert np.allclose(rates[n_sites + n_links :], -(faces.T @ (faces @ potential)) - current)
