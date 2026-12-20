"""
# Arbitrage traders

Schwichtenberg's gauge theory of arbitrage: traders carry a good on random walks along a line of markets, and the
exchange rates between neighbouring markets act as a connection that the density of the good couples to. Without an
arbitrage opportunity the good only diffuses, but a growing exchange-rate gradient, the field strength `E`, makes the
traders drift towards the profitable direction faster and faster.
"""

# %%
# The good starts as a Gaussian at the centre of a periodic line of 200 markets and length 20. The diffusion constant
# is `D = 0.5` and the arbitrage field strength `E = 0.5`. The blueprint shows the space-time history of the density,
# whose ridge bends into a parabola as the drift accelerates.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import advection, laplacian
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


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
    """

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


SYSTEM = 'arbitrage_traders'
N_SITES, LENGTH, D, E, UNTIL = 200, 20.0, 0.5, 0.5, 3.5

system = ArbitrageTradersSystem(n_sites=N_SITES, length=LENGTH, D=D, E=E)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='rho history', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(0.0, UNTIL + 0.02 / 2, 0.02))

# %%
# Drift, spreading, and growth
# ----------------------------
# Expanding `D (d_x - A_x)^2 rho` gives diffusion, a drift at the velocity `2 D A_x(t)` with `A_x(t) = E t`, and a
# growth at the rate `D A_x(t)^2`. The centre of the good should therefore move as `D E t^2`, its variance grow as
# `1 / 2 + 2 D t` as for free diffusion, and its total amount grow as `exp(D E^2 t^3 / 3)`. The drift is discretised
# with upwind differences, whose numerical diffusion `v dx / 2` adds `dx` times the distance travelled to the variance,
# the dashed correction.

times = trajectory.times
spacing = LENGTH / N_SITES
positions = (np.arange(N_SITES) + 0.5) * spacing - LENGTH / 2
rho = trajectory.get_values('market.rho')
mass = rho.sum(axis=1) * spacing
centre = rho @ positions * spacing / mass
variance = rho @ positions**2 * spacing / mass - centre**2
fig, (moments, growth) = plt.subplots(1, 2, figsize=(10, 4))
moments.plot(times, centre, label='centre')
moments.plot(times, D * E * times**2, 'k--', lw=0.8)
moments.plot(times, variance, label='variance')
moments.plot(times, 0.5 + 2 * D * times, 'k:', lw=0.8, label='theory')
moments.plot(times, 0.5 + 2 * D * times + spacing * D * E * times**2, 'k--', lw=0.8, label='with upwind diffusion')
moments.set_xlabel('time t')
moments.set_ylabel('moment of the density')
moments.set_title('Accelerating drift, diffusive spreading')
moments.legend()
growth.semilogy(times, mass, label='total amount')
growth.semilogy(times, np.exp(D * E**2 * times**3 / 3), 'k--', lw=0.8, label='exp(D E^2 t^3 / 3)')
growth.set_xlabel('time t')
growth.set_ylabel('total amount of the good')
growth.set_title('Arbitrage creates value')
growth.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the good drifts by `D E t^2` only with an arbitrage opportunity, also when
# the field strength is set on the built system.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt=None, observables=(), invariants=None):
    """Return the trajectory of a system with its observables and invariants, seeded with 0 unless it holds a seed."""
    settings = {name: value for name, value in {'observables': observables, 'invariants': invariants}.items() if value}
    if system.get_params(deep=False).get('random_state') is None:
        settings['random_state'] = 0
    return system.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(ArbitrageTradersSystem(n_sites=N_SITES, length=LENGTH, D=D, E=E))

positions = (np.arange(200) + 0.5) * 0.1 - 10
for strength, shift in ((0.0, 0.0), (0.5, 1.0)):
    density = _run(ArbitrageTradersSystem(E=strength), 2.0, dt=0.1).get_values('market.rho')[-1]
    assert math.isclose((density * positions).sum() / density.sum(), shift, abs_tol=1e-3)

built = ArbitrageTradersSystem(E=0.0).prepare().system_
assert built.get_params()['transport__E'] == 0.0
density = _run(built.set_params(transport__E=0.5), 2.0, dt=0.1).get_values('market.rho')[-1]
assert math.isclose((density * positions).sum() / density.sum(), 1.0, abs_tol=1e-3)
