"""
# Budyko-Sellers climate

Started uniformly warm, the hemisphere cools fastest at the pole, where the sun is weakest, and settles into a climate
of warm tropics and a polar ice cap. Under the same sun, a hemisphere started cold freezes over entirely: a snowball
Earth.
"""

# %%
# The example builds `BudykoSellersSystem` with 30 bands in the sine of latitude, all at 15 °C, and present
# insolation. The default blueprint puts the history of the temperature first, with the equator on the left and the pole
# on the right, over the first 16 time units, while the pole cools from 15 °C to below -10 °C and the equator warms.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import tanh

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import gradient, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role


class LatitudeBandElement(Element):
    """Latitude bands of the Budyko-Sellers energy balance and their temperatures.

    Every band holds its temperature `T` in °C, and the energy balance holds its place `x = sin(latitude)`.

    Args:
        label:
            The label of the bands.

        T:
            The initial temperature in °C, one value or one per band.

        space:
            The lattice of the bands, or `None` for one band.
    """

    def __init__(
        self,
        label: str,
        *,
        T: object = 15.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.T = T


class LatitudeEnergyBalanceInteraction(Interaction):
    """Energy balance of latitude bands heated by the sun and exchanging heat with their neighbours.

    The temperature of a band at `x = sin(latitude)` follows `C dT/dt = Q s(x) (1 - a(x, T)) - (A + B T) + D d/dx((1 -
    x^2) dT/dx)`, with the annual insolation `s(x) = 1 + s2 P2(x)`, where `P2(x) = (3x^2 - 1) / 2`. The albedo is
    `albedo_free + albedo_slope P2(x)` without ice and rises to `albedo_ice` where the temperature falls below `T_ice`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the bands.

        Q:
            The mean insolation in W m⁻².

        s2:
            The coefficient of the second Legendre polynomial of the insolation.

        A:
            The outgoing radiation at 0 °C in W m⁻².

        B:
            The increase of outgoing radiation per degree in W m⁻² K⁻¹.

        D:
            The coefficient of meridional heat transport in W m⁻² K⁻¹.

        C:
            The heat capacity in W yr m⁻² K⁻¹, so time is in years.

        albedo_ice:
            The albedo of an icy band.

        albedo_free:
            The mean albedo of an ice free band.

        albedo_slope:
            The coefficient of the second Legendre polynomial of the albedo of an ice free band.

        T_ice:
            The temperature in °C below which the band is icy.

        width:
            The width of the transition to ice in kelvin.

        x:
            The sine of the latitude of every band, or one value for all.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        Q: float = 334.4,
        s2: float = -0.482,
        A: float = 203.3,
        B: float = 2.09,
        D: float = 0.649,
        C: float = 10.0,
        albedo_ice: float = 0.62,
        albedo_free: float = 0.319,
        albedo_slope: float = 0.202,
        T_ice: float = -10.0,
        width: float = 1.0,
        x: Annotated[npt.ArrayLike, PerMember('target')] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.Q = Q
        self.s2 = s2
        self.A = A
        self.B = B
        self.D = D
        self.C = C
        self.albedo_ice = albedo_ice
        self.albedo_free = albedo_free
        self.albedo_slope = albedo_slope
        self.T_ice = T_ice
        self.width = width
        self.x = x

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the absorbed insolation, the outgoing radiation, and the meridional diffusion of heat.

        Args:
            context:
                The namespace of the bands, the time `t`, and the constants.
        """
        super()._prepare(context)
        T, x = context.get_value(f'{self.target}.T'), context.get_value('x')
        legendre = (3 * x**2 - 1) / 2
        insolation = context.get_value('Q') * (1 + context.get_value('s2') * legendre)
        free = context.get_value('albedo_free') + context.get_value('albedo_slope') * legendre
        ice = context.get_value('albedo_ice')
        albedo = (ice + free) / 2 - (ice - free) / 2 * tanh(
            (T - context.get_value('T_ice')) / context.get_value('width'),
        )
        transport = context.get_value('D') * ((1 - x**2) * laplacian(T) - 2 * x * gradient(T, 1)[0])
        balance = (
            insolation * (1 - albedo) - (context.get_value('A') + context.get_value('B') * T) + transport
        ) / context.get_value('C')
        self.laws_ = [DynamicLaw(target=T.diff(context.get_value('time')), rate=balance)]


class BudykoSellersSystem(BaseSystem):
    """The Budyko-Sellers energy balance of one hemisphere.

    The balance is resolved in the sine of latitude.

    The temperature of a band at `x = sin(latitude)` follows `C dT/dt = Q s(x) (1 - a(x, T)) - (A + B T) + D d/dx((1 -
    x^2) dT/dx)`, with the annual insolation `s(x) = 1 - 0.482 P2(x)`, where `P2(x) = (3x^2 - 1) / 2`. The albedo is
    `0.319 + 0.202 P2(x)` without ice and rises to 0.62 where the temperature falls below -10 °C. Bands are centred at
    `x = (i + 1/2) / n_bands`, with no heat flux across the equator or the pole. Present insolation keeps both a climate
    with polar ice caps and a snowball Earth. The system has the temperatures `bands.T` from the equator to the pole.

    Args:
        n_bands:
            The number of latitude bands.

        T:
            The initial temperature of every band in °C.

        Q:
            The mean insolation in W m⁻².

        A:
            The outgoing radiation at 0 °C in W m⁻².

        B:
            The increase of outgoing radiation per degree in W m⁻² K⁻¹.

        D:
            The coefficient of meridional heat transport in W m⁻² K⁻¹.

        C:
            The heat capacity in W yr m⁻² K⁻¹, so time is in years.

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
        - Budyko 1969
        - Sellers 1969
        - North 1975
        - Ghil and Lucarini 2020
    """

    _topics = ('field', 'pde', 'energy balance', 'ice-albedo feedback', 'snowball')

    def __init__(
        self,
        *,
        n_bands: int = 30,
        T: float = 15.0,
        Q: float = 334.4,
        A: float = 203.3,
        B: float = 2.09,
        D: float = 0.649,
        C: float = 10.0,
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
        self.n_bands = n_bands
        self.T = T
        self.Q = Q
        self.A = A
        self.B = B
        self.D = D
        self.C = C

    def _build_system(self) -> System:
        """Return the system of the latitude bands of one hemisphere and their energy balance."""
        bands = LatitudeBandElement(
            'bands',
            T=np.full(self.n_bands, float(self.T)),
            space=LatticeSpace(self.n_bands, spacing=1 / self.n_bands, boundary='reflecting'),
        )
        balance = LatitudeEnergyBalanceInteraction(
            'balance',
            target='bands',
            Q=self.Q,
            A=self.A,
            B=self.B,
            D=self.D,
            C=self.C,
            x=(np.arange(self.n_bands) + 0.5) / self.n_bands,
        )
        return System(self.label, components=[bands, balance])


SYSTEM = 'budyko_sellers'

system = BudykoSellersSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(65) * 0.25)

# %%
# Two climates under one sun
# --------------------------
# The steady temperature should fall from the equator to the pole, with an ice cap where it is below -10 °C. A run
# started at -40 °C should instead stay below -10 °C everywhere, since the high albedo of ice reflects enough sunlight
# to keep it frozen.

x = (np.arange(30) + 0.5) / 30
warm = trajectory.get_lattice('bands.T')[-1]
cold = BudykoSellersSystem(T=-40.0).prepare().simulate(horizon=np.arange(51) * 2).get_lattice('bands.T')[-1]
latitude = np.degrees(np.arcsin(x))
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(latitude, warm, 'o-', markersize=3, color='C3', label='started at 15 °C')
ax.plot(latitude, cold, 'o-', markersize=3, color='C0', label='started at -40 °C')
ax.axhline(-10.0, color='black', linestyle='--', linewidth=0.8, label='ice below -10 °C')
ax.set_xlabel('latitude (degrees)')
ax.set_ylabel('steady temperature (°C)')
ax.set_title('Ice cap climate and snowball Earth')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and present insolation keeps both a climate with polar
# ice caps and a snowball Earth.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(BudykoSellersSystem())
capped = _run_default(BudykoSellersSystem(n_bands=18), until=40.0, dt=4.0).get_values('bands.T')[-1]
snowball = _run_default(BudykoSellersSystem(n_bands=18, T=-50.0), until=40.0, dt=4.0).get_values('bands.T')[-1]
assert capped[0] > 20.0 > -10.0 > capped[-1]
assert np.all(np.diff(capped) < 0)
assert np.all(snowball < -10.0)
