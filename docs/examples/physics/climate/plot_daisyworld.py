"""
# Daisyworld

White daisies cool their planet and black daisies warm it. The two populations settle at areas that hold the planet near
the temperature where daisies grow best, and they keep holding it there over a broad interval of luminosities of the
star.
"""

# %%
# The example builds `DaisyworldSystem` with a fifth of the planet covered by each kind of daisy, at the
# luminosity `L = 1`. The default blueprint shows the areas of white and black daisies in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


def _get_daisyworld_temperature(s: SimpleNamespace) -> Expression:
    """Return the effective temperature of Daisyworld, from the areas and the constants of the equations."""
    return _daisyworld_emission(s.planet, s.equations) ** (1 / 4)


def _daisyworld_emission(planet: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the fourth power of the effective temperature of the planet."""
    return params.S * params.L * (1 - DaisyworldSystem._get_daisyworld_albedo(planet, params)) / params.sigma


class DaisyworldSystem(DynamicalSystem):
    """Daisyworld.

    White and black daisies regulate the temperature of their planet through its albedo.

    The areas covered by white and black daisies grow on the bare ground at a rate parabolic in their local temperature,
    with an optimum at 22.5 °C, and die at the rate `gamma`. The effective temperature follows the planetary albedo,
    `sigma T^4 = S L (1 - A)`, and is recorded as the observable `temperature`. The system has the areas `planet.white`
    and `planet.black` and the observable `temperature`.

    Args:
        white:
            The initial area fraction of white daisies.

        black:
            The initial area fraction of black daisies.

        L:
            The luminosity of the sun relative to its present value.

        gamma:
            The death rate of daisies.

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
        - Watson and Lovelock 1983
        - Jensen 2023
    """

    _topics = ('ode', 'regulation', 'Gaia', 'vegetation')

    def __init__(
        self,
        *,
        white: float = 0.2,
        black: float = 0.2,
        L: float = 1.0,
        gamma: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('temperature', _get_daisyworld_temperature),),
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
            element='planet',
            label=label,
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
        self.white = white
        self.black = black
        self.L = L
        self.gamma = gamma

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'white': self.white,
            'black': self.black,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the states and constants that have them, by name."""
        return {
            'white': RealSet.closed_open(0, oo),
            'black': RealSet.closed_open(0, oo),
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'L': self.L,
            'S': 917.0,
            'sigma': 5.67e-08,
            'q': 2060000000.0,
            'p': 1.0,
            'gamma': self.gamma,
            'k': 0.003265,
            'optimum': 295.5,
            'albedo_ground': 0.5,
            'albedo_white': 0.75,
            'albedo_black': 0.25,
        }

    def _get_equations(self) -> Equations:
        """Return the growth and death of white and black daisies on the bare ground."""
        label, names = self._get_element_label(), tuple(self._get_constants())

        def get_rate(s: SimpleNamespace, daisy: str) -> Expression:
            planet = s.get_value(label)
            params = SimpleNamespace(**{name: s.get_value(name) for name in names})
            growth = self._get_growth(planet, params, getattr(params, f'albedo_{daisy}'))
            return s.get_value(f'{label}.{daisy}') * (self._get_bare(planet, params) * growth - params.gamma)

        return {
            'white': lambda s: get_rate(s, 'white'),
            'black': lambda s: get_rate(s, 'black'),
        }

    @staticmethod
    def _get_bare(planet: SimpleNamespace, params: SimpleNamespace) -> Expression:
        """Return the area fraction of bare fertile ground, from the areas of the planet and the constants."""
        return params.p - planet.white - planet.black

    @staticmethod
    def _get_growth(planet: SimpleNamespace, params: SimpleNamespace, albedo: Expression) -> Expression:
        """Return the growth rate of daisies of an albedo.

        The rate is parabolic in their local temperature and zero outside it.
        """
        local = (
            params.q * (DaisyworldSystem._get_daisyworld_albedo(planet, params) - albedo)
            + _daisyworld_emission(planet, params)
        ) ** (1 / 4)
        growth = 1 - params.k * (params.optimum - local) ** 2
        return where(growth > 0, growth, 0)

    @staticmethod
    def _get_daisyworld_albedo(planet: SimpleNamespace, params: SimpleNamespace) -> Expression:
        """Return the planetary albedo.

        The albedo is the area average of the albedos of bare ground and of both daisies.
        """
        bare = params.p - planet.white - planet.black
        return bare * params.albedo_ground + planet.white * params.albedo_white + planet.black * params.albedo_black


SYSTEM = 'daisyworld'

system = DaisyworldSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# Temperature regulation across luminosities
# ------------------------------------------
# A bare planet of albedo 0.5 has the effective temperature `(S L (1 - 0.5) / sigma)^(1/4)`, which grows steadily with
# the luminosity. With daisies, the steady temperature should stay close to the optimum of 22.5 °C over the range of
# luminosities where daisies survive, as black daisies give way to white ones.

S, sigma = 917.0, 5.67e-8
luminosities = np.linspace(0.6, 1.6, 41)
temperatures, whites, blacks = [], [], []
for luminosity in luminosities:
    system_system = DaisyworldSystem(L=luminosity, white=0.05, black=0.05)
    run = system_system.prepare().simulate(horizon=np.arange(201.0))
    temperatures.append(run.get_values('temperature')[-1] - 273.15)
    whites.append(run.get_values('planet.white')[-1])
    blacks.append(run.get_values('planet.black')[-1])
bare = (S * luminosities * 0.5 / sigma) ** 0.25 - 273.15
fig, (climate, areas) = plt.subplots(1, 2, figsize=(10, 4))
climate.plot(luminosities, bare, color='gray', linestyle='--', label='bare planet')
climate.plot(luminosities, temperatures, 'o-', markersize=3, label='with daisies')
climate.axhline(22.5, color='black', linewidth=0.8, label='optimum for daisies')
climate.set_xlabel('luminosity L')
climate.set_ylabel('temperature (°C)')
climate.set_title('Daisies regulate the temperature')
climate.legend()
areas.plot(luminosities, whites, color='C7', label='white daisies')
areas.plot(luminosities, blacks, color='black', label='black daisies')
areas.set_xlabel('luminosity L')
areas.set_ylabel('area covered')
areas.set_title('Steady areas of the daisies')
areas.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and white and black daisies coexist and bring the
# temperature at least 3 K closer to their optimum than bare ground.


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


check_system(DaisyworldSystem())
planet = _run_default(DaisyworldSystem(), until=100.0, dt=1.0, observables=DaisyworldSystem().observables)
bare = _run_default(
    DaisyworldSystem(white=0.0, black=0.0),
    until=1.0,
    dt=1.0,
    observables=DaisyworldSystem().observables,
)
assert planet.get_values('planet.white')[-1] > 0.1
assert planet.get_values('planet.black')[-1] > 0.1
assert abs(planet.get_values('temperature')[-1] - 295.5) < abs(bare.get_values('temperature')[-1] - 295.5) - 3.0
