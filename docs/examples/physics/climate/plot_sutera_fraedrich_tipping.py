"""
# Sutera-Fraedrich tipping

The global mean temperature of a zero-dimensional energy balance fluctuates around its warm equilibrium near 291.6 K
under the noise of the weather. The warm state is stable, yet a run of fluctuations carries the temperature over the
unstable equilibrium near 281 K, and the climate tips: noise-induced tipping. The view shows the temperature
fluctuating at its warm level and then falling abruptly to the cold state.
"""

# %%
# The example builds `SuteraFraedrichTippingSystem` for noise-induced tipping: the controls of Table 1 of Fang et al.
# held fixed and noise of variance 1 K^2 per year. The run lasts 300 years with steps of 0.05 years, and the observer
# saves every second year. The blueprint shows the temperature over the whole run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.tipping_types import NONNEGATIVE, POSITIVE
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import maximum
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

C0 = 1.10869e-8


C1 = 9.7137e9


TIPPING_TYPES = {
    'bifurcation': {
        'drift': 4e-4,
        'b_ini': 1.04e-5,
        'b_fin': 1.04e-5,
        'a_ini': 0.2,
        'nu': 0.0,
        'lam': 0.0,
        'ice_coalbedo': 0.05,
    },
    'noise': {
        'drift': 0.0,
        'b_ini': 1.69e-5,
        'b_fin': 1.69e-5,
        'a_ini': 0.6927,
        'nu': 1.0,
        'lam': 0.0,
        'ice_coalbedo': 0.4,
    },
    'rate': {
        'drift': 0.0,
        'b_ini': 1.69e-5,
        'b_fin': 1.835e-5,
        'a_ini': 0.6927,
        'nu': 0.0,
        'lam': 1e-6,
        'ice_coalbedo': 0.4,
    },
}


SUTERA_FRAEDRICH_TIPPING_SOLVER = SDESolver(dt=0.05)


class StochasticEnergyBalanceInteraction(Interaction):
    """Stochastic energy balance of Sutera and Fraedrich, with a drifting and a ramped control.

    The temperature `T` of the target follows `dT = c0 [-T^4 + c1 mu max(b2 T^2 - a2, ice_coalbedo)] dt + sqrt(nu) dW`,
    the control `mu` decreases at the rate `drift`, and the ramp progress `lam` grows logistically at the rate `rho`,
    with `b2 = b_ini + lam (b_fin - b_ini)` and `a2 = a_ini + c1 mu (b2^2 - b_ini^2) / 4`, so the equilibria are kept
    along the ramp. The coalbedo `b2 T^2 - a2` is bounded from below by `ice_coalbedo`, the coalbedo of an ice-covered
    planet.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the planet.

        drift:
            The rate at which the control `mu` decreases.

        rho:
            The rate of the logistic ramp.

        b_ini:
            The initial value of `b2`.

        b_fin:
            The final value of `b2`.

        a_ini:
            The initial value of `a2`.

        nu:
            The variance of the noise per unit of time.

        ice_coalbedo:
            The coalbedo of an ice-covered planet, the floor of the coalbedo.

        c0:
            The inverse heat capacity.

        c1:
            The scale of the absorbed radiation.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        drift: float = 0.0,
        rho: Annotated[float, NONNEGATIVE] = 0.0,
        b_ini: Annotated[float, NONNEGATIVE] = 1.69e-5,
        b_fin: Annotated[float, NONNEGATIVE] = 1.69e-5,
        a_ini: Annotated[float, NONNEGATIVE] = 0.6927,
        nu: Annotated[float, NONNEGATIVE] = 0.0,
        ice_coalbedo: Annotated[float, NONNEGATIVE] = 0.0,
        c0: Annotated[float, POSITIVE] = C0,
        c1: Annotated[float, POSITIVE] = C1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.drift = drift
        self.rho = rho
        self.b_ini = b_ini
        self.b_fin = b_fin
        self.a_ini = a_ini
        self.nu = nu
        self.ice_coalbedo = ice_coalbedo
        self.c0 = c0
        self.c1 = c1

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the energy balance, the drift of the control, the ramp, and the noise of the temperature.

        Args:
            context:
                The namespace of the planet, the time `t`, and the constants.
        """
        super()._prepare(context)
        T, mu, lam, t = (
            context.get_value(f'{self.target}.T'),
            context.get_value(f'{self.target}.mu'),
            context.get_value(f'{self.target}.lam'),
            context.get_value('time'),
        )
        b2 = context.get_value('b_ini') + lam * (context.get_value('b_fin') - context.get_value('b_ini'))
        a2 = context.get_value('a_ini') + context.get_value('c1') * mu * (b2**2 - context.get_value('b_ini') ** 2) / 4
        coalbedo = maximum(b2 * T**2 - a2, context.get_value('ice_coalbedo'))
        self.laws_ = [
            DynamicLaw(
                target=T.diff(t),
                rate=context.get_value('c0') * (-(T**4) + context.get_value('c1') * mu * coalbedo),
            ),
            DynamicLaw(target=mu.diff(t), rate=-context.get_value('drift')),
            DynamicLaw(target=lam.diff(t), rate=context.get_value('rho') * lam * (1 - lam)),
            DynamicLaw(target=T, noise=context.get_value('nu') ** 0.5),
        ]


class SuteraFraedrichTippingSystem(BaseSystem):
    """The Sutera-Fraedrich stochastic energy balance set up for tipping.

    The tipping is bifurcation-, noise-, or rate-induced.

    The temperature follows `dT = c0 [-T^4 + c1 mu max(b2 T^2 - a2, ice_coalbedo)] dt + sqrt(nu) dW` with the constants
    of Table 1 of Fang et al. and starts at its warm stable equilibrium. In bifurcation-induced tipping, `mu` decreases
    at `4e-4` per year until the warm equilibrium meets the unstable one in a fold near `mu = 0.76`. In noise-induced
    tipping, the controls are fixed and noise of variance `nu = 1` carries the state over the unstable equilibrium. In
    rate-induced tipping, `b2` and `a2` ramp logistically at the rate `rho` with the equilibria preserved, and the state
    fails to track the moving warm equilibrium when `rho` exceeds about 0.175. A tipped state leaves the warm branch and
    falls to the cold equilibrium `T_c = (c1 mu ice_coalbedo)^(1/4)` of the ice-covered planet, where the coalbedo meets
    its floor `ice_coalbedo`. The floor lies below the coalbedo at the unstable equilibrium, so it leaves the warm and
    unstable equilibria unchanged. The model holds for `mu > 0`. The system has the temperature `earth.T`, the control
    `earth.mu`, and the ramp progress `earth.lam`.

    Args:
        tipping:
            The type of tipping, `'bifurcation'`, `'noise'`, or `'rate'`.

        rho:
            The rate of the logistic ramp of rate-induced tipping, per year.

        nu:
            The variance of the noise per year, or `None` for the value of the type, 1 for noise-induced tipping and
            0 otherwise.

        ice_coalbedo:
            The coalbedo of an ice-covered planet, the floor of the coalbedo, or `None` for the value of the type,
            0.05 for bifurcation-induced tipping and 0.4 otherwise.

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

    Raises:
        ValidationError:
            The type of tipping is unknown.

    References:
        - Fang, Wang, Kurths, and Fan 2025
        - Sutera 1981
        - Fraedrich 1978
        - Ashwin et al. 2012
    """

    _topics = ('tipping points', 'energy balance', 'sde', 'B-tipping', 'N-tipping', 'R-tipping')

    def __init__(
        self,
        *,
        tipping: str = 'noise',
        rho: float = 0.18,
        nu: float | None = None,
        ice_coalbedo: float | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SUTERA_FRAEDRICH_TIPPING_SOLVER,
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
        self.tipping = tipping
        self.rho = rho
        self.nu = nu
        self.ice_coalbedo = ice_coalbedo

    @staticmethod
    def _warm_state(mu: float, b2: float, a2: float) -> float:
        """Return the warm stable equilibrium of the energy balance.

        The equilibrium is the largest root of `T^4 = c1 mu (b2 T^2 - a2)`.
        """
        root = C1 * mu * b2 + math.sqrt((C1 * mu * b2) ** 2 - 4 * C1 * mu * a2)
        return math.sqrt(root / 2)

    def _check(self) -> None:
        """Raise an error for a model constant the system cannot take.

        Raises:
            ValidationError:
                The type of tipping is unknown.
        """
        super()._check()
        if self.tipping not in TIPPING_TYPES:
            error_msg = (
                f'The tipping of {self._get_owner()} is {self.tipping!r}. Use one of {", ".join(TIPPING_TYPES)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the planet at its warm equilibrium and its energy balance."""
        values = TIPPING_TYPES[self.tipping]
        earth = Element(
            'earth',
            states={'T': self._warm_state(1.0, values['b_ini'], values['a_ini']), 'mu': 1.0, 'lam': values['lam']},
        )
        balance = StochasticEnergyBalanceInteraction(
            'balance',
            target='earth',
            drift=values['drift'],
            rho=self.rho if self.tipping == 'rate' else 0.0,
            b_ini=values['b_ini'],
            b_fin=values['b_fin'],
            a_ini=values['a_ini'],
            nu=values['nu'] if self.nu is None else self.nu,
            ice_coalbedo=values['ice_coalbedo'] if self.ice_coalbedo is None else self.ice_coalbedo,
        )
        return System(self.label, components=[earth, balance])


SYSTEM = 'sutera_fraedrich_tipping'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/earth/T', name='temperature (K)', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SuteraFraedrichTippingSystem(tipping='noise', random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
simulation = system.prepare().simulate(horizon=np.arange(601) * 0.5, observers=[observer])

# %%
# Three types of tipping
# ----------------------
# In bifurcation-induced tipping, the control `mu` falls at `4e-4` per year, and the warm state should track its
# equilibrium until the equilibrium meets the unstable one at the fold `mu = 4 a2 / (c1 b2^2) = 0.76`, then fall. The
# coalbedo `b2 T^2 - a2` has the floor `ice_coalbedo` of an ice-covered planet, 0.05 for this type, so the tipped
# state falls to the cold equilibrium `(c1 mu ice_coalbedo)^(1/4)`, near 135 K at the end of the run in year 800. In
# rate-induced tipping, the controls ramp to values that keep a warm equilibrium, and a slow ramp at `rho = 0.16`
# should follow it to 303 K while a fast ramp at `rho = 0.2` should lose it and tip. Fang et al. put the critical
# rate near 0.175.

bifurcation = SuteraFraedrichTippingSystem(tipping='bifurcation').prepare().simulate(horizon=np.arange(401) * 2.0)
fold = 4 * 0.2 / (9.7137e9 * 1.04e-5**2)
controls = np.asarray(bifurcation.get_values('earth.mu'))
fig, (ramped, rates) = plt.subplots(1, 2, figsize=(10, 4))
ramped.plot(controls, bifurcation.get_values('earth.T'), label='temperature')
ramped.plot(controls, (9.7137e9 * controls * 0.05) ** 0.25, color='gray', linestyle='--', label='cold equilibrium')
ramped.axvline(fold, color='black', linestyle=':', label=f'fold at mu = {fold:.3f}')
ramped.set_xlim(1.0, 0.68)
ramped.set_ylim(100, 300)
ramped.set_xlabel('control mu, falling over time')
ramped.set_ylabel('temperature (K)')
ramped.set_title('B-tipping past the fold')
ramped.legend()
for rho in (0.16, 0.2):
    trajectory = SuteraFraedrichTippingSystem(tipping='rate', rho=rho).prepare().simulate(horizon=np.arange(301) * 0.5)
    rates.plot(trajectory.times, trajectory.get_values('earth.T'), label=f'rho = {rho}')
rates.set_ylim(240, 310)
rates.set_xlabel('time (years)')
rates.set_ylabel('temperature (K)')
rates.set_title('R-tipping above a critical rate')
rates.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, it has a critical rate of tipping, it settles at the
# cold equilibrium after noise, rate, or bifurcation tipping, and its type of tipping sets the floor of the
# coalbedo.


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


def _temperatures(system, horizon=None):
    """Return the temperatures and the controls of a run of a tipping system to a horizon."""
    trajectory = system.prepare().simulate(horizon)
    return np.ravel(trajectory.get_values('earth.T')), np.ravel(trajectory.get_values('earth.mu'))


check_system(SuteraFraedrichTippingSystem(tipping='noise', random_state=0))
solver = SuteraFraedrichTippingSystem().prepare().system_.solver
slow = _run_default(SuteraFraedrichTippingSystem(tipping='rate', rho=0.16), until=300.0, dt=1.0, solver=solver)
fast = _run_default(SuteraFraedrichTippingSystem(tipping='rate', rho=0.2), until=300.0, dt=1.0, solver=solver)
slow, fast = slow.get_values('earth.T'), fast.get_values('earth.T')
assert slow.min() > 290
assert slow[-1] > 300
assert 240 < fast[-1] < 260
for params, until, final in [
    ({'tipping': 'noise', 'random_state': 0}, 3000, 249.7),
    ({'tipping': 'rate', 'rho': 0.25}, 300, 249.7),
]:
    temperatures, _ = _temperatures(SuteraFraedrichTippingSystem(**params), np.arange(2 * until + 1) * 0.5)
    assert np.isfinite(temperatures).all()
    assert temperatures.min() > 100
    assert abs(temperatures[-1] - final) <= 5.0
tipped = SuteraFraedrichTippingSystem(tipping='bifurcation')
temperatures, controls = _temperatures(tipped, np.arange(401) * 2.0)
balance = tipped.prepare().system_.components[1]
assert np.isfinite(temperatures).all()
assert temperatures.min() > 100
assert abs(temperatures[-1] - (balance.c1 * controls[-1] * balance.ice_coalbedo) ** 0.25) <= 5.0
for params, floor in [
    ({'tipping': 'bifurcation'}, 0.05),
    ({'tipping': 'rate'}, 0.4),
    ({'tipping': 'rate', 'ice_coalbedo': 0.3}, 0.3),
]:
    assert SuteraFraedrichTippingSystem(**params).prepare().system_.components[1].ice_coalbedo == floor
warm = SuteraFraedrichTippingSystem(tipping='rate').prepare()
assert round(warm.system_.components[0].values['T'], 1) == 291.6
