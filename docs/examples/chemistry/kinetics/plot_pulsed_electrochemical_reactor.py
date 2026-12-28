"""
# Pulsed electrochemical reactor

Every current pulse charges the electrode and raises its overpotential `eta`, which drives a reaction that consumes
the reactant `c`. Between pulses the overpotential relaxes and the feed restores the reactant, so the reactor settles
into a periodic response locked to the pulse train.
"""

# %%
# The example builds `PulsedElectrochemicalReactorSystem` with pulses of current 5 lasting 2 time units every 10 time
# units, and runs for twelve pulses. The default blueprint shows the overpotential and the reactant in one time series
# view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import pulse_train
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class PulsedElectrodeElement(Element):
    """Electrode of a stirred electrochemical reactor, with its overpotential `eta` and reactant concentration `c`.

    The electrode kinetics of `PulsedElectrochemicalReactorSystem` change both.

    Args:
        label:
            The label of the electrode.

        eta:
            The initial overpotential.

        c:
            The initial reactant concentration, relative to the feed.
    """

    def __init__(
        self,
        label: str,
        *,
        eta: float = 0.0,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.eta = eta
        self.c = c


class ElectrodeKineticsInteraction(Interaction):
    """Kinetics of an electrode that a train of current pulses charges.

    In units of the exchange current and of the thermal voltage, the overpotential follows
    `C deta/dt = i(t) - i_F`, with the Butler-Volmer current `i_F = c exp(alpha eta) - exp(-(1 - alpha) eta)`, and the
    reactant concentration follows `dc/dt = (1 - c) / tau - kappa i_F`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the electrode.

        C:
            The capacitance of the double layer.

        alpha:
            The transfer coefficient.

        tau:
            The residence time of the reactor.

        kappa:
            The consumption of reactant per unit of Faradaic current.

        current:
            The current of a pulse.

        period:
            The time between the starts of pulses.

        width:
            The duration of a pulse.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        C: Annotated[float, RealSet.open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.5,
        tau: Annotated[float, RealSet.open(0, oo)] = 10.0,
        kappa: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        current: float = 5.0,
        period: float = 10.0,
        width: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.C = C
        self.alpha = alpha
        self.tau = tau
        self.kappa = kappa
        self.current = current
        self.period = period
        self.width = width

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the charging of the double layer and the balance of the reactant.

        Args:
            context:
                The namespace of the electrode.
        """
        super()._prepare(context)
        s, eta, c = context, context.get_value(f'{self.target}.eta'), context.get_value(f'{self.target}.c')
        faradaic = c * exp(s.get_value('alpha') * eta) - exp(-(1 - s.get_value('alpha')) * eta)
        applied = s.get_value('current') * pulse_train(s.get_value('time'), self.period, self.width)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=eta.diff(s.get_value('time')), rate=(applied - faradaic) / s.get_value('C')),
            DynamicLaw(
                target=c.diff(s.get_value('time')),
                rate=(1 - c) / s.get_value('tau') - s.get_value('kappa') * faradaic,
            ),
        ]


class PulsedElectrochemicalReactorSystem(BaseSystem):
    """A stirred electrochemical reactor driven by current pulses.

    A train of current pulses drives its electrode.

    Every pulse charges the double layer, the overpotential drives a Butler-Volmer current that consumes the reactant,
    and the feed restores it between pulses. The overpotential is `electrode.eta` and the concentration
    `electrode.c`.

    Args:
        eta:
            The initial overpotential.

        c:
            The initial reactant concentration, relative to the feed.

        C:
            The capacitance of the double layer.

        alpha:
            The transfer coefficient.

        tau:
            The residence time of the reactor.

        kappa:
            The consumption of reactant per unit of Faradaic current.

        current:
            The current of a pulse.

        period:
            The time between the starts of pulses.

        width:
            The duration of a pulse.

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
        - Trzaska 2023
        - Bard and Faulkner 2001
    """

    _topics = ('ode', 'electrochemistry', 'pulses', 'driven')

    def __init__(
        self,
        *,
        eta: float = 0.0,
        c: float = 1.0,
        C: float = 1.0,
        alpha: float = 0.5,
        tau: float = 10.0,
        kappa: float = 0.05,
        current: float = 5.0,
        period: float = 10.0,
        width: float = 2.0,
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
        self.eta = eta
        self.c = c
        self.C = C
        self.alpha = alpha
        self.tau = tau
        self.kappa = kappa
        self.current = current
        self.period = period
        self.width = width

    def _build_system(self) -> System:
        """Return the electrode and the kinetics that charge the double layer and balance the reactant."""
        kinetics = ElectrodeKineticsInteraction(
            'kinetics',
            target='electrode',
            C=self.C,
            alpha=self.alpha,
            tau=self.tau,
            kappa=self.kappa,
            current=self.current,
            period=self.period,
            width=self.width,
        )
        electrode = PulsedElectrodeElement('electrode', eta=self.eta, c=self.c)
        return System(self.label, components=[electrode, kinetics])


SYSTEM = 'pulsed_electrochemical_reactor'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = (
    PulsedElectrochemicalReactorSystem().prepare().simulate(observers=[observer], horizon=np.arange(1201) * 0.1)
)

# %%
# Locking to the pulse train
# --------------------------
# Cut into one piece per pulse period, the response should repeat: after the first few pulses the pieces of `eta` and
# `c` should lie on top of each other, and the reactant left at the start of each pulse should converge to one value.

period = 10.0
samples = round(period / 0.1)
eta, c = trajectory.get_values('electrode.eta')[:-1], trajectory.get_values('electrode.c')[:-1]
phase = np.arange(samples) * 0.1
fig, (cycles, strobe) = plt.subplots(1, 2, figsize=(10, 4))
colors = plt.cm.viridis(np.linspace(0, 1, len(eta) // samples))
for index, color in enumerate(colors):
    piece = slice(index * samples, (index + 1) * samples)
    cycles.plot(phase, eta[piece], color=color, linewidth=1)
    cycles.plot(phase, c[piece], color=color, linewidth=1, linestyle='--')
cycles.set_xlabel('time since the pulse started')
cycles.set_ylabel('eta (solid) and c (dashed)')
cycles.set_title('Successive periods, from purple to yellow')
strobe.plot(np.arange(len(colors)), c[::samples][: len(colors)], 'o-')
strobe.set_xlabel('pulse')
strobe.set_ylabel('reactant c at the start of the pulse')
strobe.set_title('The stroboscopic reactant converges')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and every pulse raises the overpotential and depletes
# the reactant, which recovers between pulses into a periodic response.


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt, *, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(PulsedElectrochemicalReactorSystem())

pulsed = _run(PulsedElectrochemicalReactorSystem(), until=100.0, dt=0.5)
times, eta, c = pulsed.times, pulsed.get_values('electrode.eta'), pulsed.get_values('electrode.c')
starts, ends, recovered = (np.isin(times, 10.0 * np.arange(6) + phase) for phase in (0.0, 2.0, 9.5))
assert (eta[ends] > eta[starts]).all()
assert (c[ends] < c[starts]).all()
assert (c[recovered] > c[ends]).all()
assert np.isclose(c[times == 99.5][0], c[times == 89.5][0], atol=1e-3)
