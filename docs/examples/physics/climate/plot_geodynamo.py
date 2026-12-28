"""
# Geodynamo reversals

The dipolar field `D` stays in one polarity for a while, oscillating around it, then flips to the other polarity at
an irregular time, as the magnetic field of the Earth has reversed throughout its history.
"""

# %%
# The example builds `GeodynamoSystem` with Gissinger's constants `mu = 0.119`, `nu = 0.1`, and
# `Gamma = 0.9`. The run covers 600 time units, and the default blueprint shows the quadrupolar field `Q`, the dipolar
# field `D`, and the velocity `V` in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class GeodynamoInteraction(Interaction):
    """Growth and damping of the fields of Gissinger's geodynamo and the forcing of its flow.

    The quadrupolar field `Q`, the dipolar field `D`, and the velocity `V` of the target follow `Q' = mu Q - V D`,
    `D' = -nu D + V Q`, and `V' = Gamma - V + Q D`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the dynamo.

        mu:
            The growth rate of the quadrupole.

        nu:
            The damping rate of the dipole.

        Gamma:
            The forcing of the flow.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 0.119,
        nu: float = 0.1,
        Gamma: float = 0.9,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.nu = nu
        self.Gamma = Gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of both fields and of the velocity.

        Args:
            context:
                The namespace of the dynamo, the time `t`, and the constants.
        """
        super()._prepare(context)
        Q, D, V, t = (
            context.get_value(f'{self.target}.Q'),
            context.get_value(f'{self.target}.D'),
            context.get_value(f'{self.target}.V'),
            context.get_value('time'),
        )
        self.laws_ = [
            DynamicLaw(target=Q.diff(t), rate=context.get_value('mu') * Q - V * D),
            DynamicLaw(target=D.diff(t), rate=-context.get_value('nu') * D + V * Q),
            DynamicLaw(target=V.diff(t), rate=context.get_value('Gamma') - V + Q * D),
        ]


class GeodynamoSystem(BaseSystem):
    """Gissinger's geodynamo, whose dipole field reverses at irregular times.

    The quadrupolar field `Q`, the dipolar field `D`, and the velocity `V` follow `dQ/dt = mu Q - V D`, `dD/dt = -nu D +
    V Q`, and `dV/dt = Gamma - V + Q D`. The equations are symmetric under `(Q, D) -> (-Q, -D)`, so the chaotic flow
    visits both polarities of the dipole. The system has the states `dynamo.Q`, `dynamo.D`, and `dynamo.V`.

    Args:
        Q:
            The initial quadrupolar field.

        D:
            The initial dipolar field.

        V:
            The initial velocity.

        mu:
            The growth rate of the quadrupole.

        nu:
            The damping rate of the dipole.

        Gamma:
            The forcing of the flow.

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
        - Gissinger 2012
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'geomagnetism', 'reversals')

    def __init__(
        self,
        *,
        Q: float = 0.1,
        D: float = 0.1,
        V: float = 0.1,
        mu: float = 0.119,
        nu: float = 0.1,
        Gamma: float = 0.9,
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
        self.Q = Q
        self.D = D
        self.V = V
        self.mu = mu
        self.nu = nu
        self.Gamma = Gamma

    def _build_system(self) -> System:
        """Return the system of the fields and the flow of the dynamo."""
        return System(
            self.label,
            components=[
                Element('dynamo', values={'Q': self.Q, 'D': self.D, 'V': self.V}),
                GeodynamoInteraction('dynamics', target='dynamo', mu=self.mu, nu=self.nu, Gamma=self.Gamma),
            ],
        )


SYSTEM = 'geodynamo'

system = GeodynamoSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(1201) * 0.5)

# %%
# Two polarities and irregular reversals
# --------------------------------------
# The equations are symmetric under `(Q, D) -> (-Q, -D)`, so the chaotic attractor should have two lobes of opposite
# polarity. In a long run, counting a reversal when `|D|` exceeds 0.5 with the opposite sign, the times spent in one
# polarity should be irregular, with a broad distribution of durations.

run = GeodynamoSystem().prepare().simulate(horizon=np.arange(40001) * 0.5)
settled = run.times > 500
times, Q, D = run.times[settled], run.get_values('dynamo.Q')[settled], run.get_values('dynamo.D')[settled]
strong = np.abs(D) > 0.5
polarity = np.sign(D[strong])
flips = times[strong][1:][polarity[1:] != polarity[:-1]]
durations = np.diff(flips)
fig, (attractor, intervals) = plt.subplots(1, 2, figsize=(10, 4))
attractor.plot(Q[:4000], D[:4000], linewidth=0.3)
attractor.set_xlabel('quadrupole Q')
attractor.set_ylabel('dipole D')
attractor.set_title('Two lobes of opposite polarity')
intervals.hist(durations, bins=np.logspace(np.log10(durations.min()), np.log10(durations.max()), 25))
intervals.set_xscale('log')
intervals.set_xlabel('time between reversals')
intervals.set_ylabel('count')
intervals.set_title(f'{len(durations)} polarity intervals')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, reversing both fields reverses the trajectory, and the
# dipole reverses on its own.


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


def _sign_changes(values):
    """Return the number of times a series changes sign."""
    return int((np.diff(np.sign(values)) != 0).sum())


check_system(GeodynamoSystem())
north = _run_default(GeodynamoSystem(Q=0.1, D=0.2), until=50.0, dt=1.0)
south = _run_default(GeodynamoSystem(Q=-0.1, D=-0.2), until=50.0, dt=1.0)
assert np.allclose(north.get_values('dynamo.D'), -south.get_values('dynamo.D'), atol=1e-4)
assert np.allclose(north.get_values('dynamo.V'), south.get_values('dynamo.V'), atol=1e-4)
assert _sign_changes(_run_default(GeodynamoSystem(), until=300.0, dt=1.0).get_values('dynamo.D')) > 2
