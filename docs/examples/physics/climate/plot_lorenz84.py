"""
# Lorenz-84

The westerly jet `x` and the travelling eddies `y` and `z` exchange energy without ever settling: the jet strengthens
while the eddies are weak, the eddies then grow on it and weaken it, and the cycle repeats irregularly.
"""

# %%
# The example builds `Lorenz84System` with Lorenz's constants `a = 0.25`, `b = 4`, `F = 8`, and `G = 1`, and
# runs for 100 time units. The default blueprint shows the jet and the two eddy phases in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class Lorenz84Element(Element):
    """Atmosphere of Lorenz-84.

    The general circulation is reduced to a westerly jet `x` and a travelling wave of eddies, whose cosine and sine
    phases are `y` and `z`. `Lorenz84Interaction` gives their laws.

    Args:
        label:
            The label of the atmosphere.

        x:
            The initial strength of the westerly jet.

        y:
            The initial cosine phase of the eddies.

        z:
            The initial sine phase of the eddies.
    """

    def __init__(self, label: str, *, x: float = 1.0, y: float = 1.0, z: float = 1.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class Lorenz84Interaction(Interaction):
    """Forcing and damping of the jet of Lorenz-84 and its exchange with the eddies.

    The jet `x` and the phases `y` and `z` of the eddies of the target follow `x' = -y^2 - z^2 - a x + a F`,
    `y' = x y - b x z - y + G`, and `z' = b x y + x z - z`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the atmosphere.

        a:
            The damping of the jet relative to the eddies.

        b:
            The displacement of the eddies by the jet.

        F:
            The forcing of the jet by the equator-to-pole temperature contrast.

        G:
            The forcing of the eddies by the land-sea contrast.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = 0.25,
        b: float = 4.0,
        F: float = 8.0,
        G: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.F = F
        self.G = G

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the jet and of both phases of the eddies.

        Args:
            context:
                The namespace of the atmosphere, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, y, z, t = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
            context.get_value('time'),
        )
        a, b = context.get_value('a'), context.get_value('b')
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=-(y**2) - z**2 - a * x + a * context.get_value('F')),
            DynamicLaw(target=y.diff(t), rate=x * y - b * x * z - y + context.get_value('G')),
            DynamicLaw(target=z.diff(t), rate=b * x * y + x * z - z),
        ]


class Lorenz84System(BaseSystem):
    """Lorenz-84, the general circulation as a westerly jet and a travelling wave.

    The system is chaotic for `F = 8`.

    The jet `x` and the cosine and sine phases `y` and `z` of the eddies follow `dx/dt = -y^2 - z^2 - a x + a F`, `dy/dt
    = x y - b x z - y + G`, and `dz/dt = b x y + x z - z`. The system has the states `atmosphere.x`, `atmosphere.y`, and
    `atmosphere.z`.

    Args:
        x:
            The initial strength of the westerly jet.

        y:
            The initial cosine phase of the eddies.

        z:
            The initial sine phase of the eddies.

        a:
            The damping of the jet relative to the eddies.

        b:
            The displacement of the eddies by the jet.

        F:
            The forcing of the jet by the equator-to-pole temperature contrast.

        G:
            The forcing of the eddies by the land-sea contrast.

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
        - Lorenz 1984
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'atmosphere', 'general circulation')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
        a: float = 0.25,
        b: float = 4.0,
        F: float = 8.0,
        G: float = 1.0,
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
        self.x = x
        self.y = y
        self.z = z
        self.a = a
        self.b = b
        self.F = F
        self.G = G

    def _build_system(self) -> System:
        """Return the system of the jet and the eddies of the atmosphere."""
        return System(
            self.label,
            components=[
                Lorenz84Element('atmosphere', x=self.x, y=self.y, z=self.z),
                Lorenz84Interaction('circulation', target='atmosphere', a=self.a, b=self.b, F=self.F, G=self.G),
            ],
        )


SYSTEM = 'lorenz84'

system = Lorenz84System()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = system.prepare().simulate(horizon=np.arange(2001) * 0.05, observers=[observer])

# %%
# A chaotic attractor
# -------------------
# The trajectory should fill a strange attractor rather than close on a cycle, and the Benettin estimate of the
# Lyapunov spectrum should have one positive exponent, one near zero along the flow, and a negative sum, since the flow
# contracts volumes.

settled = trajectory.times > 10
exponents = lyapunov(system.prepare().system_, kind_params={'until': 500.0, 'dt': 0.01}).exponents
fig, (attractor, spectrum) = plt.subplots(1, 2, figsize=(10, 4))
attractor.plot(
    trajectory.get_values('atmosphere.x')[settled],
    trajectory.get_values('atmosphere.y')[settled],
    linewidth=0.5,
)
attractor.set_xlabel('jet x')
attractor.set_ylabel('eddy phase y')
attractor.set_title('Strange attractor')
spectrum.bar(range(1, len(exponents) + 1), exponents)
spectrum.axhline(0.0, color='black', linewidth=0.8)
for index, value in enumerate(exponents, start=1):
    spectrum.annotate(f'{value:.3f}', (index, value), ha='center', va='bottom' if value > 0 else 'top')
spectrum.set_xticks(range(1, len(exponents) + 1))
spectrum.set_xlabel('exponent')
spectrum.set_ylabel('Lyapunov exponent')
spectrum.set_title('One positive exponent: chaos')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and without eddies or land-sea forcing the jet relaxes
# to the forcing `F`.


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


check_system(Lorenz84System())
jet = _run_default(Lorenz84System(y=0.0, z=0.0, G=0.0), until=60.0, dt=1.0).get_values('atmosphere.x')[-1]
assert abs(jet - 8.0) < 1e-3
