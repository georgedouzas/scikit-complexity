"""
# Stommel's thermohaline circulation

The overturning of the ocean has two stable modes: a strong circulation driven by the temperature difference between
the equator and the pole, and a weak reversed one driven by salinity. Started with no salinity difference, the boxes
settle in the thermal mode.
"""

# %%
# The example builds `StommelSystem` with the forcings `eta1 = 3`, `eta2 = 1.2`, and `eta3 = 0.3`, starting
# at `T = 3` and `S = 0`. The default blueprint shows the temperature and salinity differences in one time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import abs_symbolic

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class StommelInteraction(Interaction):
    """Relaxation and mixing of the temperature and salinity differences of two ocean boxes.

    The differences `T` and `S` of the target follow `T' = eta1 - T (1 + |T - S|)` and `S' = eta2 - S (eta3 + |T -
    S|)`, a relaxation to their forcing and a mixing by a flow proportional to the density difference.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the boxes.

        eta1:
            The thermal forcing.

        eta2:
            The freshwater forcing.

        eta3:
            The ratio of the relaxation times of temperature and salinity.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta1: float = 3.0,
        eta2: float = 1.2,
        eta3: float = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the temperature and salinity differences.

        Args:
            context:
                The namespace of the boxes, the time `t`, and the constants.
        """
        super()._prepare(context)
        T, S, t = (
            context.get_value(f'{self.target}.T'),
            context.get_value(f'{self.target}.S'),
            context.get_value('time'),
        )
        flow = abs_symbolic(T - S)
        self.laws_ = [
            DynamicLaw(target=T.diff(t), rate=context.get_value('eta1') - T * (1 + flow)),
            DynamicLaw(target=S.diff(t), rate=context.get_value('eta2') - S * (context.get_value('eta3') + flow)),
        ]


class StommelSystem(BaseSystem):
    """Stommel's two-box thermohaline circulation.

    The circulation is bistable between a thermal and a haline mode.

    The dimensionless differences of temperature `T` and salinity `S` between an equatorial and a polar box relax to
    their forcing and are mixed by a flow proportional to the density difference `|T - S|`: `dT/dt = eta1 - T (1 + |T -
    S|)` and `dS/dt = eta2 - S (eta3 + |T - S|)`. For the default constants a strong circulation driven by temperature
    and a weak one driven by salinity are both stable. The system has the differences `ocean.T` and `ocean.S`.

    Args:
        T:
            The initial temperature difference.

        S:
            The initial salinity difference.

        eta1:
            The thermal forcing.

        eta2:
            The freshwater forcing.

        eta3:
            The ratio of the relaxation times of temperature and salinity.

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
        - Stommel 1961
        - Cessi 1994
        - Ghil and Lucarini 2020
    """

    _topics = ('ode', 'bistability', 'thermohaline circulation', 'tipping')

    def __init__(
        self,
        *,
        T: float = 3.0,
        S: float = 0.0,
        eta1: float = 3.0,
        eta2: float = 1.2,
        eta3: float = 0.3,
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
        self.T = T
        self.S = S
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3

    def _build_system(self) -> System:
        """Return the system of the two ocean boxes and their circulation."""
        return System(
            self.label,
            components=[
                Element('ocean', states={'T': self.T, 'S': self.S}),
                StommelInteraction('circulation', target='ocean', eta1=self.eta1, eta2=self.eta2, eta3=self.eta3),
            ],
        )


SYSTEM = 'stommel'

system = StommelSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(501) * 0.1, observers=[observer])

# %%
# Two basins of circulation
# -------------------------
# The flow is proportional to the density difference `T - S`. Runs from a grid of initial differences should end either
# in the thermal mode, with `T > S`, or in the haline mode, with `S > T`, so the phase plane splits into two basins.

fig, ax = plt.subplots(figsize=(6, 5))
for T0 in np.linspace(0.1, 2.9, 8):
    for S0 in np.linspace(0.1, 2.9, 8):
        run = StommelSystem(T=T0, S=S0).prepare().simulate(horizon=np.arange(501) * 0.1)
        T, S = run.get_values('ocean.T'), run.get_values('ocean.S')
        ax.plot(T, S, color='C3' if T[-1] > S[-1] else 'C0', linewidth=0.7)
        ax.plot(T[-1], S[-1], 'o', color='black', markersize=6)
ax.plot([0, 3], [0, 3], color='gray', linestyle='--', label='no flow, T = S')
ax.set_xlabel('temperature difference T')
ax.set_ylabel('salinity difference S')
ax.set_title('Thermal mode (red) and haline mode (blue)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the boxes settle in a thermal circulation from a warm
# start and in a haline one from a salty start, under the default solver of their laws.


def _settle(system):
    """Return the run of the components of a system to time 100 under the default solver of their laws."""
    components = system.prepare().system_.set_params(solver='auto').prepare()
    return components.simulate(horizon=np.arange(101.0))


check_system(StommelSystem())
thermal = _settle(StommelSystem(T=3.0, S=0.0))
haline = _settle(StommelSystem(T=0.0, S=4.0))
assert thermal.get_values('ocean.T')[-1] - thermal.get_values('ocean.S')[-1] > 0.3
assert haline.get_values('ocean.T')[-1] - haline.get_values('ocean.S')[-1] < 0.0
