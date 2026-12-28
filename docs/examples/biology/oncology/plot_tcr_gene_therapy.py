"""
# TCR gene therapy

The effector cells and the tumour cells swing in damped predator-prey cycles and settle on a dormant tumour of about
twelve thousand cells, far below the carrying capacity of a billion.
"""

# %%
# The example builds `TCRGeneTherapySystem` with the constants of the book of Padmanabhan, Meskin, and Al Moustafa
# (2021) and a thousand effector and tumour cells, and runs for 1500 days. The observer saves every second frame with
# the default blueprint, whose primary view is the time series of the two populations.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.optimize import fsolve

from shared.biology.kinetics import MichaelisMentenInteraction
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class TcrGeneTherapyElement(Element):
    """Effector cells and tumour cells under a gene therapy.

    The therapy makes the T cells express a tumour receptor.

    The effector cells follow `dE/dt = s + alpha A - d1 E + r1 E / (E + g1)` and the tumour cells
    `dA/dt = r2 A (1 - b A) - a E A / (A + g2)`, a predator-prey system of the immune attack.

    The element holds the states and has no laws of its own. The interactions of `TCRGeneTherapySystem` hold the
    constants.

    Args:
        label:
            The label of the tumour site.

        E:
            The initial number of effector cells.

        A:
            The initial number of tumour cells.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.A = A


class TCRGeneTherapySystem(BaseSystem):
    """The predator-prey system of a gene therapy against a tumour.

    The therapy lets the T cells recognise the tumour.

    The effector cells follow `dE/dt = s + alpha A - d1 E + r1 E / (E + g1)` and the tumour cells `dA/dt = r2 A (1 - b
    A) - a E A / (A + g2)`. The book takes the time-varying influx, antigenicity, growth, and kill as constants. Cells
    are counts and time is in days. The tumour and the effector cells oscillate in damped cycles and settle on a dormant
    tumour far below its carrying capacity. The system has the effector cells `site.E` and the tumour cells `site.A`.

    Args:
        E:
            The initial number of effector cells.

        A:
            The initial number of tumour cells.

        s:
            The influx rate of effector cells, per day.

        alpha:
            The antigenicity of the tumour, per day.

        d1:
            The death rate of effector cells, per day.

        r1:
            The proliferation rate of effector cells, per day.

        g1:
            The half-saturation constant of the proliferation of effector cells.

        r2:
            The growth rate of tumour cells, per day.

        b:
            The reciprocal carrying capacity of tumour cells, per cell.

        a:
            The kill rate that the therapy gives the effector cells, per day.

        g2:
            The half-saturation constant of the kill, in cells.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Tsygvintsev, Marino, and Kirschner 2013
    """

    _topics = ('gene therapy', 'immunotherapy', 'ode', 'predator-prey')

    def __init__(
        self,
        *,
        E: float = 1000.0,
        A: float = 1000.0,
        s: float = 1.0,
        alpha: float = 0.05,
        d1: float = 0.03,
        r1: float = 0.1245,
        g1: float = 0.001,
        r2: float = 0.18,
        b: float = 1e-09,
        a: float = 1.0,
        g2: float = 100000.0,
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
        self.E = E
        self.A = A
        self.s = s
        self.alpha = alpha
        self.d1 = d1
        self.r1 = r1
        self.g1 = g1
        self.r2 = r2
        self.b = b
        self.a = a
        self.g2 = g2

    def _build_system(self) -> System:
        """Return the system of the predator-prey system of a gene therapy.

        The therapy lets the T cells recognise the tumour.
        """
        s = self.s
        site = TcrGeneTherapyElement(
            'site',
            E=self.E,
            A=self.A,
        )
        interactions = [
            DosingInteraction('influx', target='site', state='E', dose=s),
            Interaction(
                'stimulation',
                roles={'target': 'site'},
                constants={'alpha': self.alpha},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.E'), rate=s.get_value('alpha') * s.get_value('site.A')),
                ],
            ),
            ReactionInteraction(
                'effector_death',
                target='site',
                reactants={'E': 1},
                k=self.d1,
            ),
            MichaelisMentenInteraction(
                'self_proliferation',
                target='site',
                products={'E': 1},
                substrate='E',
                vmax=self.r1,
                km=self.g1,
            ),
            Interaction(
                'tumour_growth',
                roles={'target': 'site'},
                constants={'r2': self.r2, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.A'),
                        rate=s.get_value('r2') * s.get_value('site.A') * (1 - s.get_value('b') * s.get_value('site.A')),
                    ),
                ],
            ),
            MichaelisMentenInteraction(
                'kill',
                target='site',
                reactants={'A': 1},
                substrate='A',
                vmax=self.a,
                km=self.g2,
                modifiers={'E': 1},
            ),
        ]
        return System(self.label, components=[site, *interactions])


SYSTEM = 'tcr_gene_therapy'


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = TCRGeneTherapySystem().prepare().simulate(horizon=np.arange(301) * 5, observers=[observer])

# %%
# Spiral into the dormant state
# -----------------------------
# The equilibrium solves `s + alpha A - d1 E + r1 E / (E + g1) = 0` and `r2 (1 - b A) = a E / (A + g2)`. In the plane of
# the tumour and the effector cells the trajectory should spiral into that point.


def rates(y):
    E, A = y
    return [1 + 0.05 * A - 0.03 * E + 0.1245 * E / (E + 1e-3), 0.18 * A * (1 - 1e-9 * A) - E * A / (A + 1e5)]


effectors, tumour = trajectory.get_values('site.E'), trajectory.get_values('site.A')
E_star, A_star = fsolve(rates, [effectors[-1], tumour[-1]])
fig, (series, plane) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, tumour, label='tumour cells')
series.plot(trajectory.times, effectors, label='effector cells')
series.axhline(A_star, color='grey', linestyle=':', label='dormant tumour')
series.set_xlabel('time (days)')
series.set_ylabel('cells')
series.set_title('Damped tumour-immune cycles')
series.legend()
plane.plot(tumour, effectors, label='simulated')
plane.plot(A_star, E_star, 'o', color='black', label='equilibrium')
plane.set_xlabel('tumour cells')
plane.set_ylabel('effector cells')
plane.set_title('The trajectory spirals into the equilibrium')
plane.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the tumour and effector cells settle on the coexistence
# equilibrium far below the capacity.

check_system(TCRGeneTherapySystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


def _run_optional_solver(system, until, dt, solver=None):
    """Return the trajectory of a system with a fixed seed, with its tuned solver unless one is given."""
    system = system if solver is None else system.set_params(solver=solver)
    if 'random_state' in system.get_params(deep=False) and system.get_params(deep=False)['random_state'] is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_frames(until, dt))


def _tcr_rates(y):
    """Return the rates of the gene therapy system with the book's constants."""
    E, A = y
    return [1 + 0.05 * A - 0.03 * E + 0.1245 * E / (E + 1e-3), 0.18 * A * (1 - 1e-9 * A) - E * A / (A + 1e5)]


run = _run_optional_solver(TCRGeneTherapySystem(), until=1500.0, dt=5.0)
E, A = run.get_values('site.E'), run.get_values('site.A')
equilibrium = fsolve(_tcr_rates, [E[-1], A[-1]], xtol=1e-12)
assert np.allclose([E[-1], A[-1]], equilibrium, rtol=1e-2)
assert A.max() < 1e-3 / 1e-9
assert np.any(np.diff(np.sign(np.diff(A))) != 0)
