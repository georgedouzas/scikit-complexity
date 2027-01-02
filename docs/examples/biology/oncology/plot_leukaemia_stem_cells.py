"""
# Leukaemic and normal stem cells

A single leukaemic stem cell, which renews a little faster, grows in the niche and drives the normal stem cells and
their progeny out of it.
"""

# %%
# The example builds `LeukaemiaStemCellsSystem` with a niche of 100 normal stem cells and one leukaemic stem cell, and
# runs for 500 time units. The observer saves every second frame with the default blueprint, whose primary view is the
# time series of the five populations.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class LeukaemiaStemCellsElement(Element):
    """Normal and leukaemic stem cells that share a niche.

    Their progeny feeds back on them.

    Stem cells renew symmetrically at the rate `r e^-psi1` and differentiate symmetrically at the rate
    `m e^-psi1 e^-psi3`, where `psi1 = beta1 (NS + AS)` counts the stem cells in the niche and
    `psi2 = beta2 (NPr + ND + AD)` and `psi3 = beta3 (NPr + ND + AD)` count their progeny. Asymmetric division at
    the rate `r e^-psi1 e^-psi2` and symmetric differentiation feed the progenitors and the leukaemic cells.

    The element holds the states and has no laws of its own. The interactions of `LeukaemiaStemCellsSystem` hold the
    constants.

    Args:
        label:
            The label of the niche.

        NS:
            The initial normal stem cells.

        NPr:
            The initial normal progenitors.

        ND:
            The initial normal differentiated cells.

        AS:
            The initial leukaemic stem cells.

        AD:
            The initial differentiated leukaemic cells.
    """

    def __init__(
        self,
        label: str,
        *,
        NS: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        NPr: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        ND: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        AS: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.NS = NS
        self.NPr = NPr
        self.ND = ND
        self.AS = AS
        self.AD = AD


class LeukaemiaStemCellsSystem(BaseSystem):
    """Normal and leukaemic stem cells that compete for one niche.

    They compete through the feedback of their progeny.

    Both kinds of stem cells renew at the rate `r e^-psi1 - m e^-psi1 e^-psi3`, where `psi1` counts the stem cells in
    the niche and `psi3` their progeny, so the kind with the larger net renewal excludes the other. With the defaults
    the leukaemic stem cells win and take over, and with `r4 = 0.5` the leukaemia is controlled. The book gives ranges
    for the rates, and the defaults are values in them with the feedback gains `0.01` of the book. The book gives no
    initial cells, so a niche of 100 normal stem cells receives one leukaemic stem cell. The system has the normal cells
    `niche.NS`, `niche.NPr`, and `niche.ND` and the leukaemic cells `niche.AS` and `niche.AD`.

    Args:
        NS:
            The initial normal stem cells.

        AS:
            The initial leukaemic stem cells.

        r1:
            The symmetric renewal rate of normal stem cells.

        m1:
            The symmetric differentiation rate of normal stem cells.

        d1:
            The death rate of normal stem cells.

        r4:
            The symmetric renewal rate of leukaemic stem cells.

        m3:
            The symmetric differentiation rate of leukaemic stem cells.

        d4:
            The death rate of leukaemic stem cells.

        r2:
            The asymmetric division rate of normal stem cells.

        r3:
            The proliferation rate of progenitors.

        d2:
            The rate at which progenitors leave their compartment.

        m2:
            The fraction of leaving progenitors that become differentiated cells.

        d3:
            The death rate of differentiated cells.

        r5:
            The asymmetric division rate of leukaemic stem cells.

        d5:
            The death rate of differentiated leukaemic cells.

        beta1:
            The feedback gain of the stem cells.

        beta2:
            The feedback gain of the progeny on asymmetric division.

        beta3:
            The feedback gain of the progeny on differentiation.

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
        - MacLean, Lo Celso, and Stumpf 2013
    """

    _topics = ('leukaemia', 'stem cells', 'ode', 'feedback', 'competition')

    def __init__(
        self,
        *,
        NS: float = 100.0,
        AS: float = 1.0,
        r1: float = 0.6,
        m1: float = 0.2,
        d1: float = 0.1,
        r4: float = 0.7,
        m3: float = 0.2,
        d4: float = 0.1,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        r5: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        d5: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        beta1: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        beta2: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        beta3: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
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
        self.NS = NS
        self.AS = AS
        self.r1 = r1
        self.m1 = m1
        self.d1 = d1
        self.r4 = r4
        self.m3 = m3
        self.d4 = d4
        self.r2 = r2
        self.r3 = r3
        self.d2 = d2
        self.m2 = m2
        self.d3 = d3
        self.r5 = r5
        self.d5 = d5
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3

    def _build_system(self) -> System:
        """Return the system of normal and leukaemic stem cells."""
        niche = LeukaemiaStemCellsElement(
            'niche',
            NS=self.NS,
            AS=self.AS,
        )
        interactions = [
            Interaction(
                'normal_renewal',
                constants={'r1': self.r1, 'beta1': self.beta1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('niche.NS'),
                        rate=s.get_value('r1')
                        * s.get_value('niche.NS')
                        * exp(-s.get_value('beta1') * (s.get_value('niche.NS') + s.get_value('niche.AS'))),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_differentiation',
                target='niche',
                reactants={'NS': 1},
                products={'NPr': 2},
                constants={'m1': self.m1, 'beta3': self.beta3},
                propensity=lambda s: s.get_value('m1')
                * exp(
                    -s.get_value('beta3')
                    * (s.get_value('niche.NPr') + s.get_value('niche.ND') + s.get_value('niche.AD')),
                )
                * s.get_value('niche.NS')
                * exp(-s.get_value('normal_renewal.beta1') * (s.get_value('niche.NS') + s.get_value('niche.AS'))),
            ),
            ReactionInteraction(
                'normal_death',
                target='niche',
                reactants={'NS': 1},
                k=self.d1,
            ),
            Interaction(
                'normal_division',
                constants={'r2': self.r2, 'beta2': self.beta2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('niche.NPr'),
                        rate=s.get_value('r2')
                        * exp(
                            -s.get_value('beta2')
                            * (s.get_value('niche.NPr') + s.get_value('niche.ND') + s.get_value('niche.AD')),
                        )
                        * s.get_value('niche.NS')
                        * exp(
                            -s.get_value('normal_renewal.beta1') * (s.get_value('niche.NS') + s.get_value('niche.AS')),
                        ),
                    ),
                ],
            ),
            Interaction(
                'progenitor_growth',
                constants={'r3': self.r3},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('niche.NPr'), rate=s.get_value('r3') * s.get_value('niche.NPr')),
                ],
            ),
            Interaction(
                'progenitor_loss',
                constants={'d2': self.d2},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('niche.NPr'), rate=-s.get_value('d2') * s.get_value('niche.NPr')),
                ],
            ),
            Interaction(
                'maturation',
                constants={'m2': self.m2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('niche.ND'),
                        rate=s.get_value('m2') * s.get_value('progenitor_loss.d2') * s.get_value('niche.NPr'),
                    ),
                ],
            ),
            ReactionInteraction(
                'differentiated_death',
                target='niche',
                reactants={'ND': 1},
                k=self.d3,
            ),
            Interaction(
                'leukaemic_renewal',
                constants={'r4': self.r4},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('niche.AS'),
                        rate=s.get_value('r4')
                        * s.get_value('niche.AS')
                        * exp(
                            -s.get_value('normal_renewal.beta1') * (s.get_value('niche.NS') + s.get_value('niche.AS')),
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_differentiation',
                target='niche',
                reactants={'AS': 1},
                products={'AD': 2},
                constants={'m3': self.m3},
                propensity=lambda s: s.get_value('m3')
                * exp(
                    -s.get_value('normal_differentiation.beta3')
                    * (s.get_value('niche.NPr') + s.get_value('niche.ND') + s.get_value('niche.AD')),
                )
                * s.get_value('niche.AS')
                * exp(-s.get_value('normal_renewal.beta1') * (s.get_value('niche.NS') + s.get_value('niche.AS'))),
            ),
            ReactionInteraction(
                'leukaemic_death',
                target='niche',
                reactants={'AS': 1},
                k=self.d4,
            ),
            Interaction(
                'leukaemic_division',
                constants={'r5': self.r5},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('niche.AD'),
                        rate=s.get_value('r5')
                        * exp(
                            -s.get_value('normal_division.beta2')
                            * (s.get_value('niche.NPr') + s.get_value('niche.ND') + s.get_value('niche.AD')),
                        )
                        * s.get_value('niche.AS')
                        * exp(
                            -s.get_value('normal_renewal.beta1') * (s.get_value('niche.NS') + s.get_value('niche.AS')),
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_progeny_death',
                target='niche',
                reactants={'AD': 1},
                k=self.d5,
            ),
        ]
        return System(self.label, components=[niche, *interactions])


SYSTEM = 'leukaemia_stem_cells'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = LeukaemiaStemCellsSystem().prepare().simulate(horizon=np.arange(501), observers=[observer])

# %%
# Competitive exclusion in the niche
# ----------------------------------
# Both kinds of stem cells share the feedback of the niche, so the kind with the larger net renewal excludes the
# other. As the renewal rate `r4` of the leukaemic stem cells crosses the normal rate, the final leukaemic share of the
# niche should switch from zero to one.

fig, (series, switch) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('niche.NS'), label='normal stem cells')
series.plot(trajectory.times, trajectory.get_values('niche.AS'), label='leukaemic stem cells')
series.set_xlabel('time')
series.set_ylabel('cells')
series.set_title('The leukaemic stem cells take over')
series.legend()
renewals = [0.45, 0.5, 0.55, 0.58, 0.6, 0.62, 0.65, 0.7, 0.8]
shares = []
for r4 in renewals:
    run = LeukaemiaStemCellsSystem(r4=r4).prepare().simulate(horizon=3000)
    shares.append(run.get_values('niche.AS')[-1] / (run.get_values('niche.AS')[-1] + run.get_values('niche.NS')[-1]))
switch.plot(renewals, shares, 'o-')
switch.axvline(0.6, color='grey', linestyle=':', label='normal renewal r1')
switch.set_xlabel('leukaemic renewal rate r4')
switch.set_ylabel('final leukaemic share of the niche')
switch.set_title('The fitter stem cells exclude the others')
switch.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the stem cells with the larger net renewal exclude the
# others from the niche.

check_system(LeukaemiaStemCellsSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_optional_solver(system, until, dt, solver=None):
    """Return the trajectory of a system with a fixed seed, with its tuned solver unless one is given."""
    system = system if solver is None else system.set_params(solver=solver)
    if 'random_state' in system.get_params(deep=False) and system.get_params(deep=False)['random_state'] is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_frames(until, dt))


controlled = _run_optional_solver(LeukaemiaStemCellsSystem(r4=0.5), until=500.0, dt=5.0)
healthy = _run_optional_solver(LeukaemiaStemCellsSystem(AS=0.0), until=500.0, dt=5.0)
assert controlled.get_values('niche.AS')[-1] < 1e-3
assert abs(controlled.get_values('niche.NS')[-1] / healthy.get_values('niche.NS')[-1] - 1) < 1e-3
leukaemic = _run_optional_solver(LeukaemiaStemCellsSystem(), until=500.0, dt=5.0)
assert leukaemic.get_values('niche.NS')[-1] < 0.02 * leukaemic.get_values('niche.AS')[-1]
