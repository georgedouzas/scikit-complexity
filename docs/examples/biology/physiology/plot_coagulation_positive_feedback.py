"""
# Coagulation positive feedback

An injury of one time unit starts the coagulation cascade. Thrombin activates its own production, so the small
trigger is amplified into a burst of thrombin, which lays down a clot of fibrin. Thrombin also activates protein C,
which ends the burst, and the fibrin activates plasmin, which dissolves the clot. The view shows the sharp burst of
thrombin, the larger clot of fibrin that follows it and dissolves, and the slow decay of protein C and plasmin.
"""

# %%
# The example builds `CoagulationPositiveFeedbackSystem` with an injury of rate 1 from time 1 to time 2 and the feedback
# `ka = 3`, above the bistability threshold 2. The observer saves every second frame of the run of 40 time units with
# the default blueprint, whose primary view is the time series of thrombin `T`, protein C `C`, fibrin `F`, and plasmin
# `P`.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill, pulse
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class CoagulationElement(Element):
    """Coagulation cascade, thrombin amplified by positive feedback.

    Protein C switches it off, and fibrinolysis clears the clot.

    An injury of height `injury` from `injury_time` for `duration` activates thrombin, which activates more of itself
    through the feedback of the cascade, `dT/dt = j(t) + ka T^2 / (k_half^2 + T^2) - (d_t + k_c C) T`. Thrombin
    activates the inhibitor protein C, `dC/dt = s_c T - d_c C`, and converts fibrinogen to fibrin,
    `dF/dt = s_f T - k_p P F`. Fibrin activates plasmin, `dP/dt = s_p F - d_p P`, which dissolves the fibrin.

    The element holds the states and has no laws of its own. The interactions of `CoagulationPositiveFeedbackSystem`
    hold the constants.

    Args:
        label:
            The label of the blood.

        T:
            The initial thrombin.

        C:
            The initial activated protein C.

        F:
            The initial fibrin.

        P:
            The initial plasmin.
    """

    def __init__(
        self,
        label: str,
        *,
        T: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        F: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        P: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.T = T
        self.C = C
        self.F = F
        self.P = P


class CoagulationPositiveFeedbackSystem(BaseSystem):
    """The coagulation cascade, an all-or-nothing burst of thrombin.

    Protein C and fibrinolysis bound the burst.

    Thrombin activates its own production through the factors of the cascade, a positive feedback that amplifies an
    injury above a threshold into a burst of thrombin and a clot of fibrin, while a weaker injury fades. With the
    default rates, the burst needs a thrombin of `(ka - sqrt(ka^2 - 4)) / 2`, the unstable state of the feedback.
    Thrombin also activates protein C, which switches the burst off, and the fibrin activates plasmin, which dissolves
    the clot, so the clot stays at the site and in time. The positive feedback, the off switch, and the fibrinolysis
    follow Konieczny et al. The system has the thrombin `blood.T`, the protein C `blood.C`, the fibrin `blood.F`, and
    the plasmin `blood.P`.

    Args:
        injury:
            The rate of thrombin activation by the injury.

        injury_time:
            The start of the injury.

        duration:
            The duration of the injury.

        ka:
            The maximal rate of the positive feedback, which is bistable above 2.

        k_half:
            The thrombin at which the feedback is half its maximum.

        d_t:
            The inactivation rate of thrombin by antithrombin.

        k_c:
            The inactivation of thrombin per unit of protein C.

        s_c:
            The activation of protein C per unit of thrombin.

        d_c:
            The inactivation rate of protein C.

        s_f:
            The production of fibrin per unit of thrombin.

        k_p:
            The lysis of fibrin per unit of plasmin.

        s_p:
            The activation of plasmin per unit of fibrin.

        d_p:
            The inactivation rate of plasmin.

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
        - Konieczny et al. 2023
    """

    _topics = ('coagulation', 'positive feedback', 'threshold', 'excitable', 'fibrinolysis', 'ode')

    def __init__(
        self,
        *,
        injury: float = 1.0,
        injury_time: float = 1.0,
        duration: float = 1.0,
        ka: float = 3.0,
        k_half: Annotated[float, RealSet.open(0, oo)] = 1.0,
        d_t: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k_c: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        s_c: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        d_c: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        s_f: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k_p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        s_p: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        d_p: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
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
        self.injury = injury
        self.injury_time = injury_time
        self.duration = duration
        self.ka = ka
        self.k_half = k_half
        self.d_t = d_t
        self.k_c = k_c
        self.s_c = s_c
        self.d_c = d_c
        self.s_f = s_f
        self.k_p = k_p
        self.s_p = s_p
        self.d_p = d_p

    def _build_system(self) -> System:
        """Return the system of the coagulation cascade."""
        blood = CoagulationElement('blood')
        interactions = [
            Interaction(
                'trigger',
                constants={'injury': self.injury, 'injury_time': self.injury_time, 'duration': self.duration},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('blood.T'),
                        rate=s.get_value('injury')
                        * pulse(s.get_value('time'), s.get_value('injury_time'), s.get_value('duration')),
                    ),
                ],
            ),
            ReactionInteraction(
                'thrombin_feedback',
                target='blood',
                products={'T': 1},
                constants={'ka': self.ka, 'k_half': self.k_half},
                propensity=lambda s: s.get_value('ka') * hill(s.get_value('blood.T'), s.get_value('k_half'), 2),
            ),
            ReactionInteraction(
                'thrombin_decay',
                target='blood',
                reactants={'T': 1},
                k=self.d_t,
            ),
            ReactionInteraction(
                'thrombin_inhibition',
                target='blood',
                reactants={'T': 1},
                modifiers={'C': 1},
                constants={'k_c': self.k_c},
                propensity=lambda s: s.get_value('k_c') * s.get_value('blood.C') * s.get_value('blood.T'),
            ),
            ReactionInteraction(
                'inhibitor_production',
                target='blood',
                products={'C': 1},
                modifiers={'T': 1},
                k=self.s_c,
            ),
            ReactionInteraction(
                'inhibitor_decay',
                target='blood',
                reactants={'C': 1},
                k=self.d_c,
            ),
            ReactionInteraction(
                'fibrin_production',
                target='blood',
                products={'F': 1},
                modifiers={'T': 1},
                k=self.s_f,
            ),
            ReactionInteraction(
                'fibrinolysis',
                target='blood',
                reactants={'F': 1},
                modifiers={'P': 1},
                constants={'k_p': self.k_p},
                propensity=lambda s: s.get_value('k_p') * s.get_value('blood.P') * s.get_value('blood.F'),
            ),
            ReactionInteraction(
                'plasmin_production',
                target='blood',
                products={'P': 1},
                modifiers={'F': 1},
                k=self.s_p,
            ),
            ReactionInteraction(
                'plasmin_decay',
                target='blood',
                reactants={'P': 1},
                k=self.d_p,
            ),
        ]
        return System(self.label, components=[blood, *interactions])


SYSTEM = 'coagulation_positive_feedback'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = CoagulationPositiveFeedbackSystem().prepare().simulate(observers=[observer], horizon=np.arange(401) * 0.1)

# %%
# All or nothing
# --------------
# The feedback `ka T^2 / (1 + T^2) - T` has an unstable state at `T = (3 - sqrt(5)) / 2 = 0.38` for `ka = 3`. An
# injury that lifts thrombin past it should set off a full burst, while a weaker one should fade, so the peak of
# thrombin should jump at a threshold of injury and then hardly grow. Every burst should leave a clot that plasmin
# dissolves.

injuries = np.linspace(0.05, 2.0, 40)
peaks, clots = [], []
for injury in injuries:
    trajectory = CoagulationPositiveFeedbackSystem(injury=injury).prepare().simulate(horizon=np.arange(1201) * 0.1)
    peaks.append(trajectory.get_values('blood.T').max())
    clots.append(trajectory.get_values('blood.F').max())
fig, (response, clot) = plt.subplots(1, 2, figsize=(10, 4))
response.plot(injuries, peaks, 'o-', markersize=3)
response.axhline((3 - np.sqrt(5)) / 2, color='black', linestyle=':', label='unstable state of the feedback')
response.set_xlabel('injury rate')
response.set_ylabel('peak thrombin')
response.set_title('The burst of thrombin is all or nothing')
response.legend()
clot.plot(trajectory.times, trajectory.get_values('blood.F'), label='fibrin')
clot.plot(trajectory.times, trajectory.get_values('blood.P'), label='plasmin')
clot.set_xlabel('time')
clot.set_ylabel('level')
clot.set_title('Fibrinolysis dissolves the clot')
clot.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the cascade is all or nothing: a weak injury fades, a
# stronger one bursts to a similar peak, and fibrinolysis dissolves the clot.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(CoagulationPositiveFeedbackSystem())

check_peaks, check_clots = {}, {}
for check_injury in (0.3, 0.7, 1.0):
    run = CoagulationPositiveFeedbackSystem(injury=check_injury).prepare().simulate(horizon=_frames(120, 0.1))
    check_peaks[check_injury], check_clots[check_injury] = run.get_values('blood.T').max(), run.get_values('blood.F')
threshold = (3 - math.sqrt(5)) / 2
assert check_peaks[0.3] < threshold < check_peaks[0.7]
assert check_peaks[1.0] < 1.2 * check_peaks[0.7]
assert check_clots[1.0][-1] < 0.01 * check_clots[1.0].max()
