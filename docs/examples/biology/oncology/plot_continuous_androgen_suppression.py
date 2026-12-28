"""
# Prostate cancer under continuous androgen suppression

The suppression lowers the serum androgen, and the androgen-dependent cancer cells first grow and then decline, while
the androgen-independent cells grow throughout and cause the relapse.
"""

# %%
# The example builds `ContinuousAndrogenSuppressionSystem`: ten dependent cells and 0.14 independent cells under a
# suppression of efficacy 0.9. The observer saves every frame with the default blueprint, whose primary view is the time
# series of the cells and the androgen.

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
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class AndrogenSuppressionElement(Element):
    """Androgen-dependent and androgen-independent prostate cancer cells.

    The cells are under continuous androgen suppression.

    The dependent cells follow `dAD/dt = r1 U (1 - b (AD + c1 AI)) AD - (d1 + m1)(1 - U / U0) AD`, the independent
    cells `dAI/dt = r2 (1 - b (AI + c2 AD)) AI + m1 (1 - U / U0) AD`, and the serum androgen
    `du/dt = -du (U - U0) - U0 du a`, which the drug efficacy `a` lowers to `U0 (1 - a)`.

    The element holds the states and has no laws of its own. The interactions of `ContinuousAndrogenSuppressionSystem`
    hold the constants.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial number of androgen-dependent cells.

        AI:
            The initial number of androgen-independent cells.

        U:
            The initial serum androgen concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.14,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AI = AI
        self.U = U


class ContinuousAndrogenSuppressionSystem(BaseSystem):
    """Prostate cancer under continuous androgen suppression.

    Androgen-independent cells survive the suppression.

    The suppression lowers the serum androgen from `U0` to `U0 (1 - a)` at the rate `du`. The androgen-dependent cells
    grow in proportion to the androgen and die and turn independent in proportion to the deprivation `1 - U / U0`, so
    they decline once the suppression is deep enough, while the independent cells grow regardless and cause the relapse.
    Cells are counted, androgen is in ng/mL, and time is in days. The book's efficacy lies between 0.6 and 0.9, and only
    the upper end makes the dependent cells decline. The system has the cells `tumour.AD` and `tumour.AI` and the
    androgen `tumour.U`.

    Args:
        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        U:
            The initial serum androgen.

        r1:
            The growth rate of the dependent cells per unit of androgen.

        r2:
            The growth rate of the independent cells.

        b:
            The reciprocal carrying capacity.

        c1:
            The competition of the independent cells on the dependent ones.

        c2:
            The competition of the dependent cells on the independent ones.

        d1:
            The death rate of the dependent cells under androgen deprivation.

        m1:
            The rate at which androgen deprivation turns dependent cells independent.

        U0:
            The normal androgen concentration.

        du:
            The elimination rate of the androgen.

        a:
            The efficacy of the suppression.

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
        - Zazoua and Wang 2019
    """

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'androgen')

    def __init__(
        self,
        *,
        AD: float = 10.0,
        AI: float = 0.14,
        U: float = 20.0,
        r1: float = 0.025,
        r2: float = 0.006,
        b: float = 9.1e-11,
        c1: float = 0.9,
        c2: float = 0.8,
        d1: float = 0.064,
        m1: float = 5e-05,
        U0: float = 20.0,
        du: float = 0.08,
        a: float = 0.9,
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
        self.AD = AD
        self.AI = AI
        self.U = U
        self.r1 = r1
        self.r2 = r2
        self.b = b
        self.c1 = c1
        self.c2 = c2
        self.d1 = d1
        self.m1 = m1
        self.U0 = U0
        self.du = du
        self.a = a

    def _build_system(self) -> System:
        """Return the system of prostate cancer under continuous androgen suppression."""
        tumour = AndrogenSuppressionElement(
            'tumour',
            AD=self.AD,
            AI=self.AI,
            U=self.U,
        )
        interactions = [
            Interaction(
                'dependent_growth',
                roles={'target': 'tumour'},
                constants={'r1': self.r1, 'b': self.b, 'c1': self.c1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AD'),
                        rate=s.get_value('r1')
                        * s.get_value('tumour.U')
                        * (
                            1
                            - s.get_value('b')
                            * (s.get_value('tumour.AD') + s.get_value('c1') * s.get_value('tumour.AI'))
                        )
                        * s.get_value('tumour.AD'),
                    ),
                ],
            ),
            ReactionInteraction(
                'deprivation_death',
                target='tumour',
                reactants={'AD': 1},
                constants={'d1': self.d1},
                propensity=lambda s: s.d1 * (1 - s.target.U / s.androgen_production.U0) * s.target.AD,
            ),
            ReactionInteraction(
                'mutation',
                target='tumour',
                reactants={'AD': 1},
                products={'AI': 1},
                constants={'m1': self.m1},
                propensity=lambda s: s.m1 * (1 - s.target.U / s.androgen_production.U0) * s.target.AD,
            ),
            Interaction(
                'independent_growth',
                roles={'target': 'tumour'},
                constants={'r2': self.r2, 'c2': self.c2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AI'),
                        rate=s.get_value('r2')
                        * (
                            1
                            - s.get_value('dependent_growth').b
                            * (s.get_value('tumour.AI') + s.get_value('c2') * s.get_value('tumour.AD'))
                        )
                        * s.get_value('tumour.AI'),
                    ),
                ],
            ),
            Interaction(
                'androgen_production',
                roles={'target': 'tumour'},
                constants={'du': self.du, 'U0': self.U0},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.U'),
                        rate=-s.get_value('du') * (s.get_value('tumour.U') - s.get_value('U0')),
                    ),
                ],
            ),
            Interaction(
                'suppression',
                roles={'target': 'tumour'},
                constants={'a': self.a},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.U'),
                        rate=-s.get_value('androgen_production').U0
                        * s.get_value('androgen_production').du
                        * s.get_value('a'),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'continuous_androgen_suppression'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ContinuousAndrogenSuppressionSystem().prepare().simulate(observers=[observer], horizon=np.arange(181) * 5)

# %%
# Androgen and relapse
# --------------------
# The serum androgen follows `U(t) = U0 (1 - a) + U0 a exp(-du t)` and settles at 2 ng/mL. The dependent cells grow
# while the androgen is still high and decline once it is low, and the independent cells overtake them.

times = trajectory.times
fig, (androgen, cells) = plt.subplots(1, 2, figsize=(10, 4))
androgen.plot(times, trajectory.get_values('tumour.U'), label='simulated')
androgen.plot(times, 20.0 * 0.1 + 20.0 * 0.9 * np.exp(-0.08 * times), '--', color='black', label='closed form')
androgen.set_xlabel('time (days)')
androgen.set_ylabel('serum androgen (ng/mL)')
androgen.set_title('The suppression lowers the androgen')
androgen.legend()
cells.semilogy(times, trajectory.get_values('tumour.AD'), label='androgen-dependent')
cells.semilogy(times, trajectory.get_values('tumour.AI'), label='androgen-independent')
cells.set_xlabel('time (days)')
cells.set_ylabel('cells')
cells.set_title('Independent cells take over')
cells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The androgen falls to `U0 (1 - a)` in closed form, and the independent cells replace the dependent ones.

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=solver, random_state=0).prepare().simulate(horizon)


check_system(ContinuousAndrogenSuppressionSystem())
run = _run_seeded(ContinuousAndrogenSuppressionSystem(), until=1500.0, dt=5.0)
times = run.times
exact = 20.0 * (1 - 0.9) + 20.0 * 0.9 * np.exp(-0.08 * times)
assert np.allclose(run.get_values('tumour.U'), exact, rtol=1e-6)
dependent, independent = run.get_values('tumour.AD'), run.get_values('tumour.AI')
assert np.all(np.diff(dependent[times >= 100.0]) < 0)
assert independent[-1] > 1e3 * dependent[-1]
