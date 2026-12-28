"""
# Chemotherapy and oncolytic virotherapy

The uninfected tumour cells grow while the drug holds at its infusion balance, until the virus takes off and the
infected cells rise behind it.
"""

# %%
# The example builds `ChemovirotherapySystem` with the initial conditions of Malinzi: one unit of uninfected cells, a
# million cells, a tenth of a unit of virus, and a constant drug infusion. One unit of time is two days. The observer
# saves every frame with the default blueprint, whose primary view is the time series of the cells, the virus, and the
# drug.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParamError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

INFUSIONS = ('constant', 'exponential', 'periodic')


class ChemovirotherapyTumourElement(Element):
    """Uninfected and infected tumour cells, an oncolytic virus, and a drug.

    The drug is chemotherapeutic.

    The uninfected cells `AU` grow logistically, the virus `V` infects them, and infected cells `AV` burst at the rate
    `a2`, releasing `beta_v` virions each. The drug `U` kills both kinds of cells and is infused at the rate `u1`,
    constantly, as `u1 exp(-d_u t)`, or as `u1 sin(d_u t)^2`. One unit of cells is a million cells, and one unit of time
    is two days.

    The element holds the states and has no laws of its own. The interactions of `ChemovirotherapySystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        AU:
            The initial number of uninfected cells.

        AV:
            The initial number of infected cells.

        V:
            The initial number of virions.

        U:
            The initial amount of drug.
    """

    def __init__(
        self,
        label: str,
        *,
        AU: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        AV: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.AU = AU
        self.AV = AV
        self.V = V
        self.U = U


class ChemovirotherapySystem(BaseSystem):
    """Uninfected and infected tumour cells, an oncolytic virus, and a drug.

    The drug is chemotherapeutic.

    The virus infects the growing tumour, and the drug kills both uninfected and infected cells. Over the default run of
    64 days, before the virus bursts through the tumour, the combination leaves the smallest tumour. Later the virus
    alone clears the tumour slightly faster, because the drug also kills the infected cells that make the virus. The
    infusion rate is a choice, since the book gives none. One unit of cells is a million cells, and one unit of time is
    two days. The system has the cells `tumour.AU` and `tumour.AV`, the virus `tumour.V`, and the drug `tumour.U`.

    Args:
        AU:
            The initial number of uninfected cells.

        V:
            The initial number of virions, 0 for chemotherapy alone.

        U:
            The initial amount of drug.

        u1:
            The infusion rate of the drug, 0 for virotherapy alone.

        infusion:
            The form of the infusion, `'constant'`, `'exponential'`, or `'periodic'`.

        r1:
            The growth rate of uninfected cells.

        b:
            The reciprocal carrying capacity.

        alpha:
            The infection rate.

        a1:
            The drug kill rate of uninfected cells.

        a2:
            The rate at which the virus kills infected cells.

        a3:
            The drug kill rate of infected cells.

        beta_v:
            The burst size.

        d1:
            The decay rate of the virus.

        d_u:
            The decay rate of the drug.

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
        - Malinzi 2019
    """

    _topics = ('chemotherapy', 'virotherapy', 'combination therapy', 'oncolytic virus', 'ode')

    def __init__(
        self,
        *,
        AU: float = 1.0,
        V: float = 0.1,
        U: float = 0.1,
        u1: float = 10.0,
        infusion: str = 'constant',
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.206,
        b: Annotated[float, RealSet.open(0, oo)] = 1e-06,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5115,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.006,
        beta_v: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d_u: Annotated[float, RealSet.open(0, oo)] = 4.16,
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
        self.AU = AU
        self.V = V
        self.U = U
        self.u1 = u1
        self.infusion = infusion
        self.r1 = r1
        self.b = b
        self.alpha = alpha
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.beta_v = beta_v
        self.d1 = d1
        self.d_u = d_u

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.infusion not in INFUSIONS:
            error_msg = (
                f'ChemovirotherapySystem {self.label!r}: the infusion must be one of {INFUSIONS}, got '
                f'{self.infusion!r}.'
            )
            raise ParamError(error_msg)

    @staticmethod
    def _get_infusion_shape(d_u: Expression, t: Expression, infusion: str) -> Expression:
        """Return the shape in time of an infusion, at the clearance rate `d_u` of the drug.

        The infusion is constant, exponentially decaying, or periodic.
        """
        shapes = {'constant': 1, 'exponential': exp(-d_u * t), 'periodic': sin(d_u * t) ** 2}
        shape: Expression = shapes[infusion]
        return shape

    def _build_system(self) -> System:
        """Return the system of tumour cells, an oncolytic virus, and a drug.

        The tumour cells are uninfected and infected, and the drug is chemotherapeutic.
        """
        tumour = ChemovirotherapyTumourElement('tumour', AU=self.AU, V=self.V, U=self.U)
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'tumour'},
                constants={'r1': self.r1, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AU'),
                        rate=s.get_value('r1')
                        * s.get_value('tumour.AU')
                        * (1 - s.get_value('b') * (s.get_value('tumour.AU') + s.get_value('tumour.AV'))),
                    ),
                ],
            ),
            ReactionInteraction(
                'infection',
                target='tumour',
                reactants={'AU': 1, 'V': 1},
                products={'AV': 1},
                constants={'alpha': self.alpha},
                propensity=lambda s: s.alpha * s.target.AU * s.target.V,
            ),
            ReactionInteraction(
                'drug_kill',
                target='tumour',
                reactants={'AU': 1},
                modifiers={'U': 1},
                constants={'a1': self.a1},
                propensity=lambda s: s.a1 * s.target.AU * s.target.U,
            ),
            ReactionInteraction(
                'lysis',
                target='tumour',
                reactants={'AV': 1},
                k=self.a2,
            ),
            ReactionInteraction(
                'infected_drug_kill',
                target='tumour',
                reactants={'AV': 1},
                modifiers={'U': 1},
                constants={'a3': self.a3},
                propensity=lambda s: s.a3 * s.target.AV * s.target.U,
            ),
            Interaction(
                'burst',
                roles={'target': 'tumour'},
                constants={'beta_v': self.beta_v},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.V'),
                        rate=s.get_value('beta_v') * s.get_value('lysis').k * s.get_value('tumour.AV'),
                    ),
                ],
            ),
            ReactionInteraction(
                'virus_clearance',
                target='tumour',
                reactants={'V': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'drug_clearance',
                target='tumour',
                reactants={'U': 1},
                k=self.d_u,
            ),
            Interaction(
                'infusion',
                roles={'target': 'tumour'},
                constants={'u1': self.u1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.U'),
                        rate=s.get_value('u1')
                        * self._get_infusion_shape(s.get_value('drug_clearance').k, s.get_value('time'), self.infusion),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'chemovirotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ChemovirotherapySystem().prepare().simulate(horizon=np.arange(161) * 0.2, observers=[observer])

# %%
# Each therapy alone and both together
# ------------------------------------
# The same tumour is run with the drug alone, with the virus alone, and with both. Up to the end of the run, before the
# virus bursts through the tumour, the combination should leave the smallest tumour, about a tenth below either therapy
# alone.

arms = {
    'chemotherapy alone': ChemovirotherapySystem(V=0.0).prepare().system_,
    'virus alone': ChemovirotherapySystem(u1=0.0).prepare().system_,
}
fig, (curves, bars) = plt.subplots(1, 2, figsize=(10, 4))
finals = {}
for name, arm in arms.items():
    trajectory = arm.prepare().simulate(horizon=np.arange(161) * 0.2)
    total = trajectory.get_values('tumour.AU') + trajectory.get_values('tumour.AV')
    curves.semilogy(2 * trajectory.times, total, label=name)
    finals[name] = total[-1]
combined = trajectory
total = combined.get_values('tumour.AU') + combined.get_values('tumour.AV')
curves.semilogy(2 * combined.times, total, label='combination', color='black')
finals['combination'] = total[-1]
curves.set_xlabel('time (days)')
curves.set_ylabel('tumour cells (millions)')
curves.set_title('The tumour under each therapy')
curves.legend()
bars.bar(list(finals), list(finals.values()), color=['tab:blue', 'tab:orange', 'black'])
bars.set_ylabel('tumour cells at day 64 (millions)')
bars.set_title('The combination leaves the smallest tumour')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The combination of drug and virus leaves the smallest tumour, and a constant infusion drives the drug to its balance
# in closed form.

PRECISE = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)


def _run(system, until, dt, solver=None):
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return system.prepare().simulate(np.arange(round(until / dt) + 1) * dt)


check_system(ChemovirotherapySystem())
tumours = {}
for therapy, settings in {'chemotherapy': {'V': 0.0}, 'virus': {'u1': 0.0}, 'both': {}}.items():
    run = _run(ChemovirotherapySystem(**settings), until=32.0, dt=0.1)
    tumours[therapy] = run.get_values('tumour.AU')[-1] + run.get_values('tumour.AV')[-1]
assert tumours['both'] < 0.95 * min(tumours['chemotherapy'], tumours['virus'])

drug = _run(ChemovirotherapySystem(V=0.0, U=0.1, u1=10.0), until=5.0, dt=0.1, solver=PRECISE)
exact = 10.0 / 4.16 + (0.1 - 10.0 / 4.16) * np.exp(-4.16 * drug.times)
assert np.allclose(drug.get_values('tumour.U'), exact, rtol=1e-5)
