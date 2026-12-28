"""
# Delayed metastasis

The primary tumour outcompetes the normal cells within a day, and the tumour cells that migrate after a delay of one
day seed a secondary tumour that does the same at the second site.
"""

# %%
# The example builds `DelayedMetastasisSystem`, untreated, from 165 tumour cells at the primary site and none at the
# secondary site. The observer saves every frame with the default blueprint, whose primary view is the time series of
# the cells at both sites.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import MichaelisMentenInteraction
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class MetastasisChemotherapyElement(Element):
    """Normal and tumour cells at a primary and a secondary site.

    Each site has its drug, and the migration between them is delayed.

    At each site the normal and tumour cells grow logistically, compete, and a drug kills them with a saturating
    response, `a N U / (bc + N)`. The drug at a site follows `dU/dt = u - (k + g1 N / (bc + N) + g2 A / (bc + A)) U`.
    Tumour cells leave the primary site at the rate `delta`, and a fraction `epsilon` of them reaches the secondary site
    after the delay `tau`, `dAs/dt = ... + epsilon delta Ap(t - tau)`. Before the start the primary tumour keeps its
    initial value.

    The element holds the states and has no laws of its own. The interactions of `DelayedMetastasisSystem` hold the
    constants.

    Args:
        label:
            The label of the patient.

        Np:
            The initial normal cells at the primary site.

        Ap:
            The initial tumour cells at the primary site.

        Up:
            The initial drug concentration at the primary site.

        Ns:
            The initial normal cells at the secondary site.

        As:
            The initial tumour cells at the secondary site.

        Us:
            The initial drug concentration at the secondary site.
    """

    def __init__(
        self,
        label: str,
        *,
        Np: Annotated[float, RealSet.closed_open(0, oo)] = 1460.0,
        Ap: Annotated[float, RealSet.closed_open(0, oo)] = 165.0,
        Up: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Ns: Annotated[float, RealSet.closed_open(0, oo)] = 1750.0,
        As: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Us: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.Np = Np
        self.Ap = Ap
        self.Up = Up
        self.Ns = Ns
        self.As = As
        self.Us = Us


class DelayedMetastasisSystem(BaseSystem):
    """Normal and tumour cells at a primary and a secondary site.

    The migration of tumour cells is delayed.

    Untreated, the faster tumour cells outcompete the normal cells at the primary site, and the cells that migrate seed
    a tumour that does the same at the secondary site. The constants are those of Table 3.7 of Padmanabhan et al., with
    time in days, and the initial cells are at the upper ends of the book's ranges with the secondary site free of
    tumour. The book prints the kill at the secondary site with the infusion `us` in place of the concentration `Us`, so
    the system uses `Us` as at the primary site. The infusions are constant rates, untreated by default, within the
    book's range of 0 to 650. The system has the cells `patient.Np`, `patient.Ap`, `patient.Ns`, `patient.As` and the
    drugs `patient.Up` and `patient.Us`.

    Args:
        Np:
            The initial normal cells at the primary site.

        Ap:
            The initial tumour cells at the primary site, also their history.

        Ns:
            The initial normal cells at the secondary site.

        As:
            The initial tumour cells at the secondary site.

        up:
            The infusion rate of the drug at the primary site.

        us:
            The infusion rate of the drug at the secondary site.

        tau:
            The delay of the migration.

        bc:
            The half saturation of the kill and of the binding.

        k:
            The elimination rate of the drug at both sites, `dU1` and `dU2` in the book.

        delta:
            The rate at which tumour cells leave the primary site.

        epsilon:
            The fraction of leaving cells that reaches the secondary site.

        r1:
            The growth rate of normal cells at the primary site.

        r2:
            The growth rate of tumour cells at the primary site.

        r3:
            The growth rate of normal cells at the secondary site.

        r4:
            The growth rate of tumour cells at the secondary site.

        b1:
            The reciprocal carrying capacity of normal cells at the primary site.

        b2:
            The reciprocal carrying capacity of tumour cells at the primary site.

        b3:
            The reciprocal carrying capacity of normal cells at the secondary site.

        b4:
            The reciprocal carrying capacity of tumour cells at the secondary site.

        c1:
            The rate at which the tumour competes with normal cells at the primary site.

        c2:
            The rate at which normal cells compete with the tumour at the primary site.

        c3:
            The rate at which the tumour competes with normal cells at the secondary site.

        c4:
            The rate at which normal cells compete with the tumour at the secondary site.

        a1:
            The kill rate of the drug on normal cells at the primary site.

        a2:
            The kill rate of the drug on tumour cells at the primary site.

        a3:
            The kill rate of the drug on normal cells at the secondary site.

        a4:
            The kill rate of the drug on tumour cells at the secondary site.

        g1:
            The rate at which the drug combines with normal cells at the primary site.

        g2:
            The rate at which the drug combines with tumour cells at the primary site.

        g3:
            The rate at which the drug combines with normal cells at the secondary site.

        g4:
            The rate at which the drug combines with tumour cells at the secondary site.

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
        - Pinho, Freedman, and Nani 2002
    """

    _topics = ('chemotherapy', 'dde', 'delay', 'metastasis')

    def __init__(
        self,
        *,
        Np: float = 1460.0,
        Ap: float = 165.0,
        Ns: float = 1750.0,
        As: float = 0.0,
        up: float = 0.0,
        us: float = 0.0,
        tau: float = 1.0,
        bc: Annotated[float, RealSet.open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        delta: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 12.0,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 0.00068,
        b2: Annotated[float, RealSet.closed_open(0, oo)] = 0.00047,
        b3: Annotated[float, RealSet.closed_open(0, oo)] = 0.00057,
        b4: Annotated[float, RealSet.closed_open(0, oo)] = 0.00043,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0075,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        c3: Annotated[float, RealSet.closed_open(0, oo)] = 0.002,
        c4: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0008,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.08,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0006,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        g1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0024,
        g2: Annotated[float, RealSet.closed_open(0, oo)] = 0.24,
        g3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0018,
        g4: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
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
        self.Np = Np
        self.Ap = Ap
        self.Ns = Ns
        self.As = As
        self.up = up
        self.us = us
        self.tau = tau
        self.bc = bc
        self.k = k
        self.delta = delta
        self.epsilon = epsilon
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        self.r4 = r4
        self.b1 = b1
        self.b2 = b2
        self.b3 = b3
        self.b4 = b4
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c4 = c4
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.a4 = a4
        self.g1 = g1
        self.g2 = g2
        self.g3 = g3
        self.g4 = g4

    def _build_system(self) -> System:
        """Return the system of normal and tumour cells at a primary and a secondary site."""
        patient = MetastasisChemotherapyElement(
            'patient',
            Np=self.Np,
            Ap=self.Ap,
            Ns=self.Ns,
            As=self.As,
        )

        def population(cells: str, other: str, drug: str, rates: tuple[float, ...]) -> list[BaseInteraction]:
            """Return the growth, competition, and drug kill and uptake of the cells of a site.

            The rates are the growth `r`, the crowding `b`, the competition `c`, the kill `a`, and the uptake `g`.
            """
            r, b, c, a, g = rates
            return [
                Interaction(
                    f'growth_{cells}',
                    roles={'target': 'patient'},
                    constants={'r': r, 'b': b},
                    laws=lambda s: [
                        DynamicLaw(
                            target=vars(s.get_value('patient'))[cells],
                            rate=s.get_value('r')
                            * vars(s.get_value('patient'))[cells]
                            * (1 - s.get_value('b') * vars(s.get_value('patient'))[cells]),
                        ),
                    ],
                ),
                ReactionInteraction(
                    f'competition_{cells}',
                    target='patient',
                    reactants={cells: 1},
                    modifiers={other: 1},
                    k=c,
                ),
                MichaelisMentenInteraction(
                    f'drug_kill_{cells}',
                    target='patient',
                    reactants={cells: 1},
                    substrate=cells,
                    vmax=a,
                    km=self.bc if cells == 'Np' else lambda s: s.drug_kill_Np.km,
                    modifiers={drug: 1},
                ),
                MichaelisMentenInteraction(
                    f'drug_uptake_{cells}',
                    target='patient',
                    reactants={drug: 1},
                    substrate=cells,
                    vmax=g,
                    km=lambda s: s.drug_kill_Np.km,
                    modifiers={drug: 1},
                ),
            ]

        def drug(name: str, dose: float) -> list[BaseInteraction]:
            """Return the infusion and the clearance of the drug at a site.

            The clearance at the primary site holds the rate `k`, which the clearance at the secondary site reads.
            """
            clearance = (
                ReactionInteraction(f'clearance_{name}', target='patient', reactants={name: 1}, k=self.k)
                if name == 'Up'
                else Interaction(
                    f'clearance_{name}',
                    roles={'target': 'patient'},
                    laws=lambda s: [
                        DynamicLaw(
                            target=vars(s.get_value('patient'))[name],
                            rate=-s.get_value('clearance_Up').k * vars(s.get_value('patient'))[name],
                        ),
                    ],
                )
            )
            return [DosingInteraction(f'infusion_{name}', target='patient', state=name, dose=dose), clearance]

        interactions = [
            *population('Np', 'Ap', 'Up', (self.r1, self.b1, self.c1, self.a1, self.g1)),
            *population('Ap', 'Np', 'Up', (self.r2, self.b2, self.c2, self.a2, self.g2)),
            *population('Ns', 'As', 'Us', (self.r3, self.b3, self.c3, self.a3, self.g3)),
            *population('As', 'Ns', 'Us', (self.r4, self.b4, self.c4, self.a4, self.g4)),
            *drug('Up', self.up),
            *drug('Us', self.us),
        ]
        interactions += [
            ReactionInteraction(
                'emigration',
                target='patient',
                reactants={'Ap': 1},
                k=self.delta,
            ),
            Interaction(
                'arrival',
                roles={'target': 'patient'},
                constants={'epsilon': self.epsilon, 'tau': self.tau},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.As'),
                        rate=s.get_value('epsilon')
                        * s.get_value('emigration').k
                        * s.get_value('patient.Ap')(t=s.get_value('time') - s.get_value('tau')),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[patient, *interactions])


SYSTEM = 'delayed_metastasis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = DelayedMetastasisSystem().prepare().simulate(observers=[observer], horizon=np.arange(121) * 0.05)

# %%
# Takeover at both sites
# ----------------------
# Each tumour should settle at its logistic capacity, reduced at the primary site by the cells that leave,
# `(1 - delta / r2) / b2`, and set by `1 / b4` at the secondary site, while the normal cells die out.

times = trajectory.times
fig, (primary, secondary) = plt.subplots(1, 2, figsize=(10, 4))
primary.plot(times, trajectory.get_values('patient.Np'), label='normal cells')
primary.plot(times, trajectory.get_values('patient.Ap'), label='tumour cells')
primary.axhline((1 - 0.1 / 10.0) / 0.00047, color='grey', linestyle=':', label='(1 - delta / r2) / b2')
primary.set_xlabel('time (days)')
primary.set_ylabel('cells')
primary.set_title('Primary site')
primary.legend()
secondary.plot(times, trajectory.get_values('patient.Ns'), label='normal cells')
secondary.plot(times, trajectory.get_values('patient.As'), label='tumour cells')
secondary.axhline(1 / 0.00043, color='grey', linestyle=':', label='1 / b4')
secondary.set_xlabel('time (days)')
secondary.set_ylabel('cells')
secondary.set_title('Secondary site, seeded after the delay')
secondary.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The untreated tumours outcompete the normal cells at both sites and settle at their logistic capacities, the
# secondary one only after the delay.

PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run(system, until, dt):
    """Return the trajectory of a system integrated tightly, with frames every `dt` up to `until`."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=PRECISE).prepare().simulate(horizon)


check_system(DelayedMetastasisSystem())
run = _run(DelayedMetastasisSystem(), until=10.0, dt=0.1)
assert abs(run.get_values('patient.Ap')[-1] / ((1 - 0.1 / 10.0) / 0.00047) - 1) < 1e-4
assert abs(run.get_values('patient.As')[-1] * 0.00043 - 1) < 1e-3
assert run.get_values('patient.Np')[-1] < 1e-3
assert run.get_values('patient.Ns')[-1] < 1e-3
secondary = run.get_values('patient.As')
assert secondary[run.times <= 1.0].max() < 10.0
