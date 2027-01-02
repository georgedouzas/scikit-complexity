"""
# Glioma under temozolomide and an oncolytic virus

Untreated, the glioma grows by more than an order of magnitude, crowds out the glia, and the neurons die with the glia.
"""

# %%
# The example builds `GliomaChemovirotherapySystem` with the brain of Urenda-Cázares et al.: 5.94e12 glial cells and
# neurons and a glioma of 6e10 cells. This run gives neither drug nor virus. The observer saves every second frame with
# the default blueprint, whose primary view is the time series of the cells.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import MichaelisMentenInteraction
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class GliomaBrainElement(Element):
    """Glia, neurons, and a glioma under temozolomide and an oncolytic virus.

    Normal glia `G` and the glioma compete. Neurons `N` die in proportion to the loss of glia,
    `psi dG/dt H(-dG/dt) N`. The drug `U` kills glia, neurons, and glioma with saturating kills. The virus `V` infects
    only glioma cells, and the infected cells `AV` burst. Cells and virions are counted, the drug is in mg per m², and
    time is in days.

    The element holds the states and has no laws of its own. The interactions of `GliomaChemovirotherapySystem` hold the
    constants.

    Args:
        label:
            The label of the brain.

        G:
            The initial number of glial cells.

        N:
            The initial number of neurons.

        AU:
            The initial number of uninfected glioma cells.

        AV:
            The initial number of infected glioma cells.

        V:
            The initial number of virions.

        U:
            The initial amount of drug.
    """

    def __init__(
        self,
        label: str,
        *,
        G: Annotated[float, RealSet.closed_open(0, oo)] = 5940000000000.0,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 5940000000000.0,
        AU: Annotated[float, RealSet.closed_open(0, oo)] = 60000000000.0,
        AV: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 1000000000.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.G = G
        self.N = N
        self.AU = AU
        self.AV = AV
        self.V = V
        self.U = U


class GliomaChemovirotherapySystem(BaseSystem):
    """Glia, neurons, and a glioma under temozolomide and an oncolytic virus.

    The temozolomide infusion is constant.

    Untreated, the glioma grows and crowds out the glia, and the neurons die with the glia. The virus or the drug clears
    the glioma, and the neurons survive. The drug also kills some neurons. The book gives no initial virus or drug, so
    the run starts with no drug and with a billion virions. Cells and virions are counted, the drug is in mg per m², and
    time is in days. The system has the glia `brain.G`, the neurons `brain.N`, the glioma `brain.AU` and `brain.AV`, the
    virus `brain.V`, and the drug `brain.U`.

    Args:
        AU:
            The initial number of glioma cells.

        V:
            The initial number of virions, 0 for chemotherapy alone.

        u1:
            The infusion rate of temozolomide, in mg per m² per day, 0 for virotherapy alone.

        r1:
            The growth rate of glia.

        r2:
            The growth rate of the glioma.

        b:
            The reciprocal carrying capacity of glia and glioma.

        c1:
            The competition of the glioma on glia.

        c2:
            The competition of glia on the glioma.

        a1:
            The drug kill rate of glia.

        a2:
            The drug kill rate of neurons.

        a3:
            The drug kill rate of the glioma.

        g1:
            The half-saturation of the drug kill of glia.

        g2:
            The half-saturation of the drug kill of neurons.

        g3:
            The half-saturation of the drug kill of the glioma.

        psi:
            The loss of neurons per glial cell lost.

        alpha:
            The infection rate.

        a4:
            The rate at which the virus kills infected cells.

        beta_v:
            The burst size.

        d_u1:
            The decay rate of the virus.

        d_u2:
            The clearance rate of the drug.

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
        - Urenda-Cázares, Gallegos, and Macías-Díaz 2020
        - Iarosz et al. 2015
    """

    _topics = ('chemotherapy', 'virotherapy', 'combination therapy', 'glioma', 'neurons', 'ode')

    def __init__(
        self,
        *,
        AU: float = 60000000000.0,
        V: float = 1000000000.0,
        u1: float = 400.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0068,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.012,
        b: Annotated[float, RealSet.open(0, oo)] = 1.67e-13,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 3.0769e-15,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 3.0769e-16,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 280800.0,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 280800.0,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 280800000.0,
        g1: Annotated[float, RealSet.open(0, oo)] = 6000000000000.0,
        g2: Annotated[float, RealSet.open(0, oo)] = 6000000000000.0,
        g3: Annotated[float, RealSet.open(0, oo)] = 6000000000000.0,
        psi: Annotated[float, RealSet.closed_open(0, oo)] = 3.418e-13,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.2e-10,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        beta_v: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        d_u1: Annotated[float, RealSet.closed_open(0, oo)] = 24.0,
        d_u2: Annotated[float, RealSet.open(0, oo)] = 0.2,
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
        self.u1 = u1
        self.r1 = r1
        self.r2 = r2
        self.b = b
        self.c1 = c1
        self.c2 = c2
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.g1 = g1
        self.g2 = g2
        self.g3 = g3
        self.psi = psi
        self.alpha = alpha
        self.a4 = a4
        self.beta_v = beta_v
        self.d_u1 = d_u1
        self.d_u2 = d_u2

    @staticmethod
    def _get_glia_rate(s: SimpleNamespace) -> Expression:
        """Return the net rate of the glia, whose decline kills neurons.

        It reads the rates of the growth, the competition, and the drug kill of the glia.
        """
        G = s.get_value('brain.G')
        growth = s.get_value('glia_growth.r1') * G * (1 - s.get_value('glia_growth.b') * G)
        competition = s.get_value('glia_competition.c1') * G * s.get_value('brain.AU')
        kill = s.get_value('glia_drug_kill.vmax') * G * s.get_value('brain.U') / (s.get_value('glia_drug_kill.km') + G)
        rate: Expression = growth - competition - kill
        return rate

    def _build_system(self) -> System:
        """Return glia, neurons, and a glioma under temozolomide and an oncolytic virus.

        The loss of neurons reads the rates of the glia from the interactions of the glia, the glioma growth reads the
        crowding `b` of the glia growth, and the burst reads the lysis rate, as `<label>.<name>`.
        """
        brain = GliomaBrainElement('brain', AU=self.AU, V=self.V)
        interactions = [
            Interaction(
                'glia_growth',
                constants={'r1': self.r1, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('brain.G'),
                        rate=s.get_value('r1')
                        * s.get_value('brain.G')
                        * (1 - s.get_value('b') * s.get_value('brain.G')),
                    ),
                ],
            ),
            ReactionInteraction(
                'glia_competition',
                target='brain',
                reactants={'G': 1},
                modifiers={'AU': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.get_value('c1') * s.get_value('brain.G') * s.get_value('brain.AU'),
            ),
            MichaelisMentenInteraction(
                'glia_drug_kill',
                target='brain',
                reactants={'G': 1},
                substrate='G',
                vmax=self.a1,
                km=self.g1,
                modifiers={'U': 1},
            ),
            ReactionInteraction(
                'neuron_loss',
                target='brain',
                reactants={'N': 1},
                constants={'psi': self.psi},
                propensity=lambda s: (
                    -s.get_value('psi')
                    * where(self._get_glia_rate(s) < 0, self._get_glia_rate(s), 0)
                    * s.get_value('brain.N')
                ),
            ),
            MichaelisMentenInteraction(
                'neuron_drug_kill',
                target='brain',
                reactants={'N': 1},
                substrate='N',
                vmax=self.a2,
                km=self.g2,
                modifiers={'U': 1},
            ),
            Interaction(
                'glioma_growth',
                constants={'r2': self.r2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('brain.AU'),
                        rate=s.get_value('r2')
                        * s.get_value('brain.AU')
                        * (1 - s.get_value('glia_growth.b') * (s.get_value('brain.AU') + s.get_value('brain.AV'))),
                    ),
                ],
            ),
            ReactionInteraction(
                'glioma_competition',
                target='brain',
                reactants={'AU': 1},
                modifiers={'G': 1},
                constants={'c2': self.c2},
                propensity=lambda s: s.get_value('c2') * s.get_value('brain.G') * s.get_value('brain.AU'),
            ),
            MichaelisMentenInteraction(
                'glioma_drug_kill',
                target='brain',
                reactants={'AU': 1},
                substrate='AU',
                vmax=self.a3,
                km=self.g3,
                modifiers={'U': 1},
            ),
            ReactionInteraction(
                'infection',
                target='brain',
                reactants={'AU': 1, 'V': 1},
                products={'AV': 1},
                constants={'alpha': self.alpha},
                propensity=lambda s: s.get_value('alpha') * s.get_value('brain.AU') * s.get_value('brain.V'),
            ),
            ReactionInteraction(
                'lysis',
                target='brain',
                reactants={'AV': 1},
                k=self.a4,
            ),
            Interaction(
                'burst',
                constants={'beta_v': self.beta_v},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('brain.V'),
                        rate=s.get_value('beta_v') * s.get_value('lysis.k') * s.get_value('brain.AV'),
                    ),
                ],
            ),
            ReactionInteraction(
                'virus_clearance',
                target='brain',
                reactants={'V': 1},
                k=self.d_u1,
            ),
            ReactionInteraction(
                'drug_clearance',
                target='brain',
                reactants={'U': 1},
                k=self.d_u2,
            ),
            DosingInteraction('infusion', target='brain', state='U', dose=self.u1),
        ]
        return System(self.label, components=[brain, *interactions])


SYSTEM = 'glioma_chemovirotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    GliomaChemovirotherapySystem(V=0.0, u1=0.0).prepare().simulate(horizon=np.arange(301), observers=[observer])
)

# %%
# Therapy spares the neurons
# --------------------------
# The constant infusion of 400 mg per m² a day, the virus, and both should each clear the glioma. The neurons should
# then stay above 98% of their initial number, while untreated they lose about a third.

arms = {
    'temozolomide': GliomaChemovirotherapySystem(V=0.0).prepare().system_,
    'virus': GliomaChemovirotherapySystem(u1=0.0).prepare().system_,
    'both': GliomaChemovirotherapySystem().prepare().system_,
}
untreated = trajectory
fig, (glioma, neurons) = plt.subplots(1, 2, figsize=(10, 4))
glioma.semilogy(untreated.times, untreated.get_values('brain.AU'), label='untreated', color='black')
neurons.plot(
    untreated.times,
    untreated.get_values('brain.N') / untreated.get_values('brain.N')[0],
    label='untreated',
    color='black',
)
for name, arm in arms.items():
    trajectory = arm.prepare().simulate(horizon=np.arange(301.0))
    glioma.semilogy(trajectory.times, trajectory.get_values('brain.AU').clip(1.0), label=name)
    neurons.plot(trajectory.times, trajectory.get_values('brain.N') / trajectory.get_values('brain.N')[0], label=name)
glioma.set_xlabel('time (days)')
glioma.set_ylabel('glioma cells')
glioma.set_title('Each therapy clears the glioma')
glioma.legend()
neurons.axhline(0.98, color='grey', linestyle=':', label='98% of the neurons')
neurons.set_xlabel('time (days)')
neurons.set_ylabel('neurons (fraction of initial)')
neurons.set_title('Therapy spares the neurons')
neurons.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The untreated glioma takes glia and neurons with it, while the therapy clears it and spares the neurons.

PRECISE = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)


def _run(system, until, dt, solver=None):
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return system.prepare().simulate(np.arange(round(until / dt) + 1) * dt)


check_system(GliomaChemovirotherapySystem(V=0.0, u1=0.0))
untreated = _run(GliomaChemovirotherapySystem(V=0.0, u1=0.0), until=300.0, dt=5.0)
assert untreated.get_values('brain.AU')[-1] > 10 * untreated.get_values('brain.AU')[0]
assert untreated.get_values('brain.N')[-1] < 0.75 * untreated.get_values('brain.N')[0]
treated = _run(GliomaChemovirotherapySystem(), until=300.0, dt=5.0)
assert treated.get_values('brain.AU')[-1] < 1.0
assert treated.get_values('brain.N')[-1] > 0.98 * treated.get_values('brain.N')[0]
