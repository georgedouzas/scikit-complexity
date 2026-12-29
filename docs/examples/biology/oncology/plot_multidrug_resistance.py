"""
# Resistance to three drugs

A single drug wipes out the sensitive cells within days, and the cells resistant to it, which the tumour seeded by
mutation, grow back into a tumour of 10^11 cells.
"""

# %%
# The example builds `MultidrugResistanceSystem` with drug 1 infused at a constant rate of 10 dosage units a day and the
# two other drugs withheld, from a tumour of 4.6 x 10^11 sensitive cells. The observer saves every second frame with the
# default blueprint, whose primary view is the time series of the populations, the drugs, and their toxicities.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

DRUGS = (1, 2, 3)


RESISTANCE_CLASSES = {
    (): 'S',
    (1,): 'R1',
    (2,): 'R2',
    (3,): 'R3',
    (1, 2): 'R12',
    (1, 3): 'R13',
    (2, 3): 'R23',
    (1, 2, 3): 'R123',
}


class MultidrugResistanceElement(Element):
    """Tumour cells split by their resistance to three drugs.

    Each drug is given by a constant infusion with its toxicity.

    The sensitive cells `S`, the cells resistant to one drug `R1`, `R2`, `R3`, to two drugs `R12`, `R13`, `R23`, and
    to all three `R123` grow at the same rate `r`. A fraction `m_i` of the offspring of a population gains resistance
    to drug `i`, so `dS/dt = r (1 - m1 - m2 - m3) S - K S`, `dRi/dt = r ((1 - mj - mk) Ri + mi S) - K Ri`, and so on,
    where `K` sums the kill `a_i (U_i - Uth) F(U_i - Uth)` of every drug the population is sensitive to. The drugs
    follow `dU_i/dt = u_i - k_i U_i` and their toxicities `dTX_i/dt = U_i - eta_i TX_i`.

    The element holds the states and has no laws of its own. The interactions of `MultidrugResistanceSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        S:
            The initial sensitive cells.

        R1:
            The initial cells resistant to drug 1.

        R2:
            The initial cells resistant to drug 2.

        R3:
            The initial cells resistant to drug 3.

        R12:
            The initial cells resistant to drugs 1 and 2.

        R13:
            The initial cells resistant to drugs 1 and 3.

        R23:
            The initial cells resistant to drugs 2 and 3.

        R123:
            The initial cells resistant to all drugs.

        U1:
            The initial concentration of drug 1.

        U2:
            The initial concentration of drug 2.

        U3:
            The initial concentration of drug 3.

        TX1:
            The initial toxicity of drug 1.

        TX2:
            The initial toxicity of drug 2.

        TX3:
            The initial toxicity of drug 3.
    """

    def __init__(
        self,
        label: str,
        *,
        S: Annotated[float, RealSet.closed_open(0, oo)] = 460500000000.0,
        R1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R12: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R13: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R23: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R123: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        TX1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        TX2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        TX3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.S = S
        self.R1 = R1
        self.R2 = R2
        self.R3 = R3
        self.R12 = R12
        self.R13 = R13
        self.R23 = R23
        self.R123 = R123
        self.U1 = U1
        self.U2 = U2
        self.U3 = U3
        self.TX1 = TX1
        self.TX2 = TX2
        self.TX3 = TX3


class MultidrugResistanceSystem(BaseSystem):
    """A tumour of eight populations resistant to subsets of three drugs.

    The drugs are given by constant infusions.

    Each drug kills the populations sensitive to it once its concentration exceeds a threshold, so the drugs clear the
    sensitive cells while the cells resistant to all three keep growing. Time is in days, the cells are counted, and the
    drugs are in dosage units D. The constants are those of Table 3.4 of Padmanabhan et al. The book prints the
    triple-resistant population without its own growth, `dR123/dt = r (m1 R23 + m2 R13 + m3 R12)`, against its
    assumption that all populations grow at the same rate, so the system adds the growth `r R123`. The book prints no
    infusion schedule, so the drugs are constant infusions whose concentrations settle within the book's range of 0 to
    50. The system has the populations `tumour.S`, `tumour.R1` to `tumour.R123`, the drugs `tumour.U1` to `tumour.U3`,
    and their toxicities `tumour.TX1` to `tumour.TX3`.

    Args:
        S:
            The initial sensitive cells, all cells resistant to any drug starting at 0.

        r:
            The growth rate of every population.

        u1:
            The infusion rate of drug 1.

        u2:
            The infusion rate of drug 2.

        u3:
            The infusion rate of drug 3.

        Uth:
            The concentration above which a drug kills.

        m1:
            The rate of mutation to resistance against drug 1.

        m2:
            The rate of mutation to resistance against drug 2.

        m3:
            The rate of mutation to resistance against drug 3.

        a1:
            The kill rate of drug 1 per unit of concentration above the threshold.

        a2:
            The kill rate of drug 2 per unit of concentration above the threshold.

        a3:
            The kill rate of drug 3 per unit of concentration above the threshold.

        k1:
            The decay rate of drug 1, `dU1` in the book.

        k2:
            The decay rate of drug 2, `dU2` in the book.

        k3:
            The decay rate of drug 3, `dU3` in the book.

        eta1:
            The metabolic rate that lowers the toxicity of drug 1.

        eta2:
            The metabolic rate that lowers the toxicity of drug 2.

        eta3:
            The metabolic rate that lowers the toxicity of drug 3.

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
        - Tse et al. 2007
    """

    _topics = ('chemotherapy', 'ode', 'drug resistance', 'toxicity')

    def __init__(
        self,
        *,
        S: float = 460500000000.0,
        r: float = 0.0099,
        u1: float = 10.0,
        u2: float = 10.0,
        u3: float = 10.0,
        Uth: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.008,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        m3: Annotated[float, RealSet.closed_open(0, oo)] = 0.014,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0084,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0074,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0092,
        k1: Annotated[float, RealSet.closed_open(0, oo)] = 0.32,
        k2: Annotated[float, RealSet.closed_open(0, oo)] = 0.27,
        k3: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
        eta1: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        eta2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        eta3: Annotated[float, RealSet.closed_open(0, oo)] = 0.45,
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
        self.S = S
        self.r = r
        self.u1 = u1
        self.u2 = u2
        self.u3 = u3
        self.Uth = Uth
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3

    def _build_system(self) -> System:
        """Return the system of a tumour of eight populations resistant to three drugs.

        The populations are resistant to subsets of the drugs. The growth holds the rate `r` of every population, which
        the mutations read, every mutation and kill holds the rate of its drug, and the kill of the first drug holds the
        threshold `Uth` of every kill, read as `<label>.<name>`.
        """
        tumour = MultidrugResistanceElement('tumour', S=self.S)
        mutation_rate = {1: self.m1, 2: self.m2, 3: self.m3}
        kill_rate = {1: self.a1, 2: self.a2, 3: self.a3}
        clearance = {1: self.k1, 2: self.k2, 3: self.k3}
        recovery = {1: self.eta1, 2: self.eta2, 3: self.eta3}
        infusion = {1: self.u1, 2: self.u2, 3: self.u3}

        def get_growths(s: SimpleNamespace) -> list[DynamicLaw]:
            """Return the division of the cells of every resistance class."""
            return [
                DynamicLaw(target=s.get_value(f'tumour.{name}'), rate=s.get_value('r') * s.get_value(f'tumour.{name}'))
                for name in RESISTANCE_CLASSES.values()
            ]

        def mutation(drug: int) -> Interaction:
            """Return the offspring of every class sensitive to a drug that gain the resistance to it."""

            def get_laws(s: SimpleNamespace) -> list[DynamicLaw]:
                """Return the flow of every sensitive class to the class with one more resistance."""
                return [
                    DynamicLaw(
                        target={
                            s.get_value(f'tumour.{name}'): -1,
                            s.get_value(f'tumour.{RESISTANCE_CLASSES[tuple(sorted((*resistances, drug)))]}'): 1,
                        },
                        rate=s.get_value('growth.r') * s.get_value('m') * s.get_value(f'tumour.{name}'),
                        label=f'{name}_{drug}',
                    )
                    for resistances, name in RESISTANCE_CLASSES.items()
                    if drug not in resistances
                ]

            return Interaction(
                f'mutation_{drug}',
                constants={'m': mutation_rate[drug]},
                laws=get_laws,
            )

        def kill(drug: int) -> Interaction:
            """Return the kill of every class sensitive to a drug, above the threshold of the drugs."""

            def get_laws(s: SimpleNamespace) -> list[DynamicLaw]:
                """Return the kill of every sensitive class."""
                threshold = s.get_value('Uth') if drug == DRUGS[0] else s.get_value('kill_1.Uth')
                excess = clip(s.get_value(f'tumour.U{drug}') - threshold, 0)
                return [
                    DynamicLaw(
                        target=s.get_value(f'tumour.{name}'),
                        rate=-s.get_value('a') * excess * s.get_value(f'tumour.{name}'),
                    )
                    for resistances, name in RESISTANCE_CLASSES.items()
                    if drug not in resistances
                ]

            params = {'a': kill_rate[drug], 'Uth': self.Uth} if drug == DRUGS[0] else {'a': kill_rate[drug]}
            return Interaction(f'kill_{drug}', constants=params, laws=get_laws)

        def pharmacokinetics(drug: int) -> list[BaseInteraction]:
            """Return the infusion and clearance of a drug, and its toxicity.

            The toxicity builds up and recovers.
            """
            return [
                DosingInteraction(
                    f'infusion_{drug}',
                    target='tumour',
                    state=f'U{drug}',
                    dose=infusion[drug],
                ),
                ReactionInteraction(
                    f'clearance_{drug}',
                    target='tumour',
                    reactants={f'U{drug}': 1},
                    k=clearance[drug],
                ),
                Interaction(
                    f'toxicity_{drug}',
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value(f'tumour.TX{drug}'),
                            rate=s.get_value(f'tumour.U{drug}'),
                        ),
                    ],
                ),
                ReactionInteraction(
                    f'recovery_{drug}',
                    target='tumour',
                    reactants={f'TX{drug}': 1},
                    k=recovery[drug],
                ),
            ]

        growth = Interaction('growth', constants={'r': self.r}, laws=get_growths)
        mutations = [mutation(drug) for drug in DRUGS]
        kills = [kill(drug) for drug in DRUGS]
        drugs = [interaction for drug in DRUGS for interaction in pharmacokinetics(drug)]
        return System(self.label, components=[tumour, growth, *mutations, *kills, *drugs])


SYSTEM = 'multidrug_resistance'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    MultidrugResistanceSystem(u2=0.0, u3=0.0).prepare().simulate(observers=[observer], horizon=np.arange(301) * 2.0)
)

# %%
# One drug against three
# ----------------------
# Under one drug the cells resistant to it should regrow at nearly the rate `r = 0.0099` a day. Under all three drugs
# every population sensitive to at least one drug should vanish, and only the few cells resistant to all three should
# survive, so the tumour should stay orders of magnitude smaller.

names = ('S', 'R1', 'R2', 'R3', 'R12', 'R13', 'R23', 'R123')
single = trajectory
combined = MultidrugResistanceSystem().prepare().simulate(horizon=np.arange(301) * 2.0)
fig, (one, three) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for axis, trajectory, title in ((one, single, 'Drug 1 alone'), (three, combined, 'All three drugs')):
    for name in ('S', 'R1', 'R12', 'R123'):
        axis.semilogy(trajectory.times, np.maximum(trajectory.get_values(f'tumour.{name}'), 1e-3), label=name)
    axis.semilogy(
        trajectory.times,
        sum(trajectory.get_values(f'tumour.{name}') for name in names),
        'k--',
        label='total',
    )
    axis.set_ylim(1e-3, 1e13)
    axis.set_xlabel('time (days)')
    axis.set_title(title)
    axis.legend()
one.set_ylabel('cells')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Mutation conserves the cells, so the untreated total grows as `S0 exp(r t)`, and the three drugs leave the cells
# resistant to all of them.

PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run(system, until, dt):
    """Return the trajectory of a system integrated tightly, with frames every `dt` up to `until`."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=PRECISE).prepare().simulate(horizon)


check_system(MultidrugResistanceSystem(u2=0.0, u3=0.0))
untreated = _run(MultidrugResistanceSystem(u1=0.0, u2=0.0, u3=0.0), until=300.0, dt=10.0)
names = ('S', 'R1', 'R2', 'R3', 'R12', 'R13', 'R23', 'R123')
total = sum(untreated.get_values(f'tumour.{name}') for name in names)
assert np.allclose(total, 4.605e11 * np.exp(0.0099 * untreated.times), rtol=1e-6)
treated = _run(MultidrugResistanceSystem(), until=300.0, dt=10.0)
assert treated.get_values('tumour.R123')[-1] > 1e3 * sum(
    treated.get_values(f'tumour.{name}')[-1] for name in names[:-1]
)
