"""
# Immuno-oncology QSP with virtual patients

A reduced model of quantitative systems pharmacology, which follows a drug through the body to its effect, couples a
tumour, effector and regulatory T cells, and an anti-PD-1 antibody. Virtual patients are sampled and kept when their
tumours are plausible, matched to observed ratios of T cells, and one patient is checked for identifiability and
calibrated as a digital twin.
"""

# %%
# The default patient has a tumour of 2.7 cm and receives 240 mg of antibody every two weeks. The antibody enters the
# central compartment over one day, exchanges with a peripheral one, and occupies PD-1, which frees the effector T
# cells to kill. The run lasts 180 days, and the observer saves every day with the default blueprint.

import functools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, pi
from scipy.linalg import expm

from shared.biology.kinetics import CompartmentElement
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import calibrate_individuals, identifiability, virtual_population
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

CELL_VOLUME = 2.572e-9


CANCER = ('cancer', 'x')


EFFECTOR = ('effector', 'x')


TREG = ('treg', 'x')


CENTRAL = ('central', 'x')


PERIPHERAL = ('peripheral', 'x')


QSP_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-6)


def _get_diameter(s: SimpleNamespace) -> Expression:
    """Return the diameter in centimetres of a sphere of the tumour volume."""
    diameter: Expression = (6 * CELL_VOLUME * s.cancer.x / pi) ** (1 / 3)
    return diameter


def _get_effector_treg_ratio(s: SimpleNamespace) -> Expression:
    """Return the effector T cells per regulatory T cell, with one cell added below."""
    ratio: Expression = s.effector.x / (s.treg.x + 1)
    return ratio


class ImmunoOncologyQspSystem(BaseSystem):
    """A reduced quantitative systems pharmacology model of a tumour under anti-PD-1.

    It follows the QSP-IO platform that Wang et al. (2024) review, with five compartments. Cancer cells `C` grow
    logistically at the rate `growth` up to `capacity`, and effector T cells `T` kill them at the rate
    `kill (1 - inhibition f) T C`, where `f = kd / (kd + c)` is the free share of PD-1 at the central antibody
    concentration `c`. PD-1 occupancy is at quasi steady state. The tumour recruits effector T cells at the rate
    `recruitment C` and regulatory T cells `R` at the rate `treg_recruitment C`. Effector T cells proliferate at the
    rate `proliferation T / (1 + R / suppression)`, which the regulatory T cells suppress, and both kinds die at their
    own rates. The antibody follows two-compartment kinetics in amounts, with the central amount `a1` and the
    peripheral amount `a2`, `da1/dt = dosing - (clearance + k12) a1 + k21 a2` and `da2/dt = k12 a1 - k21 a2`, and
    `c = a1 / volume`. Every dose enters over one day, every `period` days from `start`.

    Cells are counts, the antibody is in mg, the volume in litres, and time in days. The constants are of the orders
    of the QSP-IO models of Jafarnejad et al. (2019) and Milberg et al. (2019), with nivolumab at 240 mg every two
    weeks. The tumour diameter in centimetres is that of a sphere of cells of 2572 cubic micrometres each. The system
    has the cells `cancer.x`, `effector.x`, and `treg.x`, the antibody `central.x` and `peripheral.x`, and the
    observables `diameter` and `effector_treg_ratio`.

    Args:
        cancer:
            The initial cancer cells.

        effector:
            The initial effector T cells.

        treg:
            The initial regulatory T cells.

        growth:
            The growth rate of the tumour, per day.

        capacity:
            The carrying capacity of the tumour, in cells.

        kill:
            The rate at which one effector T cell kills one cancer cell, per day.

        recruitment:
            The effector T cells recruited per cancer cell, per day.

        treg_recruitment:
            The regulatory T cells recruited per cancer cell, per day.

        proliferation:
            The proliferation rate of effector T cells, per day.

        suppression:
            The regulatory T cells that halve the proliferation of effector T cells.

        effector_death:
            The death rate of effector T cells, per day.

        treg_death:
            The death rate of regulatory T cells, per day.

        inhibition:
            The largest share of killing that free PD-1 blocks, between 0 and 1.

        kd:
            The antibody concentration that occupies half of PD-1, in mg/L.

        dose:
            The antibody of one dose, in mg, 0 for no treatment.

        period:
            The days between doses.

        start:
            The day of the first dose.

        volume:
            The volume of the central compartment, in litres.

        clearance:
            The elimination rate of the antibody from the central compartment, per day.

        k12:
            The transfer rate of the antibody from the central to the peripheral compartment, per day.

        k21:
            The transfer rate of the antibody from the peripheral to the central compartment, per day.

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
        - Wang et al. 2024
        - Jafarnejad et al. 2019
        - Milberg et al. 2019
    """

    _topics = ('immunotherapy', 'ode', 'checkpoint inhibitor', 'PD-1', 'dosing', 'quantitative systems pharmacology')

    def __init__(
        self,
        *,
        cancer: float = 4000000000.0,
        effector: float = 100000000.0,
        treg: float = 50000000.0,
        growth: float = 0.02,
        capacity: float = 1000000000000.0,
        kill: float = 1e-10,
        recruitment: float = 0.01,
        treg_recruitment: float = 0.002,
        proliferation: float = 0.05,
        suppression: float = 1000000000.0,
        effector_death: float = 0.1,
        treg_death: float = 0.1,
        inhibition: float = 0.9,
        kd: float = 0.4,
        dose: float = 240.0,
        period: float = 14.0,
        start: float = 0.0,
        volume: float = 4.0,
        clearance: float = 0.05,
        k12: float = 0.2,
        k21: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('diameter', _get_diameter),
            Observable('effector_treg_ratio', _get_effector_treg_ratio),
        ),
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
        self.cancer = cancer
        self.effector = effector
        self.treg = treg
        self.growth = growth
        self.capacity = capacity
        self.kill = kill
        self.recruitment = recruitment
        self.treg_recruitment = treg_recruitment
        self.proliferation = proliferation
        self.suppression = suppression
        self.effector_death = effector_death
        self.treg_death = treg_death
        self.inhibition = inhibition
        self.kd = kd
        self.dose = dose
        self.period = period
        self.start = start
        self.volume = volume
        self.clearance = clearance
        self.k12 = k12
        self.k21 = k21

    def _build_system(self) -> System:
        """Return the system of cells and the antibody of the patient, and their reactions."""
        elements = [
            CompartmentElement('cancer', x=self.cancer),
            CompartmentElement('effector', x=self.effector),
            CompartmentElement('treg', x=self.treg),
            CompartmentElement('central'),
            CompartmentElement('peripheral'),
        ]

        def get_kill(s: SimpleNamespace) -> Expression:
            """Return the killing of cancer cells, which free PD-1 lowers."""
            free = self.kd / (self.kd + s.get_value('central.x') / self.volume)
            killing: Expression = (
                self.kill * (1 - self.inhibition * free) * s.get_value('cancer.x') * s.get_value('effector.x')
            )
            return killing

        def get_growth(s: SimpleNamespace) -> Expression:
            """Return the logistic growth of the tumour."""
            cells = s.get_value('cancer.x')
            growth: Expression = self.growth * cells * (1 - cells / self.capacity)
            return growth

        def get_proliferation(s: SimpleNamespace) -> Expression:
            """Return the proliferation of effector T cells, which regulatory T cells suppress."""
            cells, tregs = s.get_value('effector.x'), s.get_value('treg.x')
            proliferation: Expression = self.proliferation * cells / (1 + tregs / self.suppression)
            return proliferation

        interactions = [
            ReactionInteraction('growth', products={CANCER: 1}, modifiers={CANCER: 1}, propensity=get_growth),
            ReactionInteraction(
                'kill',
                reactants={CANCER: 1},
                modifiers={EFFECTOR: 1, CENTRAL: 1},
                propensity=get_kill,
            ),
            ReactionInteraction('recruitment', products={EFFECTOR: 1}, modifiers={CANCER: 1}, k=self.recruitment),
            ReactionInteraction(
                'proliferation',
                products={EFFECTOR: 1},
                modifiers={EFFECTOR: 1, TREG: 1},
                propensity=get_proliferation,
            ),
            ReactionInteraction('effector_death', reactants={EFFECTOR: 1}, k=self.effector_death),
            ReactionInteraction('treg_recruitment', products={TREG: 1}, modifiers={CANCER: 1}, k=self.treg_recruitment),
            ReactionInteraction('treg_death', reactants={TREG: 1}, k=self.treg_death),
            DosingInteraction('dosing', target='central', dose=self.dose, period=self.period, start=self.start),
            ReactionInteraction('distribution', reactants={CENTRAL: 1}, products={PERIPHERAL: 1}, k=self.k12),
            ReactionInteraction('redistribution', reactants={PERIPHERAL: 1}, products={CENTRAL: 1}, k=self.k21),
            ReactionInteraction('elimination', reactants={CENTRAL: 1}, k=self.clearance),
        ]
        return System(self.label, components=[*elements, *interactions], solver=QSP_SOLVER)


SYSTEM = 'immuno_oncology_qsp'
BASELINE = 60.0
BOUNDS = {
    'growth': (0.005, 0.1),
    'kill': (1e-11, 5e-10),
    'recruitment': (0.002, 0.05),
    'treg_recruitment': (0.0005, 0.01),
}
FITTED = {'growth': (0.005, 0.1), 'kill': (1e-11, 5e-10)}

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ImmunoOncologyQspSystem().prepare().simulate(horizon=np.arange(181), observers=[observer])
untreated = ImmunoOncologyQspSystem(dose=0.0).prepare().simulate(horizon=np.arange(181))

# %%
# Treatment and the antibody
# --------------------------
# Without the antibody the tumour should keep growing. With it, the central antibody should rise with every dose and
# settle into a cycle, and the tumour should shrink.

fig, (tumour, antibody) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(trajectory.times, trajectory.get_values('diameter'), label='240 mg every two weeks')
tumour.plot(untreated.times, untreated.get_values('diameter'), label='no treatment')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour diameter (cm)')
tumour.set_title('Treatment shrinks the tumour')
tumour.legend()
antibody.plot(trajectory.times, trajectory.get_values('central.x') / 4.0, color='tab:purple')
antibody.set_xlabel('time (days)')
antibody.set_ylabel('central antibody (mg/L)')
antibody.set_title('Two-compartment kinetics of the doses')
fig.tight_layout()
plt.show()

# %%
# A virtual population
# --------------------
# Virtual patients start from a tumour of 0.8 cm, and treatment starts at day 60, the baseline. The growth, the
# killing, and the recruitment of both kinds of T cells are drawn uniformly. A patient is plausible when the baseline
# diameter lies between 1 and 10 cm. The observed patients have log ratios of effector to regulatory T cells around
# 1.5, and selection by the probability of inclusion should give a population whose log ratios follow them.


def log_ratio(run):
    """Return the log ratio of effector to regulatory T cells at the end of a run."""
    return float(np.log(run.get_values('effector_treg_ratio')[-1]))


patient = functools.partial(ImmunoOncologyQspSystem, cancer=1e8, effector=1e6, treg=1e6, start=BASELINE)
observed = np.random.default_rng(1).normal(1.5, 0.4, 100)
population = virtual_population(
    patient,
    BOUNDS,
    {'diameter': 'diameter', 'log_ratio': log_ratio},
    {'diameter': (1.0, 10.0)},
    n=80,
    target={'log_ratio': observed},
    random_state=0,
    horizon=BASELINE,
)
fig, (sizes, ratios) = plt.subplots(1, 2, figsize=(10, 4))
sizes.hist(population.plausible['diameter'], bins=20, color='tab:blue', alpha=0.7)
sizes.set_xlabel('baseline diameter (cm)')
sizes.set_ylabel('plausible patients')
sizes.set_title(f'Acceptance {population.acceptance:.0%}')
bins = np.linspace(-1.0, 5.0, 31)
ratios.hist(population.plausible['log_ratio'], bins=bins, density=True, alpha=0.4, label='plausible')
ratios.hist(population.selected['log_ratio'], bins=bins, density=True, alpha=0.6, label='selected')
ratios.hist(observed, bins=bins, density=True, histtype='step', color='black', label='observed')
ratios.set_xlabel('log ratio of effector to regulatory T cells')
ratios.set_title('Selection by the probability of inclusion')
ratios.legend()
fig.tight_layout()
plt.show()

# %%
# Identifiability of one patient
# ------------------------------
# The first selected patient is treated from day 60, and its tumour diameter is measured every week for 180 days with
# 2% noise. The profile of the killing, with the other constants known, should close inside its bounds, since the
# treated weeks show how fast the T cells kill. A profile of several constants fits the others again at every point,
# so it costs far more runs.

chosen = population.selected.iloc[0]
truth = {name: float(chosen[name]) for name in BOUNDS}
known = {name: value for name, value in truth.items() if name not in FITTED}
days = np.arange(0.0, 181.0, 7.0)
rng = np.random.default_rng(2)
diameters = patient(**truth).prepare().simulate(horizon=np.arange(181.0)).get_values('diameter')
noisy = diameters[days.astype(int)] * (1 + 0.02 * rng.standard_normal(days.size))
data = {'diameter': (days, noisy)}
profile = identifiability(
    patient(growth=truth['growth'], **known),
    data,
    {'kill': FITTED['kill']},
    method_params={'n_starts': 1},
    random_state=0,
)
values, ratio = profile.profiles['kill']
order = np.argsort(values)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(values[order], ratio[order], marker='.')
ax.axhline(np.exp(-3.84 / 2), color='grey', linestyle=':', label='95% threshold')
ax.axvline(truth['kill'], color='black', linestyle='--', label='truth')
ax.set_xlabel('kill (per cell per day)')
ax.set_ylabel('likelihood ratio')
ax.set_title(f"The killing is {profile.verdicts['kill']}")
ax.legend()
plt.show()

# %%
# A digital twin
# --------------
# The twin is the patient's own calibration of the growth and the killing, with the recruitment of both kinds of T cells
# known and passed to the factory of patients. Its tumour should follow the measured diameters, and its estimates
# should lie near the truth.

twins = calibrate_individuals(
    patient,
    {'patient': data},
    FITTED,
    known={'patient': known},
    random_state=0,
)
fitted = twins.calibrations['patient'].system.prepare().simulate(horizon=np.arange(181.0))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(days, noisy, 'o', color='black', label='measured')
ax.plot(fitted.times, fitted.get_values('diameter'), color='tab:green', label='digital twin')
ax.axvline(BASELINE, color='grey', linestyle=':', label='first dose')
ax.set_xlabel('time (days)')
ax.set_ylabel('tumour diameter (cm)')
estimates = twins.estimates.loc['patient']
ax.set_title(f"Twin growth {estimates['growth']:.3f} (truth {truth['growth']:.3f})")
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The treatment shrinks the tumour, one dose of antibody decays in
# two exponential phases, and the observables give the diameter and the ratio of the T cells.

check_system(ImmunoOncologyQspSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


# The treated and untreated runs of the script above, from the same state.
treated = trajectory
assert treated.get_values('diameter')[-1] < untreated.get_values('diameter')[-1]
assert treated.get_values('diameter')[0] == untreated.get_values('diameter')[0]

system = ImmunoOncologyQspSystem(effector=0.0, treg=0.0, recruitment=0.0, treg_recruitment=0.0, period=1000.0)
run = system.prepare().simulate(horizon=_frames(60, 0.5))
times = run.times
amounts = np.stack([run.get_values('central.x'), run.get_values('peripheral.x')], axis=1)
assert np.all(run.get_values('effector.x') == 0.0)
rates = np.asarray([[-(system.clearance + system.k12), system.k21], [system.k12, -system.k21]])
after = np.flatnonzero(times >= 1.0)
expected = [expm(rates * (times[index] - 1.0)) @ amounts[after[0]] for index in after]
np.testing.assert_allclose(amounts[after], expected, rtol=1e-5)
phases = np.sort(-np.linalg.eigvals(rates))
assert phases[1] > 5 * phases[0]
slopes = np.diff(np.log(amounts[after, 0])) / np.diff(times[after])
assert slopes[0] < 2 * slopes[-1]
assert np.isclose(slopes[-1], -phases[0], rtol=0.1)

run = ImmunoOncologyQspSystem(cancer=2e8, effector=3e7, treg=1e7).prepare().simulate(horizon=np.arange(2.0))
volume = 2e8 * 2.572e-9
assert np.isclose(run.get_values('diameter')[0], (6 * volume / np.pi) ** (1 / 3))
assert np.isclose(run.get_values('effector_treg_ratio')[0], 3e7 / (1e7 + 1))
