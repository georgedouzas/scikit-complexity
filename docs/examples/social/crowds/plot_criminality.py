"""
# Criminality and security

Citizens are a distribution over criminality classes and security agents a distribution over efficacy classes.
Encounters between citizens spread crime, encounters with security agents deter it, and the security forces grow in
proportion to the mean criminality and retire. Crime and security oscillate in turn and settle at a balance where some
crime persists.
"""

# %%
# A fifth of the citizens start in the most criminal class. The blueprint shows the mean criminality and the density
# of the security forces, which rise and fall in turn toward their balance.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.kinetics import EncounterInteraction
from shared.general.reactions import ReactionInteraction
from shared.social.kinetics import ActivityDensityElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import moment
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver, KineticSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, PerMember, Role

CRIMINAL_THRESHOLD = 0.5


def contagion_table(classes: int, attraction: object, redemption: object) -> npt.NDArray[np.object_]:
    """Return the transition table of encounters between citizens, `A[h, k, i]`.

    A citizen of class `h` who meets a more criminal citizen moves one class up with probability `attraction`, and one
    who meets a more honest citizen moves one class down with probability `redemption`.

    Args:
        classes:
            The number of criminality classes.

        attraction:
            The probability that crime attracts, a number or a constant.

        redemption:
            The probability that honesty redeems, a number or a constant.

    Returns:
        table:
            The transition probabilities, which sum to one over the outcomes.
    """
    table = np.zeros((classes, classes, classes), dtype=object)
    for candidate in range(classes):
        for field in range(classes):
            if field > candidate:
                table[candidate, field, candidate + 1] += attraction
            elif field < candidate:
                table[candidate, field, candidate - 1] += redemption
            table[candidate, field, candidate] += 1 - table[candidate, field].sum()
    return table


class CriminalContagionInteraction(EncounterInteraction):
    """Conservative encounters between citizens.

    In them crime attracts and honesty redeems.

    Args:
        label:
            The label of the interaction.

        candidate:
            The path of the distribution of citizens whose members move.

        field:
            The path of the distribution of citizens they meet, usually the same distribution.

        classes:
            The number of criminality classes.

        eta:
            The encounter rate.

        attraction:
            The probability that a citizen who meets a more criminal one moves one class up.

        redemption:
            The probability that a citizen who meets a more honest one moves one class down.
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: Role,
        field: Role,
        classes: Annotated[int, RealSet.open(0, oo)] = 5,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        attraction: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        redemption: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label, candidate=candidate, field=field, rate=self._get_rate, kernel=self._get_kernel)
        self.classes = classes
        self.eta = eta
        self.attraction = attraction
        self.redemption = redemption

    def _get_rate(self, s: SimpleNamespace) -> object:
        """Return the encounter rate."""
        return s.get_value('eta')

    def _get_kernel(self, s: SimpleNamespace) -> object:
        """Return the table of the attraction of crime and the redemption of honesty."""
        return contagion_table(int(self.classes), s.get_value('attraction'), s.get_value('redemption'))


def deterrence_table(classes: int, forces: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the rate pattern and the transition table of deterrence encounters.

    They are the encounters of citizens with security forces. A citizen of a criminal class `h > 0` who meets a security
    agent of efficacy `v_k` moves one class down at a rate proportional to `v_k`. Honest citizens are left alone.

    Args:
        classes:
            The number of criminality classes.

        forces:
            The number of efficacy classes of the security forces.

    Returns:
        pattern:
            The rate pattern `eta[h, k]`, the efficacy `v_k` for criminal classes and 0 for honest ones.

        table:
            The transition table `A[h, k, i]`.
    """
    efficacy = np.linspace(1.0 / forces, 1.0, forces)
    pattern = np.zeros((classes, forces))
    pattern[1:] = efficacy
    table = np.zeros((classes, forces, classes))
    for candidate in range(classes):
        table[candidate, :, max(candidate - 1, 0)] = 1.0
    return pattern, table


class DeterrenceInteraction(EncounterInteraction):
    """Encounters of citizens with security forces.

    They move criminal citizens toward honesty.

    Args:
        label:
            The label of the interaction.

        candidate:
            The path of the distribution of citizens.

        field:
            The path of the distribution of the security forces over efficacy.

        classes:
            The number of criminality classes.

        forces:
            The number of efficacy classes of the security forces.

        deterrence:
            The rate at which the most effective agents deter a criminal citizen.
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: Role,
        field: Role,
        classes: Annotated[int, RealSet.open(0, oo)] = 5,
        forces: Annotated[int, RealSet.open(0, oo)] = 3,
        deterrence: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
    ) -> None:
        super().__init__(label, candidate=candidate, field=field, rate=self._get_rate, kernel=self._get_kernel)
        self.classes = classes
        self.forces = forces
        self.deterrence = deterrence

    def _get_rate(self, s: SimpleNamespace) -> object:
        """Return the deterrence rate of every pair of classes.

        A pair holds a criminality class and an efficacy class.
        """
        return deterrence_table(int(self.classes), int(self.forces))[0] * s.get_value('deterrence')

    def _get_kernel(self, s: SimpleNamespace) -> object:
        """Return the table that moves a deterred citizen one class down."""
        return deterrence_table(int(self.classes), int(self.forces))[1]


def criminality_grid(classes: int) -> npt.NDArray[np.float64]:
    """Return the criminality of every class of citizens.

    It runs from 0 for honest to 1 for criminal.

    Args:
        classes:
            The number of criminality classes.

    Returns:
        criminality:
            The criminality of every class.
    """
    return np.linspace(0.0, 1.0, classes)


class RecruitmentInteraction(Interaction):
    """Recruitment of security agents in proportion to the mean criminality.

    It is a macro-scale external action, a rate of the density `x` of the security forces that reads the citizens. The
    security forces grow at the rate `recruitment m share_k` in efficacy class `k`, where `m` is the mean criminality of
    the citizens, a moment of their distribution, and `share_k` the share of new recruits that join the class, and
    retire at the rate `retirement`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the distribution of the security forces over efficacy.

        citizens:
            The path of the distribution of citizens.

        classes:
            The number of criminality classes.

        recruitment:
            The recruitment rate per unit of mean criminality.

        retirement:
            The retirement rate.

        share:
            The share of new recruits that join every efficacy class.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        citizens: Role,
        classes: Annotated[int, RealSet.open(0, oo)] = 5,
        recruitment: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        retirement: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        share: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.citizens = citizens
        self.classes = classes
        self.recruitment = recruitment
        self.retirement = retirement
        self.share = share

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the recruitment less the retirement of the security forces as the rate of their density.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(f'{self.target}.x'), rate=self._get_rate(context)),
        ]

    def _get_rate(self, s: SimpleNamespace) -> Expression:
        """Return the recruitment of security agents, less the retirement.

        The recruitment is in proportion to the mean criminality. The criminality is that of the citizens.
        """
        security, citizens = s.get_value(self.target), s.get_value(self.citizens)
        criminality = moment(citizens.x, 1, criminality_grid(int(self.classes)), normalized=True)
        return s.get_value('recruitment') * criminality * s.get_value('share') - s.get_value('retirement') * security.x


def mean_criminality(s: SimpleNamespace, criminality: npt.NDArray[np.float64]) -> Expression:
    """Return the mean criminality of a distribution of citizens.

    Args:
        s:
            The namespace of one member of the distribution.

        criminality:
            The criminality of every class.

    Returns:
        mean:
            The normalized first moment.
    """
    return moment(s.x, 1, criminality, normalized=True)


def criminal_fraction(s: SimpleNamespace, criminality: npt.NDArray[np.float64]) -> Expression:
    """Return the fraction of citizens whose criminality is at least one half.

    Args:
        s:
            The namespace of one member of the distribution.

        criminality:
            The criminality of every class.

    Returns:
        fraction:
            The moment of the indicator of the criminal classes, divided by the density.
    """
    return moment(s.x, 1, (criminality >= CRIMINAL_THRESHOLD).astype(float), normalized=True)


def security_density(s: SimpleNamespace, forces: int) -> Expression:
    """Return the density of the security forces.

    Args:
        s:
            The namespace of one member of the distribution of the security forces.

        forces:
            The number of efficacy classes.

    Returns:
        density:
            The order-0 moment.
    """
    return moment(s.x, 0, np.arange(forces, dtype=float))


def criminality_observables(classes: int, forces: int) -> list[Observable]:
    """Return the mean criminality, the criminal fraction, and the security density.

    The density is that of the security forces of the system.

    Args:
        classes:
            The number of criminality classes.

        forces:
            The number of efficacy classes of the security forces.

    Returns:
        observables:
            The observables, each reading the moments of a distribution.
    """
    criminality = criminality_grid(classes)
    return [
        Observable('mean_criminality', partial(mean_criminality, criminality=criminality), group='citizens'),
        Observable('criminal_fraction', partial(criminal_fraction, criminality=criminality), group='citizens'),
        Observable('security_forces', partial(security_density, forces=forces), group='security'),
    ]


class CriminalitySystem(BaseSystem):
    """The kinetic system of criminality in a society.

    It includes the security forces that act against it. Citizens are a distribution over criminality classes and
    security agents a distribution over efficacy classes, held by site groups on lattices of the classes. Encounters
    between citizens spread crime when it attracts more than honesty redeems, encounters with security agents move
    criminal citizens toward honesty, a micro-scale action, and the security forces grow in proportion to the mean
    criminality, a macro-scale action that reads a moment of the citizens. The security forces grow while crime is high,
    crime recedes, and the forces retire, so crime and security oscillate toward a balance where some crime persists.

    The system has the distributions `citizens` and `security` and the interactions `contagion`, `deterrence`, and
    `recruitment`. Its standard observables are the mean criminality, the criminal fraction, and the density of the
    security forces.

    Args:
        classes:
            The number of criminality classes.

        forces:
            The number of efficacy classes of the security forces.

        criminals:
            The initial fraction of citizens in the most criminal class, the others being honest.

        security:
            The initial density of the security forces, spread evenly over their efficacy classes.

        attraction:
            The probability that a citizen who meets a more criminal one moves one class up.

        redemption:
            The probability that a citizen who meets a more honest one moves one class down.

        deterrence:
            The rate at which the most effective agents deter a criminal citizen.

        recruitment:
            The recruitment rate of security agents per unit of mean criminality.

        retirement:
            The retirement rate of security agents.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Bellomo et al. 2017
        - Bellomo, Colasuonno, Knopoff, and Soler 2015
    """

    _topics = ('criminality', 'security', 'kinetic', 'distribution')

    @staticmethod
    def _get_sizes_of(system: System) -> tuple[int, int]:
        """Return the number of criminality classes and of efficacy classes of a system."""
        sizes = {item.label: int(item.n_members or np.size(getattr(item, 'x', ()))) for item in system.components[:2]}
        return sizes['citizens'], sizes['security']

    def __init__(
        self,
        *,
        classes: int = 5,
        forces: int = 3,
        criminals: float = 0.2,
        security: float = 0.05,
        attraction: float = 0.3,
        redemption: float = 0.1,
        deterrence: float = 2.0,
        recruitment: float = 0.5,
        retirement: float = 0.1,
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
        self.classes = classes
        self.forces = forces
        self.criminals = criminals
        self.security = security
        self.attraction = attraction
        self.redemption = redemption
        self.deterrence = deterrence
        self.recruitment = recruitment
        self.retirement = retirement

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        citizens = np.zeros(self.classes)
        citizens[0], citizens[-1] = 1.0 - self.criminals, self.criminals
        system = System(
            self.label,
            components=[
                ActivityDensityElement('citizens', x=citizens, space=LatticeSpace(self.classes, boundary='fixed')),
                ActivityDensityElement(
                    'security',
                    x=np.full(self.forces, self.security / self.forces),
                    space=LatticeSpace(self.forces, boundary='fixed'),
                ),
                CriminalContagionInteraction(
                    'contagion',
                    candidate='citizens',
                    field='citizens',
                    classes=self.classes,
                    attraction=self.attraction,
                    redemption=self.redemption,
                ),
                DeterrenceInteraction(
                    'deterrence',
                    candidate='citizens',
                    field='security',
                    classes=self.classes,
                    forces=self.forces,
                    deterrence=self.deterrence,
                ),
                RecruitmentInteraction(
                    'recruitment',
                    target='security',
                    citizens='citizens',
                    classes=self.classes,
                    recruitment=self.recruitment,
                    retirement=self.retirement,
                    share=np.full(self.forces, 1.0 / self.forces),
                ),
            ],
            space=LatticeSpace(self.classes, boundary='fixed'),
        )
        if self.observables:
            return system
        return system.set_params(observables=tuple(criminality_observables(*CriminalitySystem._get_sizes_of(system))))


SYSTEM = 'criminality'

# The distributions have no spatial view that shows the balance, so the views are the two series over the run.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/mean_criminality', name='mean criminality', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/security_forces', name='security forces', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = CriminalitySystem()
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.5)

# %%
# The cycle of crime and security
# -------------------------------
# Recruitment reads the mean criminality, a moment of the citizens, so the security forces lag behind crime. The path
# in the plane of mean criminality and security forces should spiral into the balance, and without deterrence and
# recruitment crime should spread through most of the society.

unchecked = CriminalitySystem(deterrence=0.0, recruitment=0.0).prepare().simulate(horizon=np.arange(201) * 0.5)
unchecked_criminality = unchecked.get_values('mean_criminality')
fig, (phase_axis, time_axis) = plt.subplots(1, 2, figsize=(10, 4))
phase_axis.plot(trajectory.get_values('mean_criminality'), trajectory.get_values('security_forces'))
phase_axis.plot(
    trajectory.get_values('mean_criminality')[0],
    trajectory.get_values('security_forces')[0],
    'o',
    label='start',
)
phase_axis.set_xlabel('mean criminality')
phase_axis.set_ylabel('density of security forces')
phase_axis.set_title('Crime and security spiral into a balance')
phase_axis.legend()
time_axis.plot(trajectory.times, trajectory.get_values('mean_criminality'), label='with security forces')
time_axis.plot(trajectory.times, unchecked_criminality, label='without deterrence or recruitment')
time_axis.set_xlabel('time')
time_axis.set_ylabel('mean criminality')
time_axis.set_title('Security forces hold crime down')
time_axis.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, security grows while crime is high and crime recedes, the
# macro-scale recruitment rules out the particle solver, and the recruitment holds the share of every efficacy class.
# The checks of `ActivityDensityElement`, the density of every class here, follow: it is a nonnegative element with
# one value per class of a lattice, and a negative value is rejected.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the run of a system with the seed 0, unless it holds a seed, until a time and every `dt` if given."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


check_system(CriminalitySystem())
responding = CriminalitySystem(random_state=0).prepare().simulate(horizon=_horizon(60, 2))
security = responding.get_values('security_forces')
assert security.max() > 5 * security[0]
assert responding.get_values('mean_criminality')[-1] < responding.get_values('mean_criminality')[0]
weak = CriminalitySystem(deterrence=0.0, recruitment=0.0, random_state=0).prepare().simulate(horizon=_horizon(60, 60))
assert weak.get_values('mean_criminality')[-1] > 0.5
issues = PassCompiler(solver=KineticSolver()).prepare(CriminalitySystem().prepare().system_).report_.errors
assert [issue.code for issue in issues] == ['solver-unsupported']
built = CriminalitySystem().prepare().system_
shares = np.asarray(built.get_params()['recruitment__share'])
assert shares.sum() == 1.0
shares[0] = 0.0
forces = built.set_params(recruitment__share=shares).prepare().simulate(horizon=5.0).get_values('security.x')
assert forces[-1][0] < forces[0][0]

element = ActivityDensityElement('a', x=0.5)
assert isinstance(element, NonnegativeElement)
assert element.get_params() == {'label': 'a', 'x': 0.5, 'n_members': None, 'space': None}
density = ActivityDensityElement('density', x=np.full(4, 0.25), space=LatticeSpace(4, boundary='fixed'))
decay = ReactionInteraction('decay', target='density', reactants={'x': 1}, k=1.0)
decayed = System(components=[density, decay]).prepare().simulate(horizon=np.arange(2.0))
np.testing.assert_allclose(decayed.get_lattice('density.x')[-1], np.full(4, 0.25 * np.exp(-1.0)), rtol=1e-4)
with expect_error(ValidationError):
    System(components=[ActivityDensityElement('a', x=-1.0)]).prepare()
