"""
# Oncolytic virus and dendritic cells

The virus infects and lyses most of the tumour within days, but the T cells that the injected dendritic cells raise
dilute the infection, and the tumour regrows past its initial volume.
"""

# %%
# The example builds `OncolyticVirusDendriticSystem` with the rates of virus and dendritic cells from the book of
# Padmanabhan, Meskin, and Al Moustafa (2021) and a tumour of 60 mm³, and runs for 20 days with its tuned stiff solver.
# The virions and the T cells number in the billions and millions, so the blueprint shows only the uninfected and
# infected tumour volumes, in one time series view over the whole run.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

ONCOLYTIC_VIRUS_DENDRITIC_SOLVER = ScipyODESolver(method='LSODA')


class OncolyticVirusDendriticElement(Element):
    """Tumour cells, an oncolytic adenovirus, T cells, and dendritic cells.

    The T cells are activated and naive, and the dendritic cells are injected.

    The uninfected cells grow at the rate `r1` and the virus infects them at the rate `alpha AU V / Atot`, where
    `Atot = AU + AV + E + EN`. Activated T cells kill both kinds of tumour cells at the rate
    `(a0 + a1 AV) E / Atot`. Infected cells lyse at the rate `a2` and release `r2` virions each. The infected cells,
    the naive T cells, and the dendritic cells activate T cells.

    The element holds the states and has no laws of its own. The interactions of `OncolyticVirusDendriticSystem` hold
    the constants.

    Args:
        label:
            The label of the tumour site.

        AU:
            The initial uninfected tumour volume.

        AV:
            The initial infected tumour volume.

        V:
            The initial number of virions.

        E:
            The initial number of activated T cells.

        EN:
            The initial number of naive T cells.

        D:
            The initial number of dendritic cells.
    """

    def __init__(
        self,
        label: str,
        *,
        AU: Annotated[float, RealSet.closed_open(0, oo)] = 60.0,
        AV: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        EN: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.AU = AU
        self.AV = AV
        self.V = V
        self.E = E
        self.EN = EN
        self.D = D


class OncolyticVirusDendriticSystem(BaseSystem):
    """A tumour treated with an oncolytic adenovirus and with dendritic cells.

    The adenovirus expresses immune signals.

    The virus infects the uninfected cells at the rate `alpha AU V / Atot`, where `Atot = AU + AV + E + EN`, the
    infected cells lyse and release virions, and the T cells that the infected and the dendritic cells activate kill
    both kinds of tumour cells. Volumes are in mm³, virions and cells are counts, and time is in days. The virus and the
    dendritic cells are given at the constant rates of the book. The book gives no values for the kill rate `a0`
    independent of the virus and the activation rate `m` of naive T cells, so both default to 0. The virus at the book's
    rate clears the tumour within days, while the dendritic cells, by raising the number of T cells in `Atot`, dilute
    the infection and let the tumour regrow. The system has the tumour volumes `site.AU` and `site.AV`, the virions
    `site.V`, the activated and naive T cells `site.E` and `site.EN`, and the dendritic cells `site.D`.

    Args:
        AU:
            The initial uninfected tumour volume, in mm³.

        uv:
            The infusion rate of virions, per day.

        ud:
            The injection rate of dendritic cells, per day.

        a0:
            The kill rate of T cells that does not depend on the virus, per day.

        m:
            The activation rate of naive T cells, per day.

        a5:
            The recruitment rate of naive T cells by infected cells, per day.

        r1:
            The growth rate of uninfected cells.

        alpha:
            The infection rate.

        a1:
            The kill rate of T cells per infected cell.

        a2:
            The lysis rate of infected cells.

        r2:
            The number of virions released per lysed cell.

        du1:
            The decay rate of virions.

        a3:
            The activation rate of T cells by infected cells.

        a4:
            The activation rate of T cells by dendritic cells.

        d1:
            The death rate of activated T cells.

        d2:
            The death rate of naive T cells.

        du2:
            The decay rate of dendritic cells.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Wares et al. 2015
    """

    _topics = ('virotherapy', 'immunotherapy', 'dendritic cells', 'ode')

    def __init__(
        self,
        *,
        AU: float = 60.0,
        uv: float = 2500000000.0,
        ud: float = 1000000.0,
        a0: float = 0.0,
        m: float = 0.0,
        a5: float = 0.22,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.3198,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.00100854,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 5.954e-07,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 3500.0,
        du1: Annotated[float, RealSet.closed_open(0, oo)] = 2.3,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 1.6984,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 4.6754,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.35,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.35,
        du2: Annotated[float, RealSet.closed_open(0, oo)] = 0.35,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ONCOLYTIC_VIRUS_DENDRITIC_SOLVER,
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
        self.uv = uv
        self.ud = ud
        self.a0 = a0
        self.m = m
        self.a5 = a5
        self.r1 = r1
        self.alpha = alpha
        self.a1 = a1
        self.a2 = a2
        self.r2 = r2
        self.du1 = du1
        self.a3 = a3
        self.a4 = a4
        self.d1 = d1
        self.d2 = d2
        self.du2 = du2

    def _build_system(self) -> System:
        """Return the system of a tumour treated with an oncolytic adenovirus."""
        site = OncolyticVirusDendriticElement(
            'site',
            AU=self.AU,
        )
        interactions = [
            Interaction(
                'tumour_growth',
                constants={'r1': self.r1},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.AU'), rate=s.get_value('r1') * s.get_value('site.AU')),
                ],
            ),
            ReactionInteraction(
                'infection',
                target='site',
                reactants={'AU': 1},
                products={'AV': 1},
                modifiers={'V': 1},
                constants={'alpha': self.alpha},
                propensity=lambda s: s.get_value('alpha')
                * s.get_value('site.AU')
                * s.get_value('site.V')
                / (s.get_value('site.AU') + s.get_value('site.AV') + s.get_value('site.E') + s.get_value('site.EN')),
            ),
            ReactionInteraction(
                'uninfected_kill',
                target='site',
                reactants={'AU': 1},
                modifiers={'E': 1},
                constants={'a0': self.a0, 'a1': self.a1},
                propensity=lambda s: (s.get_value('a0') + s.get_value('a1') * s.get_value('site.AV'))
                * s.get_value('site.E')
                / (s.get_value('site.AU') + s.get_value('site.AV') + s.get_value('site.E') + s.get_value('site.EN'))
                * s.get_value('site.AU'),
            ),
            ReactionInteraction(
                'infected_kill',
                target='site',
                reactants={'AV': 1},
                modifiers={'E': 1},
                propensity=lambda s: (
                    s.get_value('uninfected_kill.a0') + s.get_value('uninfected_kill.a1') * s.get_value('site.AV')
                )
                * s.get_value('site.E')
                / (s.get_value('site.AU') + s.get_value('site.AV') + s.get_value('site.E') + s.get_value('site.EN'))
                * s.get_value('site.AV'),
            ),
            ReactionInteraction(
                'lysis',
                target='site',
                reactants={'AV': 1},
                k=self.a2,
            ),
            Interaction(
                'virus_release',
                constants={'r2': self.r2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.V'),
                        rate=s.get_value('r2') * s.get_value('lysis.k') * s.get_value('site.AV'),
                    ),
                ],
            ),
            DosingInteraction('virus_injection', target='site', state='V', dose=self.uv),
            ReactionInteraction(
                'virus_clearance',
                target='site',
                reactants={'V': 1},
                k=self.du1,
            ),
            Interaction(
                'effector_recruitment',
                constants={'a3': self.a3},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.E'), rate=s.get_value('a3') * s.get_value('site.AV')),
                ],
            ),
            Interaction(
                'naive_activation',
                constants={'m': self.m},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.E'), rate=s.get_value('m') * s.get_value('site.EN')),
                ],
            ),
            Interaction(
                'dendritic_activation',
                constants={'a4': self.a4},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.E'), rate=s.get_value('a4') * s.get_value('site.D')),
                ],
            ),
            ReactionInteraction(
                'effector_death',
                target='site',
                reactants={'E': 1},
                k=self.d1,
            ),
            Interaction(
                'naive_recruitment',
                constants={'a5': self.a5},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.EN'), rate=s.get_value('a5') * s.get_value('site.AV')),
                ],
            ),
            ReactionInteraction(
                'naive_death',
                target='site',
                reactants={'EN': 1},
                k=self.d2,
            ),
            DosingInteraction('dendritic_injection', target='site', state='D', dose=self.ud),
            ReactionInteraction(
                'dendritic_clearance',
                target='site',
                reactants={'D': 1},
                k=self.du2,
            ),
        ]
        return System(
            self.label,
            components=[site, *interactions],
        )


SYSTEM = 'oncolytic_virus_dendritic'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
volumes = rrb.TimeSeriesView(
    origin='/',
    contents=['/site/AU', '/site/AV'],
    name='tumour volumes',
    defaults=[rr.SeriesLines.from_fields(widths=2.5)],
    axis_x=rrb.TimeAxis(view_range=whole_run),
)
blueprint = rrb.Blueprint(
    volumes,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = OncolyticVirusDendriticSystem().prepare().system_
solver = ScipyODESolver(method='LSODA')
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# Each therapy alone and both together
# ------------------------------------
# Untreated, the tumour grows as `60 exp(r1 t)`. The virus alone clears it. Dendritic cells alone do nothing, since
# the T cells kill only through the infected cells when `a0 = 0`. With both, the tumour should first fall with the
# virus alone and then regrow, because the T cells raise the total `Atot` that divides the infection.

arms = {
    'untreated': OncolyticVirusDendriticSystem(uv=0.0, ud=0.0).prepare().system_,
    'virus alone': OncolyticVirusDendriticSystem(ud=0.0).prepare().system_,
    'both': system,
}
fig, (volume, cells) = plt.subplots(1, 2, figsize=(10, 4))
for name, arm in arms.items():
    trajectory = arm.set_params(solver=solver).prepare().simulate(horizon=np.arange(201) * 0.1)
    volume.semilogy(
        trajectory.times,
        (trajectory.get_values('site.AU') + trajectory.get_values('site.AV')).clip(1e-6),
        label=name,
    )
times = trajectory.times
volume.semilogy(times, 60 * np.exp(0.3198 * times), ':', color='black', label='60 exp(r1 t)')
volume.set_ylim(1e-6, 1e6)
volume.set_xlabel('time (days)')
volume.set_ylabel('tumour volume (mm³)')
volume.set_title('The virus clears the tumour, the T cells dilute it')
volume.legend()
cells.semilogy(times, trajectory.get_values('site.V'), label='virions')
cells.semilogy(times, trajectory.get_values('site.E'), label='activated T cells')
cells.set_xlabel('time (days)')
cells.set_ylabel('count')
cells.set_title('Virions and T cells under both therapies')
cells.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the untreated tumour grows exponentially, and the virus alone
# clears it.

check_system(OncolyticVirusDendriticSystem(solver=solver))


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


untreated = _run_optional_solver(OncolyticVirusDendriticSystem(uv=0.0, ud=0.0), until=20.0, dt=1.0, solver=STIFF)
assert np.allclose(untreated.get_values('site.AU'), 60.0 * np.exp(0.3198 * untreated.times), rtol=1e-5)
virus = _run_optional_solver(OncolyticVirusDendriticSystem(ud=0.0), until=20.0, dt=1.0, solver=STIFF)
assert virus.get_values('site.AU')[-1] + virus.get_values('site.AV')[-1] < 1e-6
