"""
# Hormone cascade amplifier

A hormone that reaches a liver cell starts a cascade of enzymes, each of which activates many molecules of the next:
the G protein switches on adenylate cyclase, which makes cyclic AMP, which activates protein kinase A, phosphorylase
kinase, and finally glycogen phosphorylase. The G protein switches itself off by hydrolysing its GTP, a timer that ends
the signal soon after the hormone is gone. The time series shows active phosphorylase: one tall, smooth pulse that
rises after the one-second hormone pulse and decays back to zero within the run.
"""

# %%
# The example builds `HormoneCascadeAmplifierSystem`: a hormone pulse of height 1 from `t = 1` to `t = 2`, the GTP
# hydrolysis rate `k_gtp = 0.5`, and the gains `alpha / beta` of 10, 50, 2, 10, and 10 of the five stages. The view
# shows the active phosphorylase over the whole run, and a second view shows the active G protein.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import SpeciesElement
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws.utils import pulse
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable

CASCADE_STAGES = ('adenylate_cyclase', 'camp', 'protein_kinase_a', 'phosphorylase_kinase', 'phosphorylase')


class GProteinElement(Element):
    """G protein activated by a hormone pulse and inactivated by its own GTPase.

    The GTPase is the timer that ends the signal.

    The active fraction follows `dg/dt = k_on H(t) (1 - g) - k_gtp g`, where the hormone `H(t)` is a rectangular pulse
    of height `hormone` from `start` for `width`. Once the hormone is gone, the signal ends after the time `1 / k_gtp`.

    The element holds the states and has no laws of its own. The interactions of `HormoneCascadeAmplifierSystem` hold
    the constants.

    Args:
        label:
            The label of the G protein.

        g:
            The initial active fraction.
    """

    def __init__(
        self,
        label: str,
        *,
        g: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.g = g


class HormoneCascadeAmplifierSystem(BaseSystem):
    """The adenylate cyclase cascade, which amplifies a hormone pulse.

    The G-protein timer ends the pulse.

    A hormone pulse activates the G protein, which activates adenylate cyclase, which makes cyclic AMP, which activates
    protein kinase A, phosphorylase kinase, and glycogen phosphorylase in turn (Konieczny et al. 4.4.3). Every stage is
    activated at the rate `alpha_i` times the active amount of the stage above it and inactivated at the rate `beta_i`,
    so the integral of every stage over the signal is the integral of the stage above it times the gain `alpha_i /
    beta_i`, and the cascade multiplies the integral of the G-protein signal by the product of the gains, 100,000 with
    the defaults. The G protein inactivates itself by GTP hydrolysis at the rate `k_gtp`, the timer of Konieczny et al.
    4.4.6, so blocking it, as cholera toxin does, prolongs the signal. The system has the active G protein `g_protein.g`
    and the active stages `adenylate_cyclase.x`, `camp.x`, `protein_kinase_a.x`, `phosphorylase_kinase.x`, and
    `phosphorylase.x`.

    Args:
        alpha:
            The activation rates of adenylate cyclase, cyclic AMP, protein kinase A, phosphorylase kinase, and
            phosphorylase.

        beta:
            The inactivation rates of the five stages.

        k_on:
            The activation rate of the G protein per unit of hormone.

        k_gtp:
            The rate of GTP hydrolysis of the G protein.

        hormone:
            The height of the hormone pulse.

        start:
            The time the hormone pulse starts.

        width:
            The duration of the hormone pulse.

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

    Raises:
        ValidationError:
            The activation and inactivation rates do not give one value per stage.

    References:
        - Konieczny et al. 2023
        - Heinrich, Neel, and Rapoport 2002
    """

    _topics = ('signalling', 'cascade', 'amplification', 'hormone', 'g protein', 'ode')

    def __init__(
        self,
        *,
        alpha: Sequence[float] = (10.0, 100.0, 1.0, 10.0, 10.0),
        beta: Sequence[float] = (1.0, 2.0, 0.5, 1.0, 1.0),
        k_on: float = 1.0,
        k_gtp: float = 0.5,
        hormone: float = 1.0,
        start: float = 1.0,
        width: float = 1.0,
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
        self.alpha = alpha
        self.beta = beta
        self.k_on = k_on
        self.k_gtp = k_gtp
        self.hormone = hormone
        self.start = start
        self.width = width

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if len(self.alpha) != len(CASCADE_STAGES) or len(self.beta) != len(CASCADE_STAGES):
            error_msg = (
                f'HormoneCascadeAmplifierSystem {self.label!r}: give one activation and one inactivation rate per '
                f'stage, {len(CASCADE_STAGES)} of each.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the adenylate cyclase cascade."""
        g_protein = GProteinElement('g_protein')
        stages = [SpeciesElement(label) for label in CASCADE_STAGES]
        upstreams = (('g_protein', 'g'), *((label, 'x') for label in CASCADE_STAGES[:-1]))
        activations = [
            ReactionInteraction(f'activation_of_{label}', products={(label, 'x'): 1}, modifiers={upstream: 1}, k=rate)
            for upstream, label, rate in zip(upstreams, CASCADE_STAGES, self.alpha, strict=True)
        ]
        inactivations = [
            ReactionInteraction(f'inactivation_of_{label}', reactants={(label, 'x'): 1}, k=rate)
            for label, rate in zip(CASCADE_STAGES, self.beta, strict=True)
        ]
        switching = [
            ReactionInteraction(
                'g_protein_activation',
                target='g_protein',
                products={'g': 1},
                constants={'start': self.start, 'width': self.width, 'hormone': self.hormone, 'k_on': self.k_on},
                propensity=lambda s: s.get_value('k_on')
                * pulse(s.get_value('time'), s.get_value('start'), s.get_value('width'), s.get_value('hormone'))
                * (1 - s.get_value('g_protein.g')),
            ),
            ReactionInteraction(
                'gtp_hydrolysis',
                target='g_protein',
                reactants={'g': 1},
                k=self.k_gtp,
            ),
        ]
        return System(
            self.label,
            components=[g_protein, *stages, *switching, *activations, *inactivations],
        )


SYSTEM = 'hormone_cascade_amplifier'
STAGES = ('g_protein', 'adenylate_cyclase', 'camp', 'protein_kinase_a', 'phosphorylase_kinase', 'phosphorylase')

# The views show the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.TimeSeriesView(origin='/phosphorylase/x', name='active phosphorylase', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/g_protein/g', name='active G protein', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    HormoneCascadeAmplifierSystem()
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(151) * 0.2, observers=[observer])
)

# %%
# Amplification and the G-protein timer
# -------------------------------------
# Every stage is activated in proportion to the stage above it and inactivated at a constant rate, so over the whole
# signal the integral of every stage is the integral of the stage above it times its gain `alpha / beta`. The integral
# of phosphorylase should be 100,000 times that of the G protein. Blocking the timer, as cholera toxin does by locking
# the G protein in its active state, is modelled by a ten times slower hydrolysis: the signal should last longer and
# reach a higher peak.

precise = ScipyODESolver(rtol=1e-9, atol=1e-12)
runs = {
    k_gtp: HormoneCascadeAmplifierSystem(k_gtp=k_gtp)
    .set_params(solver=precise)
    .prepare()
    .simulate(horizon=np.arange(1201) * 0.05)
    for k_gtp in (0.5, 0.05)
}
trajectory = runs[0.5]
integrals = [
    np.trapezoid(trajectory.get_values(f'{stage}.{"g" if stage == "g_protein" else "x"}'), trajectory.times)
    for stage in STAGES
]

fig, (stages, timer) = plt.subplots(1, 2, figsize=(10, 4))
stages.semilogy(range(len(STAGES)), integrals, 'o-', label='integral of the active form')
stages.semilogy(
    range(len(STAGES)),
    integrals[0] * np.cumprod([1, 10, 50, 2, 10, 10]),
    'k--',
    label='product of the gains',
)
stages.set_xticks(range(len(STAGES)), ['G', 'AC', 'cAMP', 'PKA', 'PhK', 'Ph'])
stages.set_xlabel('stage of the cascade')
stages.set_ylabel('integral over the signal')
stages.set_title(f'Amplification {integrals[-1] / integrals[0]:,.0f}')
stages.legend()
for k_gtp, label in [(0.5, 'k_gtp = 0.5'), (0.05, 'k_gtp = 0.05, toxin')]:
    timer.plot(runs[k_gtp].times, runs[k_gtp].get_values('phosphorylase.x'), label=label)
timer.set_xlabel('time')
timer.set_ylabel('active phosphorylase')
timer.set_title('A slower timer prolongs the signal')
timer.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cascade amplifies the hormone signal.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(HormoneCascadeAmplifierSystem())

# The cascade amplifies the G-protein signal by the product of the gains and the GTPase ends it.
runs = {}
for k_gtp in (0.5, 0.05):
    trajectory = _run_with_solver(
        HormoneCascadeAmplifierSystem(k_gtp=k_gtp),
        60.0,
        0.05,
        ScipyODESolver(rtol=1e-9, atol=1e-12),
    )
    runs[k_gtp] = (trajectory.times, trajectory.get_values('g_protein.g'), trajectory.get_values('phosphorylase.x'))
times, signal, output = runs[0.5]
gain = np.trapezoid(output, times) / np.trapezoid(signal, times)
assert np.allclose(gain, 10 * 50 * 2 * 10 * 10, rtol=1e-3, atol=0)
late = times >= 20.0
assert signal[late].max() < 1e-3 < runs[0.05][1][late].max()
assert runs[0.05][2].max() > 2 * output.max()
