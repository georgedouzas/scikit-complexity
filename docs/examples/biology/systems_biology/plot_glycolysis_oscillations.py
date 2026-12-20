"""
# Glycolysis oscillations

The glycolysis of a yeast extract fed with glucose in a flow reactor oscillates: NADH and every other metabolite rise
and fall with a period of minutes, driven by the feedback of ATP and AMP on phosphofructokinase.
"""

# %%
# The example builds `GlycolysisOscillationsSystem` with the parameters of Nielsen et al. (1998), and the observer saves
# every third frame with the default blueprint, whose primary view is the time series of the metabolites.

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType, SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

CONCENTRATIONS = MappingProxyType(
    {
        'ATP': 4.49064,
        'ADP': 0.108367,
        'AMP': 0.00261149,
        'GLC': 0.0112817,
        'F6P': 0.65939,
        'FBP': 0.00770135,
        'GAP': 0.00190919,
        'NAD': 3.62057,
        'NADH': 0.616118,
        'DPG': 0.299109,
        'PEP': 0.0021125,
        'PYR': 0.00422702,
        'ACA': 0.0738334,
        'EtOH': 0.33981,
        'P': 0.0,
    },
)


CONSTANTS = MappingProxyType(
    {
        'V1': 0.5,
        'K1GLC': 0.1,
        'K1ATP': 0.063,
        'V2': 1.5,
        'K2': 0.0016,
        'k2': 0.017,
        'K2ATP': 0.01,
        'k3f': 1.0,
        'k3b': 50.0,
        'V4': 10.0,
        'K4GAP': 1.0,
        'K4NAD': 1.0,
        'k5f': 1.0,
        'k5b': 0.5,
        'V6': 10.0,
        'K6PEP': 0.2,
        'K6ADP': 0.3,
        'V7': 2.0,
        'K7PYR': 0.3,
        'k8f': 1.0,
        'k8b': 0.000143,
        'k9f': 10.0,
        'k9b': 10.0,
        'k10': 0.05,
        'flow': 0.011,
    },
)


FEEDS = MappingProxyType({'ATP': 3.5, 'ADP': 1.1, 'NADH': 0.24, 'NAD': 4.0, 'GLC': 50.0})


class GlycolysisInteraction(Interaction):
    """Yeast glycolysis in a flow reactor, the fifteen metabolites of the model of Nielsen and coworkers.

    The model of Nielsen, Sørensen, Hynne, and Busse (1998), BioModels BIOMD0000000042, follows glucose `GLC` through
    hexokinase, phosphofructokinase with its inhibition by the ratio of `ATP` to `AMP`, aldolase, glyceraldehyde
    phosphate dehydrogenase, phosphoglycerate kinase, pyruvate kinase, pyruvate decarboxylase, alcohol dehydrogenase,
    adenylate kinase, and a glycerol branch to `P`. The reactor is fed with `ATP`, `ADP`, `NADH`, `NAD`, and glucose
    at fixed concentrations and washed out at the rate `flow`. The concentrations, in mM, are values of the target,
    such as `Element('extract', values=CONCENTRATIONS)`, and the rate constants, in mM and per minute, are parameters
    of the interaction, such as `params=CONSTANTS`, both named as in the source.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cell extract.

        params:
            The rate constants and the flow by name, or `None` for none.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, params: Mapping[str, object] | None = None) -> None:
        super().__init__(label, params=params)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the metabolites, the reactions of glycolysis and the exchange with the feed.

        Args:
            context:
                The namespace of the interaction, with its rate constants and the cell extract.
        """
        super()._prepare(context)
        constants = {name: vars(context)[name] for name in self.params or {}}
        s = SimpleNamespace(**vars(context.target), **constants)
        v1 = s.V1 * s.ATP * s.GLC / ((s.K1GLC + s.GLC) * (s.K1ATP + s.ATP))
        inhibition = s.K2 * (1 + s.k2 * (s.ATP / s.AMP) ** 2)
        v2 = s.V2 * s.ATP * s.F6P**2 / ((inhibition + s.F6P**2) * (s.K2ATP + s.ATP))
        v3 = s.k3f * s.FBP - s.k3b * s.GAP**2
        v4 = s.V4 * s.NAD * s.GAP / ((s.K4GAP + s.GAP) * (s.K4NAD + s.NAD))
        v5 = s.k5f * s.DPG * s.ADP - s.k5b * s.PEP * s.ATP
        v6 = s.V6 * s.ADP * s.PEP / ((s.K6PEP + s.PEP) * (s.K6ADP + s.ADP))
        v7 = s.V7 * s.PYR / (s.K7PYR + s.PYR)
        v8 = s.k8f * s.NADH * s.ACA - s.k8b * s.NAD * s.EtOH
        v9 = s.k9f * s.AMP * s.ATP - s.k9b * s.ADP**2
        v10 = s.k10 * s.F6P
        reactions = {
            'ATP': -v1 - v2 + v5 + v6 - v9,
            'ADP': v1 + v2 - v5 - v6 + 2 * v9,
            'AMP': -v9,
            'GLC': -v1,
            'F6P': v1 - v2 - v10,
            'FBP': v2 - v3,
            'GAP': 2 * v3 - v4,
            'NAD': -v4 + v8,
            'NADH': v4 - v8,
            'DPG': v4 - v5,
            'PEP': v5 - v6,
            'PYR': v6 - v7,
            'ACA': v7 - v8,
            'EtOH': v8,
            'P': v10,
        }
        laws: list[BaseLaw] = []
        for name, rate in reactions.items():
            state = getattr(s, name)
            exchange = s.flow * (FEEDS.get(name, 0.0) - state)
            laws.append(RateLaw(state, rate + exchange))
        self.laws_ = laws


class GlycolysisOscillationsSystem(BaseSystem):
    """The glycolysis of a yeast extract in a flow reactor.

    Its NADH oscillates with a period of minutes.

    The model of Nielsen et al. (1998), BioModels BIOMD0000000042, has fifteen metabolites, the inhibition of
    phosphofructokinase by `ATP` and its activation by `AMP`, and the exchange with the feed of the reactor at the rate
    `flow`. With the published parameters the reactor settles on sustained oscillations of `NADH` and of all the other
    metabolites. Raman (2021, exercise 5.7) varies `V4`, `K4GAP`, `K4NAD`, `k8f`, and `k8b` by half to study their
    effect on `NAD` and `NADH`. The system has the concentrations `extract.<metabolite>`, such as `extract.NADH`, in mM.

    Args:
        flow:
            The flow rate of the reactor, per minute.

        V4:
            The largest rate of glyceraldehyde phosphate dehydrogenase, in mM per minute.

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
        - Nielsen et al. 1998
        - Raman 2021
    """

    _topics = ('glycolysis', 'metabolic oscillations', 'nadh', 'biomodels', 'ode')

    def __init__(
        self,
        *,
        flow: float = 0.011,
        V4: float = 10.0,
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
        self.flow = flow
        self.V4 = V4

    def _build_system(self) -> System:
        """Return the system of the glycolysis of a yeast extract in a flow reactor."""
        extract = Element('extract', values=CONCENTRATIONS)
        glycolysis = GlycolysisInteraction(
            'glycolysis',
            target='extract',
            params={**CONSTANTS, 'flow': self.flow, 'V4': self.V4},
        )
        return System(self.label, elements=[extract], interactions=[glycolysis])


SYSTEM = 'glycolysis_oscillations'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = GlycolysisOscillationsSystem().prepare().simulate(horizon=np.arange(601) * 0.5, observers=[observer])

# %%
# Effect of the dehydrogenase
# ---------------------------
# Raman (2021, exercise 5.7) changes `V4` by half. The oscillation of NADH should change in level and amplitude, while
# the nicotinamide pool `NAD + NADH` tends to the feed of 4.24 mM in every case.

fig, (nadh, pool) = plt.subplots(1, 2, figsize=(11, 4.5))
for v4 in (5.0, 10.0, 15.0):
    run = GlycolysisOscillationsSystem(V4=v4).prepare().simulate(horizon=np.arange(601) * 0.5)
    nadh.plot(run.times, run.get_values('extract.NADH'), label=f'V4 = {v4}')
    pool.plot(run.times, run.get_values('extract.NAD') + run.get_values('extract.NADH'), label=f'V4 = {v4}')
nadh.set_xlabel('time (min)')
nadh.set_ylabel('NADH (mM)')
nadh.set_title('NADH oscillations')
nadh.legend()
pool.axhline(4.24, color='black', linestyle='--')
pool.set_xlabel('time (min)')
pool.set_ylabel('NAD + NADH (mM)')
pool.set_title('Nicotinamide pool')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and glycolysis oscillates while it keeps its nicotinamide
# pool.

SYSTEMS_PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-11)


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


check_system(GlycolysisOscillationsSystem())

# Test Nielsen et al.: NADH oscillates with a steady period, and `NAD + NADH` relaxes to the feed of 4.24 mM.
trajectory = _run_with_solver(GlycolysisOscillationsSystem(), until=600.0, dt=0.5, solver=SYSTEMS_PRECISE)
nadh = trajectory.get_values('extract.NADH')[600:]
peaks = np.flatnonzero((nadh[1:-1] > nadh[:-2]) & (nadh[1:-1] > nadh[2:]))
periods = np.diff(trajectory.times[600:][1:-1][peaks])
assert np.ptp(nadh) > 0.1
assert periods.std() < 0.05 * periods.mean()
pool = trajectory.get_values('extract.NAD') + trajectory.get_values('extract.NADH')
assert abs(pool[-1] - 4.24) < abs(pool[0] - 4.24)
