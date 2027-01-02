"""
# Min-protein skeleton system

In the bacterium E. coli, the proteins MinD and MinE cycle between the cell membrane and the cytosol and form patterns
that mark the middle of the cell. MinD recruits more MinD and MinE to the membrane, and MinE detaches MinD again, while
the totals of both proteins stay fixed. The space-time image shows membrane MinD on a periodic line, one row per saved
step with the earliest at the top: after a uniform start, narrow bands of MinD travel along the line, meet head-on in
bright spots, and new bands leave every meeting point in the opposite directions.
"""

# %%
# The example builds `MinProteinSkeletonSystem` on a periodic line of length 100 with 128 sites, with the mean total
# densities 200 of MinD and 120 of MinE and 1% noise on membrane MinD. The class tunes the implicit `BDF` method with
# the exact Jacobian, since the fast cytosolic diffusion makes the system stiff. The default blueprint shows every state
# as a space-time image, with membrane MinD first.

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType, SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from shared.checks import check_system
from shared.general.dynamics import ReactionDiffusionSystem
from shared.general.reactions import ReactionInteraction
from skcomplex.analysis import stability
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Array, Observable, check_random_state

RATES = MappingProxyType({'Dm': 0.013, 'Dc': 60.0, 'k_d': 0.1, 'k_dd': 0.1, 'k_de': 0.5, 'k_off': 0.4, 'lam': 6.0})


MIN_PROTEIN_SKELETON_SOLVER = ScipyODESolver(method='BDF', jacobian='exact')


class MinProteinSkeletonSystem(ReactionDiffusionSystem):
    """The skeleton system of the Min proteins on a periodic line.

    It is a mass-conserving reaction-diffusion system.

    MinD and MinE cycle between the membrane, where they diffuse slowly, and the cytosol, where they diffuse fast, with
    the attachment and self-recruitment of MinD-ATP to the membrane, `(k_d + k_dd md) cdt`, the recruitment of MinE by
    membrane MinD, `k_de md ce`, the dissociation of MinDE complexes, `k_off mde`, which releases MinD-ADP and MinE to
    the cytosol, and the nucleotide exchange `lam cdd` from MinD-ADP to MinD-ATP. The reactions conserve the totals of
    MinD and MinE, so only diffusion moves mass, and the local reactive equilibria map the dynamics onto conserved
    fields with nonreciprocal cross-diffusion (Brauns and Marchetti, App. F). With the default totals, the uniform state
    is unstable to an oscillatory band of wavelengths near 17, and narrow bands of membrane MinD travel along the line
    and meet head-on. The fast cytosolic diffusion and the fast recruitment make the system stiff, so the catalog
    registers the implicit `BDF` method with the exact Jacobian. The system has the membrane fields `cell.md` and
    `cell.mde` and the cytosolic fields `cell.cdt`, `cell.cdd`, and `cell.ce`.

    Args:
        n_sites:
            The number of sites of the periodic line.

        length:
            The length of the line.

        total_D:
            The mean total density of MinD.

        total_E:
            The mean total density of MinE.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the 1% noise that moves MinD between the membrane and the cytosol.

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
        - Brauns and Marchetti 2024
        - Halatek and Frey 2018
        - Huang, Meir, and Wingreen 2003
    """

    _topics = ('field', 'min proteins', 'mass conserving', 'reaction-diffusion', 'traveling waves', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 128,
        length: float = 100.0,
        total_D: float = 200.0,
        total_E: float = 120.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = MIN_PROTEIN_SKELETON_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='cell',
            label=label,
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
        self.n_sites = n_sites
        self.length = length
        self.total_D = total_D
        self.total_E = total_E

    @staticmethod
    def _get_uniform_state(total_D: float, total_E: float) -> dict[str, float]:
        """Return the uniform steady state of the skeleton system.

        It has the totals of MinD and MinE.
        """

        def others(md: float) -> tuple[float, float, float, float]:
            mde = total_E * RATES['k_de'] * md / (RATES['k_off'] + RATES['k_de'] * md)
            return (
                mde,
                RATES['k_off'] * mde / (RATES['k_d'] + RATES['k_dd'] * md),
                RATES['k_off'] * mde / RATES['lam'],
                total_E - mde,
            )

        md = brentq(lambda md: md + sum(others(md)[:3]) - total_D, 0.0, total_D)
        mde, cdt, cdd, ce = others(md)
        return {'md': md, 'mde': mde, 'cdt': cdt, 'cdd': cdd, 'ce': ce}

    def _get_space(self) -> LatticeSpace:
        """Return the periodic line of the sites."""
        return LatticeSpace(self.n_sites, spacing=self.length / self.n_sites)

    def _get_states(self) -> dict[str, object]:
        """Return the uniform state with 1% of MinD moved between the cytosol and the membrane."""
        rng = check_random_state(self.random_state)
        uniform = self._get_uniform_state(self.total_D, self.total_E)
        values: dict[str, Array] = {name: np.full(self.n_sites, value) for name, value in uniform.items()}
        noise = 0.01 * uniform['md'] * rng.uniform(-1.0, 1.0, self.n_sites)
        values['md'] = values['md'] + noise
        values['cdt'] = values['cdt'] - noise
        return dict(values)

    def _get_constants(self) -> dict[str, object]:
        """Return the diffusivities."""
        return {'Dm': RATES['Dm'], 'Dc': RATES['Dc']}

    def _get_equation_interactions(self) -> list[ReactionInteraction]:
        """Return the attachment, the recruitment, the release, and the nucleotide exchange."""
        return [
            ReactionInteraction(
                'attachment',
                target='cell',
                reactants={'cdt': 1},
                products={'md': 1},
                propensity=lambda s: (s.get_value('k_d') + s.get_value('k_dd') * s.get_value('cell.md'))
                * s.get_value('cell.cdt'),
                constants={'k_d': RATES['k_d'], 'k_dd': RATES['k_dd']},
            ),
            ReactionInteraction(
                'recruitment',
                target='cell',
                reactants={'md': 1, 'ce': 1},
                products={'mde': 1},
                propensity=lambda s: s.get_value('k_de') * s.get_value('cell.md') * s.get_value('cell.ce'),
                constants={'k_de': RATES['k_de']},
            ),
            ReactionInteraction(
                'release',
                target='cell',
                reactants={'mde': 1},
                products={'cdd': 1, 'ce': 1},
                propensity=lambda s: s.get_value('k_off') * s.get_value('cell.mde'),
                constants={'k_off': RATES['k_off']},
            ),
            ReactionInteraction(
                'exchange',
                target='cell',
                reactants={'cdd': 1},
                products={'cdt': 1},
                propensity=lambda s: s.get_value('lam') * s.get_value('cell.cdd'),
                constants={'lam': RATES['lam']},
            ),
        ]

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the slow diffusion on the membrane and the fast diffusion in the cytosol."""
        membrane = {state: lambda s: s.Dm for state in ('md', 'mde')}
        cytosol = {state: lambda s: s.Dc for state in ('cdt', 'cdd', 'ce')}
        return {**membrane, **cytosol}


SYSTEM = 'min_protein_skeleton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = (
    MinProteinSkeletonSystem(solver=ScipyODESolver(method='BDF', jacobian='exact'), random_state=0)
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101) * 4, observers=[observer])
)

# %%
# Oscillatory instability and conservation
# ----------------------------------------
# The reactions only move proteins between states, so the totals `md + mde + cdt + cdd` of MinD and `mde + ce` of
# MinE should stay at their initial values. The uniform steady state is unstable in a band of long waves whose modes
# also turn, which is the oscillatory instability of the Min system (Brauns and Marchetti, App. F): the dispersion
# relation of the linearised laws should show positive growth rates with nonzero frequencies.

trajectory = simulation
mind_total = sum(trajectory.get_values(f'cell.{name}') for name in ('md', 'mde', 'cdt', 'cdd')).sum(axis=1)
mine_total = sum(trajectory.get_values(f'cell.{name}') for name in ('mde', 'ce')).sum(axis=1)
relation = stability(MinProteinSkeletonSystem(n_sites=512, length=400.0, random_state=0), kind='dispersion')
order = np.argsort(relation.magnitudes)

fig, (rates, totals) = plt.subplots(1, 2, figsize=(10, 4))
rates.plot(relation.magnitudes[order], relation.growth_rates[order], label='growth rate')
rates.plot(relation.magnitudes[order], np.abs(relation.frequencies[order]), '--', label='|frequency|')
rates.axhline(0.0, color='gray', linewidth=0.8)
rates.set_xlim(0, 1.0)
rates.set_ylim(-0.2, 0.2)
rates.set_xlabel('wavenumber q')
rates.set_ylabel('rate (1/s)')
rates.set_title('An oscillatory band of long waves is unstable')
rates.legend()
totals.plot(trajectory.times, mind_total / mind_total[0] - 1, label='MinD')
totals.plot(trajectory.times, mine_total / mine_total[0] - 1, label='MinE')
totals.set_xlabel('time (s)')
totals.set_ylabel('relative change of the total')
totals.set_title('Both proteins are conserved')
totals.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Min proteins form waves.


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


check_system(MinProteinSkeletonSystem(n_sites=512, length=400.0, random_state=0))

# The Min skeleton system conserves MinD and MinE while an oscillatory instability forms bands.
system = MinProteinSkeletonSystem(n_sites=64, random_state=0).prepare().system_
relation = stability(system, kind='dispersion')
unstable = relation.growth_rates > 0
assert unstable.any()
assert np.abs(relation.frequencies[unstable]).max() > 0.01
trajectory = _run_with_solver(system, 200, 10.0, ScipyODESolver(method='BDF', jacobian='exact'))
states = {name: trajectory.get_values(f'cell.{name}') for name in ('md', 'mde', 'cdt', 'cdd', 'ce')}
total_d = (states['md'] + states['mde'] + states['cdt'] + states['cdd']).sum(axis=1)
total_e = (states['mde'] + states['ce']).sum(axis=1)
np.testing.assert_allclose(total_d, total_d[0], rtol=1e-6)
np.testing.assert_allclose(total_e, total_e[0], rtol=1e-6)
assert np.ptp(states['md'][-1]) > 2 * states['md'][0].mean()
