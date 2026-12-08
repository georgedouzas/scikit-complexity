"""Min-protein patterns.

The skeleton system has MinD and MinE cycling between the membrane and the cytosol.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType, SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from ....core.components.spaces import LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.types import Array, Observable, check_random_state
from ...general.dynamics import ReactionDiffusionSystem
from ...general.reactions import ReactionInteraction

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

    `simulate()` runs to time 400 in frames 4 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import MinProteinSkeletonSystem
        >>> values = MinProteinSkeletonSystem(n_sites=32, random_state=0).prepare().system_.elements[0].values
        >>> round(float(values['ce'].mean() + values['mde'].mean()), 6)
        120.0
    """

    _horizon = np.arange(101) * 4.0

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

    def _get_parameters(self) -> dict[str, object]:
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
                propensity=lambda s: (s.k_d + s.k_dd * s.target.md) * s.target.cdt,
                params={'k_d': RATES['k_d'], 'k_dd': RATES['k_dd']},
            ),
            ReactionInteraction(
                'recruitment',
                target='cell',
                reactants={'md': 1, 'ce': 1},
                products={'mde': 1},
                propensity=lambda s: s.k_de * s.target.md * s.target.ce,
                params={'k_de': RATES['k_de']},
            ),
            ReactionInteraction(
                'release',
                target='cell',
                reactants={'mde': 1},
                products={'cdd': 1, 'ce': 1},
                propensity=lambda s: s.k_off * s.target.mde,
                params={'k_off': RATES['k_off']},
            ),
            ReactionInteraction(
                'exchange',
                target='cell',
                reactants={'cdd': 1},
                products={'cdt': 1},
                propensity=lambda s: s.lam * s.target.cdd,
                params={'lam': RATES['lam']},
            ),
        ]

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the slow diffusion on the membrane and the fast diffusion in the cytosol."""
        membrane = {state: lambda s: s.Dm for state in ('md', 'mde')}
        cytosol = {state: lambda s: s.Dc for state in ('cdt', 'cdd', 'ce')}
        return {**membrane, **cytosol}
