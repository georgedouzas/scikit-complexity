"""Active gels.

Contractile cells drag a viscoelastic gel, whose velocity solves a force balance at every step.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import inverse_helmholtz, partial
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ..common.fields import AdvectionInteraction, DiffusivityInteraction

ACTIVE_VISCOELASTIC_GEL_SOLVER = RungeKuttaSolver(dt=0.005)


class ContractileGelSiteElement(Element):
    """Sites of a one-dimensional active viscoelastic gel.

    Every site has the density of contractile cells and the gel displacement.

    A site holds the density `c` of the cells and the displacement `u` of a Kelvin-Voigt gel of stiffness `E` and
    viscosity `eta`, with friction `gamma` against a rigid substrate. The cells exert the active stress
    `T0 c / (c + c_sat)`.

    Args:
        label:
            The label of the gel.

        c:
            The initial density of the cells, one value per site or one for all.

        u:
            The initial displacement of the gel, one value per site or one for all.

        gamma:
            The friction of the gel with the substrate.

        eta:
            The viscosity of the gel.

        E:
            The stiffness of the gel.

        T0:
            The largest active stress of the cells.

        c_sat:
            The density at which the active stress is half its largest value.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import ContractileGelSiteElement
        >>> ContractileGelSiteElement('site').T0
        4.0
    """

    def __init__(
        self,
        label: str,
        *,
        c: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        u: object = 0.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        eta: Annotated[float, RealSet.open(0, oo)] = 1.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        T0: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        c_sat: Annotated[float, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.c = c
        self.u = u
        self.gamma = gamma
        self.eta = eta
        self.E = E
        self.T0 = T0
        self.c_sat = c_sat


def _get_gel_velocity(s: SimpleNamespace) -> Expression:
    """Return the gel velocity.

    The velocity solves `(gamma - eta d_xx) v = d_x (E d_x u + T0 c / (c + c_sat))`.
    """
    stress = s.E * partial(s.u, 0) + s.T0 * s.c / (s.c + s.c_sat)
    velocity: Expression = inverse_helmholtz(-partial(stress, 0) / s.eta, sqrt(s.gamma / s.eta))
    return velocity


def _get_sites(values: np.ndarray) -> np.ndarray:
    """Return the values of every site, the observed field itself."""
    return np.array(values)


class ActiveViscoelasticGelSystem(BaseSystem):
    """A one-dimensional active viscoelastic gel.

    Contractile cells concentrate by dragging the gel.

    On a periodic line, the density `c` of the cells and the displacement `u` of a Kelvin-Voigt gel follow

        c_t + (v c)_x = D c_xx,    u_t = v,    (gamma - eta d_xx) v = d_x (E u_x + Ta(c)),

    with the active stress `Ta(c) = T0 c / (c + c_sat)`. The force balance holds at every step, as the modified
    Helmholtz inversion of the stress gradient with the screening `sqrt(gamma / eta)`. Without stiffness the uniform
    state loses stability at long wavelengths above the contractile threshold `c Ta'(c) > gamma D`, and the density
    concentrates into peaks. The source leaves the active stress open, and the saturating one keeps the peaks finite.
    The catalog entry streams the velocity as the observable `v`. The system has the density `gel.c` and the
    displacement `gel.u`.

    Args:
        n_sites:
            The number of sites.

        length:
            The length of the line.

        density:
            The mean density of the cells.

        perturbation:
            The standard deviation of the initial density around its mean.

        D:
            The diffusion coefficient of the cells.

        gamma:
            The friction of the gel with the substrate.

        eta:
            The viscosity of the gel.

        E:
            The stiffness of the gel.

        T0:
            The largest active stress of the cells.

        c_sat:
            The density at which the active stress is half its largest value.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial density.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem: `'auto'` for Runge-Kutta steps of 0.005, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Brauns and Marchetti 2024
        - arXiv:2306.08868

    Examples:
        >>> from skcomplex.systems.physics.active_matter import ActiveViscoelasticGelSystem
        >>> ActiveViscoelasticGelSystem(n_sites=16).prepare().system_.elements[0].eta
        1.0
    """

    _topics = ('active gel', 'contractile', 'viscoelastic', 'field', 'inversion', 'pattern formation', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 128,
        length: float = 10.0,
        density: float = 1.0,
        perturbation: float = 0.01,
        D: float = 0.1,
        gamma: float = 1.0,
        eta: float = 1.0,
        E: float = 0.1,
        T0: float = 4.0,
        c_sat: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 30.0,
        dt: float | None = 0.1,
        observables: Sequence[Observable] = (Observable('v', _get_gel_velocity, group='gel', kind=_get_sites),),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = ACTIVE_VISCOELASTIC_GEL_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_sites = n_sites
        self.length = length
        self.density = density
        self.perturbation = perturbation
        self.D = D
        self.gamma = gamma
        self.eta = eta
        self.E = E
        self.T0 = T0
        self.c_sat = c_sat

    @staticmethod
    def _transport(s: SimpleNamespace) -> Expression:
        """Return the velocity of a site of the target gel."""
        return _get_gel_velocity(s.target)

    def _prepare(self, context: None = None) -> None:
        """Set the system of contractile cells that concentrate by dragging the gel.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        gel = ContractileGelSiteElement(
            'gel',
            c=self.density + self.perturbation * rng.standard_normal(self.n_sites),
            u=0.0,
            gamma=self.gamma,
            eta=self.eta,
            E=self.E,
            T0=self.T0,
            c_sat=self.c_sat,
            space=LatticeSpace(self.n_sites, spacing=self.length / self.n_sites),
        )
        transport = AdvectionInteraction(
            'transport',
            target='gel',
            state='c',
            drift=self._transport,
        )
        diffusion = DiffusivityInteraction('diffusion', target='gel', state='c', coefficient=self.D)
        displacement = Interaction(
            'displacement',
            roles={'target': 'gel'},
            laws=lambda s: [RateLaw(s.target.u.diff(s.t), self._transport(s))],
        )
        self.system_ = System(
            self.label,
            elements=[gel],
            interactions=[transport, diffusion, displacement],
        )
