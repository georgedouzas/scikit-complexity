"""Phase ordering.

A scalar order parameter relaxes in a double well, non-conserved and conserved.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.general.gradients import GradientInteraction
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SplitSolver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state


class PhaseFieldElement(Element):
    """Sites of a phase field.

    Every site holds the order parameter `phi` that free energies and noise move.

    Args:
        label:
            The label of the field.

        phi:
            The initial order parameter, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, phi: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.phi = phi


class LandauEnergyInteraction(GradientInteraction):
    """Gradient flow of a field `phi` in the Landau free energy of a double well.

    The energy has a cost of gradients.

    The free energy is `F = integral -phi^2 / 2 + phi^4 / 4 + kappa |grad phi|^2 / 2`. Its functional derivative is
    the chemical potential `mu = -phi + phi^3 - kappa laplacian(phi)`. A non-conserved field relaxes as `phi_t = -mu`,
    the Allen-Cahn equation of system A, and a conserved field as `phi_t = laplacian(mu)`, the Cahn-Hilliard equation of
    system B, whose total stays constant.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field.

        state:
            The name of the state of the field that holds the order parameter.

        kappa:
            The cost of gradients, the square of the width of the interfaces.

        conserved:
            Whether the order parameter is conserved.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'phi',
        kappa: Annotated[float, RealSet.open(0, oo)] = 1.0,
        conserved: bool = False,
    ) -> None:
        super().__init__(label, target=target, coordinates=state, variational=True, conserved=conserved)
        self.state = state
        self.kappa = kappa

    def _get_potential(self, namespace: SimpleNamespace) -> Expression:
        """Return the density `-phi^2 / 2 + phi^4 / 4 - kappa phi laplacian(phi) / 2`.

        The gradient term is taken by parts.

        Args:
            namespace:
                The namespace of the symbols the density can use.

        Returns:
            density:
                The density of the free energy.
        """
        phi = getattr(namespace.target, self.state)
        return -(phi**2) / 2 + phi**4 / 4 - namespace.kappa * phi * laplacian(phi) / 2


class AllenCahnSystem(BaseSystem):
    """The Allen-Cahn equation, System A.

    It is the non-conserved relaxation of an order parameter in a double well.

    The order parameter follows `phi_t = phi - phi^3 + kappa laplacian(phi)`, the gradient descent of the free energy
    density `-phi^2 / 2 + phi^4 / 4 + kappa |grad(phi)|^2 / 2`. From small noise, domains of `phi = 1` and `phi = -1`
    form and coarsen as their walls move by curvature, so their size grows as `t^(1/2)`. The mean of `phi` is not
    conserved, and a domain shrinks away instead of exchanging material with its neighbours. The system has the field
    `mixture.phi`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        length:
            The side of the domain.

        mean:
            The mean of the initial noise.

        kappa:
            The stiffness of the domain walls.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial noise of amplitude 0.05.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The solver of the problem: `'auto'` for exponential steps of 0.5, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Brauns and Marchetti 2024
        - Allen and Cahn 1979
        - Cahn and Hilliard 1958
        - Bray 1994
    """

    _topics = ('field', 'phase ordering', 'coarsening', 'system a', 'spectral', 'pde')

    @staticmethod
    def _get_ordering(
        label: str,
        *,
        shape: Sequence[int],
        length: float,
        mean: float,
        kappa: float,
        random_state: int | np.random.Generator | None,
        conserved: bool,
        step: float,
        temperature: float = 0.0,
    ) -> System:
        """Return a system of a label with a phase field that relaxes.

        The field starts from small noise around a mean, and exponential steps of a size solve it.

        A positive temperature adds the conserved thermal noise, on finite differences instead of the spectral lattice,
        and leaves the solver to the system.
        """
        shape = tuple(shape)
        rng = check_random_state(random_state)
        phi = mean + 0.05 * rng.uniform(-1.0, 1.0, shape)
        discretization = 'finite-difference' if temperature else 'spectral'
        space = LatticeSpace(shape, spacing=length / shape[0], discretization=discretization)
        interactions: list[BaseInteraction] = [
            LandauEnergyInteraction('energy', target='mixture', kappa=kappa, conserved=conserved),
        ]
        if temperature:
            noise = Interaction(
                'noise',
                roles={'target': 'mixture'},
                constants={'temperature': temperature},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('mixture.phi'),
                        noise=sqrt(2 * s.get_value('temperature')),
                        noise_params={'conserved': True},
                    ),
                ],
            )
            interactions.append(noise)
        return System(
            label,
            components=[PhaseFieldElement('mixture', phi=phi.ravel(), space=space), *interactions],
            solver='auto' if temperature else SplitSolver(method='etdrk4', dt=step),
        )

    def __init__(
        self,
        *,
        shape: Sequence[int] = (128, 128),
        length: float = 128.0,
        mean: float = 0.0,
        kappa: float = 1.0,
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
        self.shape = shape
        self.length = length
        self.mean = mean
        self.kappa = kappa

    def _build_system(self) -> System:
        """Return the system of a phase field that relaxes without conserving its mean."""
        return AllenCahnSystem._get_ordering(
            self.label,
            shape=self.shape,
            length=self.length,
            mean=self.mean,
            kappa=self.kappa,
            random_state=self.random_state,
            conserved=False,
            step=0.5,
        )
