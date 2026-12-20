"""Kinetic equations of gases and plasmas over position and velocity.

The equations live on the phase spaces of the core.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.general.kinetics import EncounterInteraction
from shared.physics.fields import AdvectionInteraction, PhaseSpaceDensityElement
from skcomplex.core.components.laws.utils import coordinate
from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver, SemiLagrangianSolver, StrangSplittingSolver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

VELOCITY_AXES = ('vx', 'vy')


KINETIC_SOLVER = StrangSplittingSolver(SemiLagrangianSolver(0.1), RungeKuttaSolver(dt=0.05), 0.1)


class GasDensityElement(PhaseSpaceDensityElement):
    """Phase space density of a gas, drawn as its density along position.

    Args:
        label:
            The label of the gas.

        x:
            The initial density, one nonnegative value per point or one for all.

        space:
            The phase space of the points, or `None` for one point.
    """

    _visual = ('image', {'moments': (0,)})


class BoltzmannEquationSystem(BaseSystem):
    """The Boltzmann equation of Maxwell molecules.

    The equation is over one position and two velocity axes.

    Free streaming moves a density wave along the periodic position axis, and binary collisions redistribute the density
    over the velocities at every position, by the fast spectral method. The system has the density `gas.x`.

    Args:
        positions:
            The number of positions.

        velocities:
            The number of points of each velocity axis.

        knudsen:
            The Knudsen number, the inverse of the collision frequency.

        half_width:
            The half-width of each velocity axis.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The solver of the problem: `'auto'` for the steps the system chooses, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bellomo et al. 2017
        - Mouhot and Pareschi 2006
    """

    _topics = ('field', 'kinetic', 'phase space', 'collisions', 'pde')

    @staticmethod
    def _get_plane_streaming(_: SimpleNamespace) -> list[Expression]:
        """Return the drift of free streaming over one position and two velocity axes."""
        return [coordinate('vx'), 0, 0]

    @staticmethod
    def _get_uniform_gas(
        positions: int,
        velocities: int,
        knudsen: float,
        half_width: float,
    ) -> tuple[PhaseSpaceDensityElement, float]:
        """Return a gas over one position and two velocity axes, and its collision rate.

        The gas has a density wave, and the rate is its collision frequency.
        """
        length = 2 * math.pi
        axes = [(name, velocities, -half_width, half_width, False) for name in VELOCITY_AXES]
        position = LatticeSpace((positions,), spacing=length / positions, discretization='finite-volume')
        space = PhaseSpace(position, axes).prepare()
        vx, vy = np.meshgrid(space.coordinates_['vx'], space.coordinates_['vy'], indexing='ij')
        x = np.arange(positions) * length / positions
        profile = np.exp(-(vx**2 + vy**2) / 2) / (2 * np.pi)
        values = np.multiply.outer(1.0 + 0.2 * np.sin(x), profile)
        return PhaseSpaceDensityElement('gas', x=values.ravel(), space=space), 1.0 / knudsen

    @staticmethod
    def _get_maxwell_molecules(_speed: object, _cosine: object) -> float:
        """Return the cross-section of Maxwell molecules in two velocity dimensions."""
        return 1 / (2 * math.pi)

    def __init__(
        self,
        *,
        positions: int = 8,
        velocities: int = 12,
        knudsen: float = 1.0,
        half_width: float = 6.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KINETIC_SOLVER,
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
        self.positions = positions
        self.velocities = velocities
        self.knudsen = knudsen
        self.half_width = half_width

    def _build_system(self) -> System:
        """Return the system of a density wave of Maxwell molecules over one position and two velocity axes."""
        gas, frequency = BoltzmannEquationSystem._get_uniform_gas(
            self.positions,
            self.velocities,
            self.knudsen,
            self.half_width,
        )
        stream = AdvectionInteraction(
            'stream',
            target='gas',
            state='x',
            drift=BoltzmannEquationSystem._get_plane_streaming,
        )
        collide = EncounterInteraction(
            'collide',
            candidate='gas',
            cross_section=BoltzmannEquationSystem._get_maxwell_molecules,
            factor=lambda _: frequency,
        )
        return System(
            self.label,
            elements=[gas],
            interactions=[stream, collide],
        )
