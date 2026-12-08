"""Charged particle systems.

The module holds a charge in the magnetic dipole field of a planet.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, sqrt

from ....core.components.elements import Element
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.mechanics import LagrangianInteraction


class DipoleChargeElement(Element):
    """Charge in the magnetic dipole field of a planet.

    The charge is at the position `(x, y, z)`, and its velocities are `x'`, `y'`, and `z'`.

    Args:
        label:
            The label of the charge.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate, along the dipole.

        values:
            Further values by name, such as initial velocities named with a prime, or `None`.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import DipoleChargeElement
        >>> DipoleChargeElement('charge', z=2.0).z
        2.0
    """

    _visual = ('bodies', {'positions': ('x', 'y', 'z'), 'trail': None, 'marks': [(0.0, 0.0, 0.0)]})

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        y: float = 0.0,
        z: float = 0.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x
        self.y = y
        self.z = z


class DipoleLorentzInteraction(LagrangianInteraction):
    """Motion of a charge in the magnetic dipole field of a planet.

    The motion is the Euler-Lagrange equations of `|x'|² / 2 + alpha (x y' - y x') / r³`, the kinetic energy and the
    coupling of the velocity to the vector potential of a dipole along the `z` axis, with the product `alpha` of the
    charge and the dipole moment, divided by the mass. It is a proton trapped in the radiation belts, a cosmic ray
    deflected by the Earth, or an electron in a magnetic bottle.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the charge.

        alpha:
            The product of the charge and the dipole moment, divided by the mass.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import DipoleLorentzInteraction
        >>> DipoleLorentzInteraction('lorentz', target='charge', alpha=2.0).alpha
        2.0
    """

    def __init__(self, label: str, *, target: Role, alpha: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the coordinates of the charge."""
        return [context.target.x, context.target.y, context.target.z]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian `|x'|² / 2 + alpha (x y' - y x') / r³` of the charge.

        Args:
            context:
                The namespace of the charge, the time `t`, and `alpha`.

            positions:
                The symbols of the coordinates.

            velocities:
                The symbols of the velocities.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        x, y, z = positions
        radius = sqrt(x**2 + y**2 + z**2)
        kinetic = sum(item**2 for item in velocities) / 2
        return kinetic + context.alpha * (x * velocities[1] - y * velocities[0]) / radius**3


class StormerProblemSystem(BaseSystem):
    """A charged particle moving in the magnetic dipole field of a planet.

    This is the Störmer problem.

    The charge follows the Euler-Lagrange equations of `|x'|² / 2 + alpha (x y' - y x') / r³`, the kinetic energy and
    the coupling of the velocity to the vector potential of the dipole, whose Lorentz force gives `x'' = 3 alpha z (y' z
    - z' y) / r⁵ - alpha y' / r³`, `y'' = -3 alpha z (x' z - z' x) / r⁵ + alpha x' / r³`, and `z'' = 3 alpha z (x' y -
    y' x) / r⁵`, with `alpha = q M / m` for a dipole of moment `M` along the `z` axis. The magnetic force does no work,
    so the speed is conserved, and the symmetry about the axis conserves `x y' - y x' + alpha (x² + y²) / r³`. Bounded
    orbits near the planet trace the radiation belts, and many of them are chaotic. The system has the coordinates
    `charge.x`, `charge.y`, and `charge.z`, and the velocities `charge.x'`, `charge.y'`, and `charge.z'`.

    `simulate()` runs to time 20 in frames 0.02 apart by default.

    Args:
        x:
            The initial first coordinate, in units of the planet's radius.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate, along the dipole.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

        vz:
            The initial third velocity.

        alpha:
            The product of the charge and the dipole moment, divided by the mass.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Störmer 1955
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import StormerProblemSystem
        >>> StormerProblemSystem(alpha=2.0).prepare().system_.interactions[0].alpha
        2.0
    """

    _horizon = np.arange(1001) * 0.02

    _topics = ('mechanics', 'ode', 'second order', 'magnetism', 'chaos', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 0.0,
        z: float = 0.0,
        vx: float = 0.0,
        vy: float = 0.1,
        vz: float = 0.1,
        alpha: float = 1.0,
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
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.alpha = alpha

    def _build_system(self) -> System:
        """Return the system of a charged particle moving in the magnetic dipole field of a planet."""
        charge = DipoleChargeElement(
            'charge',
            x=self.x,
            y=self.y,
            z=self.z,
            values={"x'": self.vx, "y'": self.vy, "z'": self.vz},
        )
        return System(
            self.label,
            elements=[charge],
            interactions=[DipoleLorentzInteraction('lorentz', target='charge', alpha=self.alpha)],
        )
