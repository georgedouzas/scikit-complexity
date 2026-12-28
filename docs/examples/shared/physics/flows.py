"""Fluid dynamics systems.

The module covers incompressible flow, convection, turbulence, shocks, and shallow water.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from shared.physics.fields import AdvectionInteraction, DiffusivityInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import gradient, inverse_helmholtz
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.solvers import BaseSolver
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember, Role


class BoussinesqElement(Element):
    """Sites of Boussinesq convection, with the vorticity `omega` and the temperature departure `theta`.

    The units are those of the thermal diffusion time.

    The temperature `theta` is the departure from the linear profile between a hot bottom and a cold top, so
    `dtheta/dt + u . grad(theta) = w + laplacian(theta)` and
    `domega/dt + u . grad(omega) = Pr laplacian(omega) + Ra Pr dtheta/dx`. The advections, the diffusions, and the
    buoyancy are interactions of the system, which hold the Rayleigh number `Ra` and the Prandtl number `Pr` of the
    layer.

    Args:
        label:
            The label of the layer.

        omega:
            The initial vorticity, one value per site or one for all.

        theta:
            The initial temperature departure, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        omega: object = 0.0,
        theta: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.omega = omega
        self.theta = theta


class VorticityElement(Element):
    """Sites of the vorticity of an incompressible two-dimensional flow.

    The vorticity follows `domega/dt + u . grad(omega) = nu laplacian(omega) + f`.

    The velocity comes from the streamfunction, the solution of a Poisson equation, so the flow is divergence free,
    and the advection is written in conservative form so that dealiasing applies to it. The advection, the viscosity,
    and the forcing are interactions of the system. The viscosity holds the kinematic viscosity `nu`, and
    `VorticityForcingInteraction` the forcing `f`.

    Args:
        label:
            The label of the flow.

        omega:
            The initial vorticity, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, omega: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.omega = omega


class VorticityForcingInteraction(Interaction):
    """Forcing `f` of the vorticity of a flow, one value per site.

    The vorticity `omega` of every site of the target grows at the forcing of the site, `omega' = f`. It is the stirring
    that keeps a turbulent flow going, such as the Kolmogorov forcing `sin(k y)` of a channel.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the flow.

        f:
            The forcing of the vorticity, one value per site of the target or one for all.
    """

    def __init__(self, label: str, *, target: Role, f: Annotated[npt.ArrayLike, PerMember('target')] = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.f = f

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the vorticity of the flow to the forcing.

        Args:
            context:
                The namespace of the flow, the forcing, and the time `t`.
        """
        super()._prepare(context)
        omega = context.get_value(f'{self.target}.omega')
        self.laws_ = [DynamicLaw(target=omega.diff(context.get_value('time')), rate=context.get_value('f'))]


def _velocity(omega: Expression) -> tuple[Expression, Expression]:
    """Return the velocity of a vorticity.

    The velocity comes from its streamfunction `psi` with `laplacian(psi) = -omega`.
    """
    slopes = gradient(inverse_helmholtz(-omega), 2)
    return slopes[1], -slopes[0]


def _get_flow_interactions(
    nu: float,
    buoyancy: Mapping[str, float] | None,
    forcing: npt.ArrayLike = 0.0,
) -> list[Interaction]:
    """Return the advection and the viscosity of the vorticity.

    The laws include its forcing `forcing`, or the buoyancy and the heat at the Rayleigh number `Ra` and the Prandtl
    number `Pr` of `buoyancy`.
    """
    advection = AdvectionInteraction(
        'advection',
        target='flow',
        state='omega',
        drift=lambda s: _velocity(s.target.omega),
    )
    if buoyancy is None:
        viscosity = DiffusivityInteraction('viscosity', target='flow', state='omega', coefficient=nu)
        return [advection, viscosity, VorticityForcingInteraction('forcing', target='flow', f=forcing)]
    Ra, Pr = (float(buoyancy[name]) for name in ('Ra', 'Pr'))
    return [
        advection,
        DiffusivityInteraction('viscosity', target='flow', state='omega', coefficient=Pr),
        Interaction(
            'buoyancy',
            roles={'target': 'flow'},
            constants={'Ra': Ra, 'Pr': Pr},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('flow.omega').diff(s.get_value('time')),
                    rate=s.get_value('Ra') * s.get_value('Pr') * gradient(s.get_value('flow.theta'), 2)[0],
                ),
            ],
        ),
        AdvectionInteraction(
            'convection',
            target='flow',
            state='theta',
            drift=lambda s: _velocity(s.target.omega),
            source=lambda s: _velocity(s.target.omega)[1],
        ),
        DiffusivityInteraction('conduction', target='flow', state='theta', coefficient=1.0),
    ]


def incompressible_flow(
    shape: Sequence[int] = (64, 64),
    size: Sequence[float] = (2 * math.pi, 2 * math.pi),
    *,
    nu: float = 1e-3,
    forcing: npt.ArrayLike | None = None,
    buoyancy: Mapping[str, float] | None = None,
    walls: bool = False,
    vorticity: npt.ArrayLike | None = None,
    temperature: npt.ArrayLike | None = None,
    solver: BaseSolver | str = 'auto',
    solver_params: Mapping[str, object] | None = None,
    label: str = 'system',
) -> System:
    """Return incompressible two-dimensional flow in vorticity-streamfunction form.

    The flow is on a periodic spectral lattice.

    Args:
        shape:
            The number of sites along both axes.

        size:
            The lengths of the domain along both axes.

        nu:
            The kinematic viscosity, unused with buoyancy, whose viscosity is the Prandtl number.

        forcing:
            The forcing of the vorticity at every site, or `None`.

        buoyancy:
            The Rayleigh number `Ra` and the Prandtl number `Pr` of Boussinesq convection with a temperature field,
            or `None` for a flow without temperature.

        walls:
            Whether the second axis is twice the height of a layer between free-slip walls in its middle and at its
            ends, the vorticity and temperature being odd about them.

        vorticity:
            The initial vorticity, or `None` for rest.

        temperature:
            The initial temperature departure of convection, or `None` for zero.

        solver:
            The solver of the flow, or `'auto'` for the one the system chooses.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        label:
            The label of the system.

    Returns:
        system:
            The flow, with the vorticity `flow.omega` and, with buoyancy, the temperature `flow.theta`.
    """
    shape = tuple(int(item) for item in shape)
    states = ['omega'] if buoyancy is None else ['omega', 'theta']
    space = LatticeSpace(
        shape,
        spacing=tuple(length / count for length, count in zip(size, shape, strict=True)),
        discretization='spectral',
        symmetry=dict.fromkeys(states, (None, 'odd')) if walls else None,
    )
    omega = 0.0 if vorticity is None else np.asarray(vorticity, dtype=float).ravel()
    flow: Element
    f = 0.0 if forcing is None else np.asarray(forcing, dtype=float).ravel()
    if buoyancy is None:
        flow = VorticityElement('flow', omega=omega, space=space)
    else:
        theta = 0.0 if temperature is None else np.asarray(temperature, dtype=float).ravel()
        flow = BoussinesqElement('flow', omega=omega, theta=theta, space=space)
    interactions = _get_flow_interactions(nu, buoyancy, f)
    return System(label, components=[flow, *interactions], solver=solver, solver_params=solver_params)
