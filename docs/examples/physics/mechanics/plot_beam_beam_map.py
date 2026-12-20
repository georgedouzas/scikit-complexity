"""
# Beam-beam map

A particle of an accelerator beam turns by the tune once per revolution and is kicked by the charge of the opposite
beam where the beams cross. The kick is nonlinear, so the phase space of this area-preserving map shows invariant
curves around the centre and chains of islands further out.
"""

# %%
# The tune is `nu = 0.3` and the strength of the kick `c = 0.05`, for which the origin is stable. The default blueprint
# shows the position and the momentum turn by turn.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, exp, oo, pi, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class BeamBeamInteraction(Interaction):
    """One turn of the beam-beam map, a rotation by the angle `pi nu` followed by a kick of the opposite beam.

    With `a = cos(pi nu)`, `b = sin(pi nu)`, and `u = a x + b y`, the position and momentum of the target become
    `x = u` and `y = -b x + a y - 8 pi c (1 - exp(-u² / 2)) / u`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        nu:
            The tune, in `[0, 2]`.

        c:
            The strength of the beam-beam kick.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        nu: Annotated[float, RealSet.closed(0, 2)] = 0.3,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.nu = nu
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the position and the momentum of the particle after one turn.

        Args:
            context:
                The namespace of the particle, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        a, b = cos(pi * context.nu), sin(pi * context.nu)
        position, momentum = a * x + b * y, -b * x + a * y
        safe = where(position == 0, 1, position)
        kick = 8 * pi * context.c * where(position == 0, 0, (1 - exp(-(safe**2) / 2)) / safe)
        self.laws_ = [UpdateLaw(x, position), UpdateLaw(y, momentum - kick)]


class BeamBeamMapSystem(BaseSystem):
    """The beam-beam map of a particle of an accelerator beam.

    The particle meets the opposite beam once every turn.

    Every turn the transverse position and momentum rotate by the angle `pi nu` of the tune, `u = a x + b y` with `a =
    cos(pi nu)` and `b = sin(pi nu)`, and the round Gaussian charge of the opposite beam kicks the momentum: `x' = u`,
    `y' = -b x + a y - 8 pi c (1 - exp(-u² / 2)) / u`. The map preserves area, as the composition of a rotation and a
    kick. The origin is a fixed point, whose linearisation has the trace `2 a - 4 pi c b` and is elliptic when the trace
    lies in `(-2, 2)`, and the phase space mixes invariant curves, island chains, and chaotic layers. The system has the
    states `particle.x` and `particle.y`.

    Args:
        x:
            The initial transverse position.

        y:
            The initial transverse momentum.

        nu:
            The tune, in `[0, 2]`.

        c:
            The strength of the beam-beam kick.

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
        - Dilão and Alves-Pires 1996
        - Dilão 2023
    """

    _topics = ('discrete map', 'hamiltonian', 'area preserving', 'accelerator', 'chaos')

    def __init__(
        self,
        *,
        x: float = 0.5,
        y: float = 0.0,
        nu: float = 0.3,
        c: float = 0.05,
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
        self.nu = nu
        self.c = c

    def _build_system(self) -> System:
        """Return the system of a particle that meets the opposite beam once every turn."""
        return System(
            self.label,
            elements=[Element('particle', values={'x': self.x, 'y': self.y})],
            interactions=[BeamBeamInteraction('turn', target='particle', nu=self.nu, c=self.c)],
        )


SYSTEM = 'beam_beam_map'

system = BeamBeamMapSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = system.prepare().simulate(horizon=np.arange(2001), observers=[observer])

# %%
# Phase portrait
# --------------
# Orbits started at growing distances from the origin trace closed invariant curves near it. Further out, a resonance
# of the tune should break the curves into a chain of islands, as in the standard map.

fig, ax = plt.subplots(figsize=(6, 6))
for x in np.linspace(0.2, 4.0, 16):
    run = BeamBeamMapSystem(x=x, y=0.0).prepare().simulate(horizon=1500)
    ax.plot(np.ravel(run.get_values('particle.x')), np.ravel(run.get_values('particle.y')), ',')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Beam-beam map, nu = 0.3, c = 0.05')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, one turn of the map keeps the area of a small triangle,
# and orbits near the origin stay close exactly when the trace of the linear map lies within two.

check_system(BeamBeamMapSystem())


def _beam_beam_orbit(x, y, nu, c, until):
    """Return the positions and momenta of an orbit of the beam-beam map."""
    orbit = BeamBeamMapSystem(x=x, y=y, nu=nu, c=c).prepare().simulate(horizon=until)
    return np.ravel(orbit.get_values('particle.x')), np.ravel(orbit.get_values('particle.y'))


corners = [(0.7, 0.2), (0.7 + 1e-5, 0.2), (0.7, 0.2 + 1e-5)]
images = np.array([[value[1] for value in _beam_beam_orbit(x, y, 0.3, 0.05, 1)] for x, y in corners])
sides = images[1:] - images[0]
assert math.isclose(abs(sides[0, 0] * sides[1, 1] - sides[0, 1] * sides[1, 0]), 1e-10, rel_tol=1e-4)
for nu, stable in [(0.3, True), (0.9, False)]:
    c = 0.05
    trace = 2 * math.cos(math.pi * nu) - 4 * math.pi * c * math.sin(math.pi * nu)
    assert (abs(trace) < 2) == stable
    x, y = _beam_beam_orbit(1e-4, 0.0, nu, c, 500)
    radius = np.hypot(x, y).max()
    assert radius < 1e-3 if stable else radius > 1e-2
