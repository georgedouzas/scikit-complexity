# Phase-space fields

A kinetic equation evolves a density over position and over classes such as velocity or orientation. Particles stream
through position at their velocity, forces push them through velocity, and collisions redistribute them over velocity
at a fixed position.

A phase space is a lattice whose axes are the position axes followed by the class axes. An
[`Element`](../core_components/elements.md#element) with `space=` holds one value per point of it, and its laws are
written for one point, as those of any [field](fields.md) are. The numerics wrap `scipy.fft` and `scipy.ndimage`.

## Phase spaces and coordinates

A [`PhaseSpace`](../core_components/spaces.md#phasespace) takes a position
[`LatticeSpace`](../core_components/spaces.md#latticespace) and a list of class axes. Each class axis is a tuple
`(name, size, low, high, periodic)` of a name, a number of cells, the two ends of its interval, and whether the ends are
joined. Here a gas streams freely along a line. Its density `f` starts as a Maxwell distribution in velocity, with a
height that varies as a sine in position. The position lattice uses finite volumes, and the interaction `stream` moves
the gas along the flux $v f$ in position.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import coordinate, divergence
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import System


def stream(s):
    f = s.target.f
    return [DynamicLaw(target=f.diff(s.t), rate=-divergence([coordinate('v') * f, 0]))]


position = LatticeSpace((32,), spacing=2 * np.pi / 32, discretization='finite-volume')
space = PhaseSpace(position, [('v', 64, -6.0, 6.0, False)]).prepare()
centers, v = np.arange(32) * 2 * np.pi / 32, space.coordinates_['v']
start = np.outer(1.0 + 0.5 * np.sin(centers), np.exp(-(v**2) / 2) / np.sqrt(2 * np.pi))
gas = Element('gas', values={'f': start}, space=space)
streaming = Interaction('stream', roles={'target': 'gas'}, laws=stream)
system = System(elements=[gas], interactions=[streaming], solver=RungeKuttaSolver(dt=0.01))
final = system.prepare().simulate(horizon=np.arange(6) * 0.1).get_values('gas.f')[-1]
abs(final.sum() / start.sum() - 1.0) < 1e-12
```

After half a unit of time the total mass differs from the start by less than one part in a trillion, so streaming
conserves it up to rounding.

`PhaseSpace(position, axes, limit=2**26)` places the position axes first, and they keep the boundary of the lattice. An
interval axis lets no flux through its ends, and an axis built with `periodic=True`, such as an angle, joins them.
`prepare` rejects a space above its limit with the code `space-size` and names the size it would take.

`coordinate(name)` is the coordinate, along a named axis, of the point a law updates. Streaming is the drift
`[coordinate('v'), 0]`, and acceleration by a force $F$ is the drift `[0, F]`. A law that reads a coordinate of an
element whose space lacks that axis makes `prepare` raise the code `law-space`. Finite-volume, finite-difference, and
spectral fields all stream on a phase space, and spectral derivatives need a periodic axis.

## Moments and mean fields

A moment of order $n$ is the integral of the density times the $n$th power of the class coordinate over the class axes
at one position, such as the density, the mean velocity, or the temperature at every position. A law can feed it back
into the dynamics. A Vlasov-Poisson drift accelerates the gas by the electric field of its own charge density, a moment
of order zero.

```python
from skcomplex.components.laws.utils import coordinate, gradient, inverse_helmholtz, moment


def poisson_drift(s):
    return [coordinate('v'), -gradient(inverse_helmholtz(1 - moment(s.target.f, 0, axes=('v',))), 1)[0]]
```

Its product with the density is a flux, which the law takes in place of the free streaming above.

`moment(expression, order, axes=names)` reduces over the named class axes at every position, with the cell widths as
weights. The result is a field over position, which laws read broadcast along the reduced axes. With `normalized=True`
and `central=True` it gives the mean velocity and the temperature at every position. `reduce_axes(expression, names)` is
the integral behind it, and it gives the moments of $\cos$ and $\sin$ of an orientation. A drift can read a moment of
its own field, and the operators of a field over position act along the position axes.

Fields over position and fields on a phase space read each other. A flux reads another field over the position lattice
through a second role of its interaction, broadcast along the class axes. A rate over the position lattice reads a
moment of a field on a phase space through a role bound to that field.

## Integrals over class axes

A rate can integrate a density against a kernel of two points of its class axes. Groups with a share $z$ of punishers
win conflicts against groups with a share $u$ with the probability $\rho(z, u)$, so the density changes at the rate

$$\frac{\partial f(z)}{\partial t} = f(z) \int_0^1 \left( \rho(z, u) - \rho(u, z) \right) f(u)\, du$$

The phase space has a single position and one class axis `z` with 50 cells.

```python
import numpy as np
from sage.all__sagemath_symbolics import tanh

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import coordinate, integral_transform, integration_variable
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import System


def fight(s):
    f = s.target.f
    return [DynamicLaw(target=f.diff(s.t), rate=f * integral_transform(f, gain, ('z',)))]


z, u = coordinate('z'), integration_variable('z')
rho = (1 + tanh(2 * (z - u))) / 2
gain = rho - rho.subs({z: u, u: z}, hold=False)
space = PhaseSpace(LatticeSpace((1,)), [('z', 50, 0.0, 1.0, False)])
groups = Element('groups', values={'f': np.ones((1, 50))}, space=space)
conflict = Interaction('conflict', roles={'target': 'groups'}, laws=fight)
system = System(elements=[groups], interactions=[conflict], solver=RungeKuttaSolver(dt=0.05))
final = system.prepare().simulate(horizon=np.arange(6.0)).get_values('groups.f')[-1]
round(float(final.sum() / 50), 10), bool(final[-1] > final[0])
```

The mean density stays 1, since the kernel is antisymmetric and every gain of one group is a loss of another. The
groups with the most punishers end denser than those with the fewest.

`integral_transform(expression, kernel, axes)` is the integral $\int K(c, c') f(c')\, dc'$ over the named class axes,
at the same position and the same coordinates of the other class axes. The kernel reads `coordinate(name)` for the
point $c$ that a law updates, `integration_variable(name)` for the point $c'$ integrated over, and the constants, so it
need not be a function of $c - c'$. The compiler samples it at the cell centres, and the integral is a product with the
dense matrix of the kernel. `prepare` rejects a kernel that reads a state with the code `kernel-state`, and an integral
over class axes of a field without a phase space with the code `law-space`.

`cumulative_integral(expression, axis, reverse=False)` integrates along one axis, from the start of the domain to every
site, or from every site to the end with `reverse=True`, counting half of the cell of the site. The light under a
canopy is `exp(-gamma * cumulative_integral(f * coordinate('h')**2, 1, reverse=True))`. `convolve` acts along the
position axes of a phase space at every class, with a kernel of the displacements of the position axes, and follows the
boundary of the position lattice, so seeds disperse over position at every height.

## Simplex domains

A density can live on the shares of three strategies, which sum to one. A simplex is the set of points whose
coordinates are nonnegative and sum to at most one. It is a [`PhaseSpace`](../core_components/spaces.md#phasespace)
whose class axes are the free shares, each on $[0, 1]$ with the same number of cells, and whose cells and faces count
only by their share inside the simplex. A subclass gives these shares from two methods. Here groups with the shares `x`
and `y` of two strategies win conflicts against groups with a smaller `x`. The density starts at 2 on the 2-simplex, a
triangle of area one half, so its integral is 1.

```python
import numpy as np
from sage.all__sagemath_symbolics import tanh

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import coordinate, integral_transform, integration_variable
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import System


class TriangleSpace(PhaseSpace):
    def _prepare(self, s=None):
        super()._prepare(s)
        size = self.axes[0][1]
        room = size - np.add.outer(np.arange(size + 1), np.arange(size))
        faces = (room > 0).astype(float)[np.newaxis]
        self.volumes_ = np.clip(room[:size], 0, 2)[np.newaxis] / 2
        self.apertures_ = (np.ones((1, 1, 1)), faces, faces.transpose(0, 2, 1))

    def _get_volumes(self):
        return self.volumes_

    def _get_apertures(self):
        return self.apertures_


def fight(s):
    f = s.target.f
    gain = tanh(2 * (coordinate('x') - integration_variable('x')))
    return [DynamicLaw(target=f.diff(s.t), rate=f * integral_transform(f, gain, ('x', 'y')))]


axes = [('x', 20, 0.0, 1.0, False), ('y', 20, 0.0, 1.0, False)]
simplex = TriangleSpace(LatticeSpace((1,)), axes).prepare()
groups = Element('groups', values={'f': 2.0 * (simplex.volumes_ > 0)}, space=simplex)
conflict = Interaction('conflict', roles={'target': 'groups'}, laws=fight)
system = System(elements=[groups], interactions=[conflict], solver=RungeKuttaSolver(dt=0.01))
density = np.asarray(system.prepare().simulate(horizon=np.arange(2.0)).get_values('groups.f'))[-1]
round(float((density.ravel() * simplex.volumes_.ravel()).sum() / 20**2), 6)
```

The integral of the density over the triangle stays 1, since the gain of one group is the loss of another. The gallery
builds such a space for any number of strategies and adds selection within the groups, in the [multilevel selection of
three strategies][trimorphic-multilevel-selection].

`volumes_` holds the fraction of every cell inside the simplex, which `_get_volumes` returns. Cells below the slanted
face are whole, cells along it are half a cell in two dimensions, and cells beyond it are empty. `apertures_` holds the
fraction of every face inside the simplex, which `_get_apertures` returns. Finite-volume fluxes pass only through the
open fraction of every face and change a cell by its volume, so the total is conserved and no density enters the empty
cells, where a density on a simplex starts at zero. `moment`, `reduce_axes`, `integral_transform`, and
`cumulative_integral` weight every cell by its volume.

A local operator of finite differences, such as `laplacian`, does not suit partial cells. The space of the gallery
refuses these operators through its method `_supports_operator`, so `prepare` rejects them with the code `law-space`.
`SemiLagrangianSolver` refuses partial cells, and `RungeKuttaSolver(method='ssprk')` divides its wave speed by the
smallest cell volume. Any space can cut its cells the same way. The engine asks every space for the fraction of its
cells inside the domain, the open fraction of its faces, and the operators it takes, and a plain lattice answers whole
cells, open faces, and every operator.

## Relaxation to equilibrium

Collisions at one position move particles between classes and relax them towards a local equilibrium.
`maximum_entropy(expression, axes, order=2)` is the density $e^{a + b \cdot c + d |c|^2}$ whose discrete moments equal
those of the expression at every position. Newton steps find the coefficients, so a relaxation towards it conserves
the moments up to rounding. This relaxation is the collision term of the BGK equation.

```python
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import maximum_entropy


def bgk(s):
    f = s.target.f
    return [DynamicLaw(target=f.diff(s.t), rate=maximum_entropy(f, axes=('v',)) - f)]
```

The [encounter interaction][encounterinteraction] of the gallery writes the encounters of the classes at one position
as rate laws of the `bilinear` form of the core.

## Collisions

In the Boltzmann equation particles of different velocities collide in pairs. `collision_integral(f, kernel)` is the
binary collision integral over two interval class axes, and the `rate` of a `DynamicLaw` adds it to the rate of a
density. The kernel $B(g, \cos \theta)$ is a function of the relative speed $g$ and of the cosine of the angle
$\theta$ that a collision turns by, written with Sage functions. Here a gas starts as two beams that move apart along
the first axis, and Maxwell molecules, whose kernel is $1 / (2 \pi)$, collide.

```python
import numpy as np
from sage.all__sagemath_symbolics import pi

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import collision_integral
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import System


def collide(s):
    f = s.target.f
    return [DynamicLaw(target=f.diff(s.t), rate=collision_integral(f, lambda speed, cosine: 1 / (2 * pi)))]


axes = [('vx', 32, -6.0, 6.0, False), ('vy', 32, -6.0, 6.0, False)]
space = PhaseSpace(LatticeSpace((1,)), axes).prepare()
vx, vy = np.meshgrid(space.coordinates_['vx'], space.coordinates_['vy'], indexing='ij')
beams = np.exp(-((vx - 1.5) ** 2 + vy**2) / 2) + np.exp(-((vx + 1.5) ** 2 + vy**2) / 2)
gas = Element('gas', values={'f': beams[np.newaxis] / beams.sum()}, space=space)
collisions = Interaction('collisions', roles={'target': 'gas'}, laws=collide)
system = System(elements=[gas], interactions=[collisions], solver=RungeKuttaSolver(dt=0.1), backend='numpy')
f = system.prepare().simulate(horizon=np.arange(0, 41, 10.0)).get_values('gas.f').reshape(5, 32, 32)
mass = f.sum(axis=(1, 2))
flatness = (f * vx**4).sum(axis=(1, 2)) / (f * vx**2).sum(axis=(1, 2)) ** 2
mass.round(6).tolist(), flatness.round(2).tolist()
```

The mass stays 1. The flatness $\langle v_x^4 \rangle / \langle v_x^2 \rangle^2$ of the velocities along the beams
rises from 2.04 through 2.33, 2.55, and 2.7 to 2.81 after 40 units of time, on its way to 3, the value of a Maxwell
distribution.

The integral enters the fast spectral method of Mouhot and Pareschi through a singular value decomposition, with a
single term for Maxwell molecules. The method uses products of fast Fourier transforms on a grid padded by
$(3 + \sqrt{2}) / 2$. It conserves the density exactly, and the momentum and the energy within its spectral accuracy.
A factor that multiplies the integral scales the collision frequency, such as a function of the density for the local
Enskog equation. `prepare` rejects a kernel that reads a state or a constant with a `ValidationError`, and a collision
without two interval class axes with the code `law-space`.

## Solvers

Transport and collisions each step best with their own method. Transport is fast and linear, so a semi-Lagrangian step
follows it exactly. Collisions are local and stiff, so a Runge-Kutta step with a smaller step integrates them.
`StrangSplittingSolver(transport, collision, dt)` combines the two, with a half transport step, a full collision step,
and a half transport step.

```python
from skcomplex.engine.solvers import RungeKuttaSolver, SemiLagrangianSolver, StrangSplittingSolver

solver = StrangSplittingSolver(SemiLagrangianSolver(dt=0.1), RungeKuttaSolver(dt=0.01), dt=0.1)
```

`SemiLagrangianSolver(dt)` advances fields whose fluxes are linear drifts $a u$, with $a$ free of the state and
constant along its own axis. It shifts each slice along its characteristic, in the splitting of Cheng and Knorr, so it
is stable at any Courant number and conserves the total on periodic axes. Other fluxes raise an error that names them.
The compiled problem keeps the source rates, `problem.sources`, apart from the flux differences, so the split solver
can hand them to the collision step. `RungeKuttaSolver`, `ScipyODESolver`, and the other method-of-lines solvers run
phase-space fields as well.

## Visualizing

`ImageVisual(slices=..., moments=...)` logs the plane that fixes every axis but two, such as `slices={'vy': 2}`. It
also logs the moments over the class axes, as a bar series over a one-dimensional position lattice and as an image
over a two-dimensional one.

## Systems of the gallery

These scripts of the gallery build densities on a phase space.

- Kinetic equations, those of [Boltzmann][boltzmann-equation], [BGK][bgk-equation], [Vlasov][vlasov-equation], and
  [Enskog][enskog], and that of [Bertin, Droz, and Grégoire][bertin-droz-gregoire] for active matter.
- Integrals against kernels of two points, the [nonlinear conflict between pairs of
  groups][nonlinear-pairwise-group-conflict] and the [multilevel selection of three
  strategies][trimorphic-multilevel-selection], the second on the simplex.
- A cumulative integral over height, the [size structure of a forest][forest-size-structure], where taller trees shade
  the others.

[bertin-droz-gregoire]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/active_matter/plot_bertin_droz_gregoire.py
[bgk-equation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_bgk_equation.py
[boltzmann-equation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_boltzmann_equation.py
[encounterinteraction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#encounterinteraction
[enskog]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_enskog.py
[forest-size-structure]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_forest_size_structure.py
[nonlinear-pairwise-group-conflict]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/cooperation/plot_nonlinear_pairwise_group_conflict.py
[trimorphic-multilevel-selection]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/cooperation/plot_trimorphic_multilevel_selection.py
[vlasov-equation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_vlasov_equation.py
