# Phase-space fields

This page evolves a density over position and over classes such as velocity or orientation, the way a kinetic
equation does. Particles stream through position at their velocity, forces push them through velocity, and collisions
redistribute them over velocity at a fixed position.

A phase space is a lattice whose axes are the position axes followed by the class axes. An
[`Element`](../core_components/elements.md#element) with `space=` holds one value per point of it, and its laws are
written for one point, like those of any field.

No existing library covers this case. `py-pde` stops at three dimensions and has no class axes, `pylbm` and `lbmpy`
hold a few discrete velocities, Dedalus is GPL with no wheels, and Struphy is specific to plasmas. No maintained Python
library holds the fast spectral collision operator. So the numerics wrap `scipy.fft` and `scipy.ndimage`, and the core
holds the adapters and the assembly of the collision weights.

## Phase spaces and coordinates

This section builds a phase space from a position lattice and a velocity axis and lets a gas stream freely through it.
A [`PhaseSpace`](../core_components/spaces.md#phasespace) takes a position
[`LatticeSpace`](../core_components/spaces.md#latticespace) and a list of class axes. Each class axis is a tuple
`(name, size, low, high, periodic)` of a name, a number of cells, the two ends of its interval, and whether
the ends are joined. The gas starts as a Maxwell distribution in velocity
with a density that varies as a sine in position. The position lattice uses finite volumes, and the interaction
`stream` moves the gas along the flux `v f` in position with the law `DynamicLaw(target=f, rate=-divergence(flux))`.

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
    f = s.target.x
    return [DynamicLaw(target=f, rate=-divergence([coordinate('v') * f, 0]))]


position = LatticeSpace((32,), spacing=2 * np.pi / 32, discretization='finite-volume')
space = PhaseSpace(position, [('v', 64, -6.0, 6.0, False)]).prepare()
x, v = np.arange(32) * 2 * np.pi / 32, space.coordinates_['v']
start = np.outer(1.0 + 0.5 * np.sin(x), np.exp(-(v**2) / 2) / np.sqrt(2 * np.pi))
gas = Element('gas', values={'x': start}, space=space)
streaming = Interaction('stream', roles={'target': 'gas'}, laws=stream)
system = System(elements=[gas], interactions=[streaming], solver=RungeKuttaSolver(dt=0.01))
final = system.prepare().simulate(horizon=np.arange(6) * 0.1).get_values('gas.x')[-1]
abs(final.sum() / start.sum() - 1.0) < 1e-12
```

The block returns `True`. The total mass after half a time unit differs from the initial mass by less than one part in
a trillion, so streaming conserves it to round-off.

The element `gas` is an [`Element`](../core_components/elements.md#element) with one value `x` per point, and the
system is a [`System`](../core_components/systems.md#system). The parts of the space follow these rules.

- `PhaseSpace(position, axes, limit=2**26)` places the position axes first, and they keep the boundary of the lattice.
- An interval axis lets no flux through its ends. An axis built with `periodic=True`, such as an angle, joins them.
- `prepare` rejects a space above its limit with the issue `space-size`, which names the size it would take.

The function `coordinate(name)` returns the coordinate, along a named axis, of the point a law updates. Streaming is
the drift `[coordinate('v'), 0]`, and acceleration by a force `F` is the drift `[0, F]`. A law that reads a coordinate
of a group whose space lacks that axis fails `prepare` with the issue `law-space`.

Finite-volume, finite-difference, and spectral fields all stream on a phase space. Spectral derivatives need the axis to
be periodic.

## Moments and mean fields

This section reads the density, the mean velocity, or the temperature at every position and feeds them back into the
dynamics. A moment of order `n` is the integral of the density times the `n`th power of the class coordinate, taken
over the class axes at one position. A Vlasov-Poisson drift accelerates the gas by the electric field of its own
charge density, which is a moment of order zero.

```python
from skcomplex.components.laws.utils import coordinate, gradient, inverse_helmholtz, moment


def poisson_drift(s):
    return [coordinate('v'), -gradient(inverse_helmholtz(1 - moment(s.target.x, 0, axes=('v',))), 1)[0]]


poisson_drift.__name__
```

The block returns `'poisson_drift'`, a drift whose product with the density is the flux of a divergence in place of
the free streaming above. The functions it calls follow these rules.

- `moment(expression, order, axes=names)` reduces over the named class axes at every position, with the cell widths
  as weights.
- The result is a field over position, which laws read broadcast along the reduced axes. With `normalized=True` and
  `central=True` it gives the mean velocity and the temperature at every position.
- `reduce_axes(expression, names)` is the integral behind it, and it gives the moments of `cos` and `sin` of an
  orientation.
- A drift can read a moment of its own field, and the operators of a field over position act along the position axes.

Fields over position and fields on a phase space read each other. A flux reads another field over the position lattice
through a second role of its interaction, broadcast along the class axes. A rate over the position lattice reads a
moment of a field on a phase space through a role bound to that field.

## Integrals over class axes

This section integrates a density against a kernel of two points of its class axes. Groups with a fraction `z` of
punishers win pairwise conflicts against groups with a fraction `u` at the probability `rho(z, u)`. So the density
changes at the rate `f(z)` times the integral of `rho(z, u) - rho(u, z)` against `f(u)`. The phase space has a single
position and one class axis `z` with 50 cells.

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
    f = s.target.x
    return [DynamicLaw(target=f, rate=f * integral_transform(f, gain, ('z',)))]


z, u = coordinate('z'), integration_variable('z')
rho = (1 + tanh(2 * (z - u))) / 2
gain = rho - rho.subs({z: u, u: z}, hold=False)
space = PhaseSpace(LatticeSpace((1,)), [('z', 50, 0.0, 1.0, False)])
groups = Element('groups', values={'x': np.ones((1, 50))}, space=space)
conflict = Interaction('conflict', roles={'target': 'groups'}, laws=fight)
system = System(elements=[groups], interactions=[conflict], solver=RungeKuttaSolver(dt=0.05))
final = system.prepare().simulate(horizon=np.arange(6.0)).get_values('groups.x')[-1]
round(float(final.sum() / 50), 10), bool(final[-1] > final[0])
```

The block returns `(1.0, True)`. The mean density stays one, since the kernel is antisymmetric and every gain of one
group is a loss of another. The groups with the most punishers end denser than those with the fewest.

The functions of the block follow these rules.

- `integral_transform(expression, kernel, axes)` is the integral over the named class axes of `K(c, c') u(c')`, at the
  same position and the same coordinates of the other class axes. The kernel reads `coordinate(name)` for the point
  `c` that a law updates, `integration_variable(name)` for the point `c'` integrated over, and the parameters, so it
  need not be a function of `c - c'`. The compiler samples it at the cell centres, and the integral is a product with
  the dense matrix of the kernel.
- `cumulative_integral(expression, axis, reverse=False)` integrates along one axis of a lattice, from the start of the
  domain to every site, or from every site to the end with `reverse=True`, counting half of the cell of the site. The
  light under a canopy is `exp(-gamma * cumulative_integral(f * coordinate('h')**2, 1, reverse=True))`.
- `convolve` acts along the position axes of a phase space at every class, with a kernel of the displacements of the
  position axes, and it follows the boundary of the position lattice. Seeds disperse over position at every height
  this way.
- `simulate` rejects a kernel that reads a state with the issue `kernel-state`, and an integral over class axes of a
  field without a phase space with the issue `law-space`.

## Simplex domains

This section holds a density over the frequencies of three strategies, which sum to one. A simplex is the set of
points whose coordinates are nonnegative and sum to at most one. It is a
[`PhaseSpace`](../core_components/spaces.md#phasespace) whose class axes are the free frequencies, each on `[0, 1]`
with the same number of cells, and whose cells and faces count only by their share inside the simplex. A subclass
gives these shares from two methods. Here groups with the frequencies `x` and `y` of two strategies win conflicts against
groups with a smaller `x`. The density starts at two on the 2-simplex, a triangle of area one half, so its integral is
one.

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
    def _prepare(self, context=None):
        super()._prepare(context)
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
    return [DynamicLaw(target=f, rate=f * integral_transform(f, gain, ('x', 'y')))]


axes = [('x', 20, 0.0, 1.0, False), ('y', 20, 0.0, 1.0, False)]
simplex = TriangleSpace(LatticeSpace((1,)), axes).prepare()
groups = Element('groups', values={'f': 2.0 * (simplex.volumes_ > 0)}, space=simplex)
conflict = Interaction('conflict', roles={'target': 'groups'}, laws=fight)
system = System(elements=[groups], interactions=[conflict], solver=RungeKuttaSolver(dt=0.01))
density = np.asarray(system.prepare().simulate(horizon=np.arange(2.0)).get_values('groups.f'))[-1]
round(float((density.ravel() * simplex.volumes_.ravel()).sum() / 20**2), 6)
```

The integral of the density over the triangle stays `1.0`, since the gain of one group is the loss of another. The
space weights each cell by the part of it that lies inside the simplex. The gallery builds such a space for any number
of strategies and adds selection within the groups, in the [multilevel selection of three
strategies][trimorphic-multilevel-selection].

- `volumes_` holds the fraction of every cell inside the simplex, which `_get_volumes` returns. Cells below the
  slanted face are whole, cells along it are partial, which is half a cell in two dimensions, and cells beyond it are
  empty. `apertures_` holds the fraction of every face inside the simplex, which `_get_apertures` returns.
- Finite-volume fluxes pass only through the open part of every face and change a cell by its volume. So the total is
  conserved and no density enters the empty cells. A density on a simplex starts at zero in the empty cells.
- `moment`, `reduce_axes`, `integral_transform`, and `cumulative_integral` weight every cell by its volume.
- A local operator of finite differences, such as `laplacian`, does not suit partial cells. The space of the gallery
  refuses these operators through its method `_supports_operator`, so `simulate` rejects them with the issue
  `law-space`. `SemiLagrangianSolver` refuses partial cells, and `RungeKuttaSolver(method='ssprk')` divides its wave
  speed by the smallest cell volume.
- Any space can cut its cells the same way. The engine asks every space for the fraction of its cells inside the
  domain, the open fraction of its faces, and the operators it takes, and a plain lattice answers whole cells, open
  faces, and every operator.

## Encounters and equilibria

This section moves particles between classes at one position and relaxes them towards a local equilibrium. The
function `maximum_entropy(expression, axes, order=2)` returns the density `exp(a + b c + d |c|^2)` whose discrete
moments equal those of the expression at every position. Newton steps find the coefficients, so a relaxation towards
it conserves the moments to round-off. This relaxation is the collision term of the BGK equation.

```python
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import maximum_entropy


def bgk(s):
    f = s.target.x
    return [DynamicLaw(target=f, rate=maximum_entropy(f, axes=('v',)) - f)]


relax = Interaction('relax', roles={'target': 'gas'}, laws=bgk)
relax.roles
```

The block returns `{'target': 'gas'}`, the gas whose density the relaxation changes. The encounters of the classes at
one position are the [encounter interaction][encounterinteraction] of the general realizations of the gallery, which
writes them as rate laws of the `bilinear` form of the core.

## Collisions

This section adds binary collisions between particles of different velocities, as in the Boltzmann equation. The
function `collision_integral(f, kernel)` of `skcomplex.components.laws.utils` is the binary collision integral over
two interval class axes, and the `rate` of a `DynamicLaw` adds it to the rate of a density. The encounter interaction
of the gallery writes the same rate from a `cross_section` and a `factor`. The scripts listed at the end build these
collisions in full.

- The cross-section is the kernel `B(speed, cosine)` of the relative speed and of the cosine of the deflection angle.
  It returns an expression of the two and numbers, written with Sage functions.
- The rate is the `rate` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) of `f` and
  `collision_integral(f, kernel)`, and the call carries its kernel. A kernel that reads a state or a parameter raises a
  `ValidationError`.
- The integral enters the fast spectral method of Mouhot and Pareschi through a singular value decomposition, with a
  single term for Maxwell molecules.
- The method uses products of fast Fourier transforms on a grid padded by `(3 + sqrt(2)) / 2`. It conserves the
  density exactly, and the momentum and the energy within its spectral accuracy.
- A factor that multiplies the integral scales the collision frequency, such as a function of the density moment for
  the local Enskog equation.
- `simulate` rejects a collision without two interval class axes with the issue `law-space`.

## Solvers

This section steps transport and collisions each with the method that suits it and combines the two. Transport is
fast and linear, so a semi-Lagrangian step follows it exactly. Collisions are local and stiff, so a Runge-Kutta step
with a smaller step integrates them.

```python
from skcomplex.engine.solvers import RungeKuttaSolver, SemiLagrangianSolver, StrangSplittingSolver

solver = StrangSplittingSolver(SemiLagrangianSolver(dt=0.1), RungeKuttaSolver(dt=0.01), dt=0.1)
solver.dt
```

The block returns `0.1`, the step of the split method. Each solver plays its own part.

- `SemiLagrangianSolver(dt)` advances fields whose fluxes are linear drifts `a u`, with `a` free of the state and
  constant along its own axis. It shifts each slice along its characteristic, in the splitting of Cheng and Knorr. It
  is stable at any Courant number and conserves the total on periodic axes. Other fluxes raise a named error.
- `StrangSplittingSolver(transport, collision, dt)` composes a half transport step, a full collision step, and a half
  transport step. The compiled problem keeps the source rates, `problem.sources`, apart from the flux differences.
- `RungeKuttaSolver`, `ScipyODESolver`, and the other method-of-lines solvers accept phase-space fields as well.

## Visualizing

`ImageVisual(slices=..., moments=...)` logs the plane that fixes every axis but two, such as `slices={'vy': 2}`. It
also logs the moments over the class axes, as a bar series over a one-dimensional position lattice and as an image
over a two-dimensional one.

## Systems of the gallery

These scripts of the gallery build densities on a phase space.

- Kinetic equations: those of [Boltzmann][boltzmann-equation], [BGK][bgk-equation], [Vlasov][vlasov-equation], and
  [Enskog][enskog], and that of [Bertin, Droz, and Grégoire][bertin-droz-gregoire] for active matter.
- Integrals against kernels of two points: the [nonlinear conflict between pairs of
  groups][nonlinear-pairwise-group-conflict] and the [multilevel selection of three
  strategies][trimorphic-multilevel-selection], the second on the simplex.
- A cumulative integral over height: the [size structure of a forest][forest-size-structure], where taller trees shade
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
