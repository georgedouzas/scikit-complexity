# Fields

A field is a quantity spread over space, such as heat in a rod or a chemical in a dish, with one value per site. You
write the law of one site, and the library applies it at every site of a lattice, a network, or a mesh.

## A field on a lattice

The [heat in a rod](../../../index.md#heat-in-a-rod) of the README holds the ends of the rod at zero. Here the rod has
400 sites, 0.05 apart, and insulated ends, `boundary={'u': 'zero-flux'}`, so no heat leaves it. It starts at zero
except for 20 units of heat at its middle site.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Conduction(Interaction):
    def __init__(self, label, *, target: Role = 'rod', D=1.0):
        super().__init__(label)
        self.target = target
        self.D = D

    def _prepare(self, s):
        super()._prepare(s)
        u = s.get_value(f'{self.target}.u')
        self.laws_ = [DynamicLaw(target=u.diff(s.get_value('time')), rate=s.get_value('D') * laplacian(u))]


initial = np.zeros(400)
initial[200] = 20.0
space = LatticeSpace(400, spacing=0.05, boundary={'u': 'zero-flux'})
rod = Element('rod', states={'u': initial}, space=space)
heated = System(components=[rod, Conduction('conduction')]).prepare()
trajectory = heated.simulate(horizon=np.arange(6) * 0.1)
heat = trajectory.get_values('rod.u')
round(float(heat[-1].max()), 3), heat.sum(axis=1)[[0, -1]].round(6).tolist()
```

The peak falls from 20 to 0.399 after half a unit of time, and the total heat stays at 20.0, because no heat leaves
through insulated ends.

The laws read the neighbouring sites through the differential operators of `skcomplex.components.laws.utils`. The
method of lines turns the field into one ordinary differential equation per site, so every ODE
[solver](../glossary.md#solver) and every backend runs it, and on Numba the stencils of a lattice fuse into one compiled
loop.

| Operator | What it is |
| --- | --- |
| `laplacian(u)` | The stencil of $2d + 1$ points over the squared spacing on a lattice of $d$ axes, the graph Laplacian on a [`NetworkSpace`](../core_components/spaces.md#networkspace) |
| `gradient(u, n_dim)` | The central differences along every axis |
| `divergence(vector)` | The sum of the central differences of the entries |
| `advection(u, velocity)` | The upwind differences along the velocity |

An operator applies to any expression of the states and constants of the field, and operators nest.

The `boundary` of a lattice is one edge for every state, or the edge of each state by name, such as
`boundary={'T': ('fixed', 0.0), 'c': 'zero-flux'}`. A state the mapping does not name joins periodically.

| Edge | What it is |
| --- | --- |
| `'periodic'` | Opposite edges joined, as on a ring or a torus |
| `'zero-flux'` | The field mirrored at the edge, which conserves its total |
| `('fixed', value)` | The edge held at a value |
| `'reflecting'` | The cells inside mirrored beyond the edge |

Explicit steps stay stable only below the diffusive limit $h^2 / (2 d D)$, where $h$ is the spacing. A trajectory holds
this limit as `trajectory.problem.stable_step`, and a solver of fixed step whose `dt` exceeds it warns before the run
and names the limit.

Agents on a grid of the same shape can share a field with it. An update function of the agents reads the field at a
cell with `system.get_field('ground/pheromone.level', cell)` and adds to it with `system.deposit(name, cell, amount)`,
and the deposits reach the field at the next step where the two runs meet. Lattice fields stream to Rerun as images.

These scripts of the gallery build fields on lattices: [heat diffusion][heat-diffusion], the [Fisher-KPP
front][fisher-kpp], the patterns of [Gray and Scott][gray-scott], the [Brusselator][brusselator], and
[Schnakenberg][schnakenberg], the excitable medium of [FitzHugh and Nagumo][fitzhugh-nagumo], and ants that forage on
a [pheromone field][pheromone-foraging].

## Discretizations and stiff solvers

The same laws can run on another discretization, and a stiff field can take long steps. The Kuramoto-Sivashinsky
equation grows waves at long wavelengths and damps them at short ones,

$$\frac{\partial u}{\partial t} = -u \frac{\partial u}{\partial x} - \frac{\partial^2 u}{\partial x^2} - \frac{\partial^4 u}{\partial x^4}$$

and its fourth derivative makes it stiff. It runs spectrally on a periodic line of 128 sites,
`LatticeSpace(128, discretization='spectral')`, and `SplitSolver(method='etdrk4')` steps it by 0.25, far beyond the
explicit limit.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import SplitSolver
from skcomplex.systems import System
from skcomplex.types import Role


class Front(Interaction):
    def __init__(self, label, *, target: Role = 'line'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        u = s.get_value(f'{self.target}.u')
        self.laws_ = [
            DynamicLaw(
                target=u.diff(s.get_value('time')),
                rate=-divergence([u**2 / 2]) - laplacian(u) - laplacian(laplacian(u)),
            )
        ]


positions = np.arange(1, 129) * 32 * np.pi / 128
space = LatticeSpace(128, spacing=32 * np.pi / 128, discretization='spectral')
line = Element('line', states={'u': np.cos(positions / 16) * (1 + np.sin(positions / 16))}, space=space)
system = System(components=[line, Front('front')], solver=SplitSolver(method='etdrk4', dt=0.25))
trajectory = system.prepare().simulate(horizon=np.arange(11) * 10.0)
round(float(np.abs(trajectory.get_values('line.u')[-1]).max()), 1)
```

After 100 units of time the largest amplitude of the chaotic field is 2.4.

The argument `discretization` of `LatticeSpace` chooses how space is discretized, and every field on the lattice
follows it. `'finite-difference'`, the default, uses the stencils above.

`'spectral'` fields on periodic lattices multiply Fourier modes, and the two-thirds rule removes aliasing from every
operator, so `laplacian(u)` is exact for smooth fields. `inverse_helmholtz(u)` solves Poisson equations. The lattice
argument `symmetry={'u': (None, 'odd')}` keeps a state odd or even along an axis, which represents walls on a doubled
lattice, as the [Rayleigh-Bénard convection][rayleigh-benard] of the gallery does. `LatticeSpace(spacing=(dx, dy))`
sets a spacing per axis.

`'finite-volume'` fields read a rate `-divergence(flux)` of a state as the conservation law
$\partial u / \partial t + \nabla \cdot F = 0$, and its other terms as sources. They update with MUSCL reconstruction,
minmod or van Leer limiters, and Rusanov or exact Godunov fluxes, which the lattice arguments `scheme` and
`scheme_params` choose, such as `LatticeSpace(200, discretization='finite-volume', scheme='godunov')`.
`RungeKuttaSolver(method='ssprk')` steps them by the CFL condition and by the stability limit of their Laplacian rates
at the current constants, and it conserves their totals. A [`PhaseSpace`](../core_components/spaces.md#phasespace)
takes the discretization of its position lattice.

Finite-element fields live on a [`CellComplexSpace`](../core_components/spaces.md#cellcomplexspace) of the points and
cells of a scikit-fem mesh, such as `CellComplexSpace(points=grid.p, cells=grid.t, boundary={'u': ('fixed', 0.0)})` for
`grid = skfem.MeshTri.init_lshaped().refined(3)`. Their stiffness and mass matrices come from scikit-fem, and their
fixed values can be functions of the coordinates, as the [heat on an L-shaped plate][heat-l-shape] shows. A state
without an edge of its own has zero flux through the edge of the mesh. They stream to Rerun as colored meshes.

A stiff equation has rates that decay on very different time scales, so explicit steps must follow the fastest one,
while implicit and exponential steps need not. The compiler splits the rate of every field into a linear part with
constant coefficients, such as `D * laplacian(u)` or `-laplacian(laplacian(u))`, and a nonlinear remainder.
`SplitSolver`, `SplitSolver(method='imex2')`, and `SplitSolver(method='crank-nicolson')` treat the linear part
implicitly. They solve sparse systems for finite differences and finite elements, and one equation per Fourier mode for
spectral fields. `SplitSolver(method='etdrk4')` integrates the linear part exactly per mode, coupled states included,
which is why the run above took steps far beyond the explicit limit.

For finite-difference and finite-element fields, the implicit methods of `ScipyODESolver` are the stiff path. Unlike
the split steppers of fixed step, they control the error and adapt the step. Below, BDF runs the Fisher-KPP equation of
a spreading population on 400 sites, of which the first 20 start occupied.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import ScipyODESolver
from skcomplex.systems import System


def invade(s):
    u = s.get_value('line.u')
    return [
        DynamicLaw(
            target=u.diff(s.get_value('time')), rate=s.get_value('D') * laplacian(u) + s.get_value('r') * u * (1 - u)
        )
    ]


space = LatticeSpace(400, spacing=0.05, boundary={'u': 'zero-flux'})
line = Element('line', states={'u': (np.arange(400) < 20).astype(float)}, space=space)
invasion = Interaction('invasion', constants={'D': 1.0, 'r': 1.0}, laws=invade)
system = System(components=[line, invasion], solver=ScipyODESolver(method='BDF'))
stiff = system.prepare().simulate(horizon=np.arange(6.0))
pattern = ScipyODESolver(method='BDF').prepare(stiff.problem).jacobian_pattern_
pattern.nnz, stiff.get_values('line.u')[-1].max().round(3)
```

The Jacobian has 1198 entries that are not zero, three per site less the two missing neighbours at the ends. The
population, scaled so that its capacity is 1, reaches 0.954 at its highest site.

The compiler derives this sparsity pattern of the Jacobian from the laws. The pattern covers the reads of members and
shared values, the neighbour tables of stencils, the sparse matrices of finite elements, and the reconstruction
stencils of finite volumes. It holds dense blocks where couplings are known only at run time, such as pairs, spectral
operators, and callables.

`ScipyODESolver(method='BDF')` and `ScipyODESolver(method='Radau')` receive the pattern, which a solver prepared on the
`problem` of a trajectory holds as `jacobian_pattern_`, as above. SciPy then estimates the Jacobian with one evaluation
of the drift per group of independent columns, and factors it with sparse LU. `LSODA` receives the half bandwidths of a
pattern narrower than a tenth of the size. The option `jacobian` selects the path, `'auto'` by default, `'exact'` for
the sparse Jacobian of the laws differentiated by Sage, which laws without a symbolic form cannot give, and `'dense'`
for the dense estimate. Explicit methods ignore the pattern, and `RK45` warns when one call spans more than 1000 stable
steps of the diffusion of a field.

The pattern decides the cost of a stiff run. On Fisher-KPP with 4000 points, whose largest eigenvalue is about 1600,
run to $t = 10$, BDF with the dense estimate took 35 to 50 s. With the pattern it took about 0.2 s, with the exact
Jacobian 0.3 s, Radau with the pattern 0.7 s, and `SplitSolver(method='crank-nicolson', dt=0.01)` 0.8 s. Times are from
one laptop. Spectral fields keep `SplitSolver(method='etdrk4')` and the IMEX steppers, because their linear part is
diagonal in Fourier space while its pattern is dense.

These scripts of the gallery use such discretizations. The [decaying turbulence][decaying-turbulence] is
two-dimensional incompressible flow in the form of vorticity and streamfunction, and the [Rayleigh-Bénard
convection][rayleigh-benard] adds Boussinesq buoyancy with the numbers `Ra` and `Pr`. Others are the
[Kuramoto-Sivashinsky][kuramoto-sivashinsky], [complex Ginzburg-Landau][complex-ginzburg-landau],
[Swift-Hohenberg][swift-hohenberg], [Burgers][burgers], and [shallow water][shallow-water] equations.

## Nonlocal operators

A rate can read a field beyond the nearest sites. It can smooth the field against a kernel, solve for a potential,
or look ahead by a distance. Each rate below changes a Gaussian bump on a line of 128 sites, through a one-off
[`Interaction`](../core_components/interactions.md#interaction) on the field, and the run gives the total of the field
after 0.2 units of time.

```python
import numpy as np
from sage.all__sagemath_symbolics import exp, pi, sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import convolve, displacement, inverse_helmholtz, partial, shifted
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def rate_of(rate):
    centers = np.arange(128) * 0.1
    start = {'u': np.exp(-((centers - 6.4) ** 2))}
    line = Element('line', states=start, constants={'k': 2.0}, space=LatticeSpace(128, spacing=0.1))
    laws = lambda s: [DynamicLaw(target=s.get_value('line.u').diff(s.get_value('time')), rate=rate(s))]
    interaction = Interaction('rate', laws=laws)
    system = System(components=[line, interaction])
    return system.prepare().simulate(horizon=np.arange(5) * 0.05).get_values('line.u')


def smoothing(s):
    kernel = exp(-displacement(0) ** 2) / sqrt(pi)
    return convolve(s.get_value('line.u'), kernel) - s.get_value('line.u')


def screened_drift(s):
    return partial(inverse_helmholtz(s.get_value('line.u'), s.get_value('line.k')), 0)


def look_ahead(s):
    u = s.get_value('line.u')
    return shifted(u, [0.25 + u]) - u


{rate.__name__: rate_of(rate)[-1].sum().round(3) for rate in (smoothing, screened_drift, look_ahead)}
```

The bump starts with a total of 17.725, the integral $\sqrt{\pi}$ divided by the spacing 0.1. Smoothing and the
screened drift keep this total, since each rate sums to zero over the periodic line. The look ahead lowers it to
16.691, because its distance depends on the field, so the reads ahead no longer balance the values they replace.

These operators of `skcomplex.components.laws.utils` read beyond the nearest sites, and a law writes them as a textbook
does.

| Operator | What it is |
| --- | --- |
| `inverse_helmholtz(expression, screening=0, boundary=None)` | The solution $\psi$ of $(\nabla^2 - k^2) \psi = f$ for the screening $k$ and the expression $f$ |
| `convolve(expression, kernel, radius=None)` | The sum of the expression over the sites of a lattice against a kernel |
| `shifted(expression, offset, order=1)` | The expression read at a physical displacement, one entry per axis |
| `cumulative_integral(expression, axis, reverse=False)` | The integral of the expression along one axis, from the start of the domain to every site |

`inverse_helmholtz(u)` solves the Poisson equation. It runs on spectral fields, and on finite-difference lattices with
periodic, zero-flux, or fixed edges, where the fast transforms of SciPy invert the stencil that `laplacian` uses. On
networks and meshes it uses a sparse factorization. An operand that mixes states of different boundaries needs
`boundary=`.

The kernel of `convolve` is written in the symbols `displacement(axis)` and the constants, and it is sampled when the
problem compiles. It wraps around periodic edges and is cut at fixed and zero-flux edges, where the operand is padded
with the fixed value or its mirror image.

The offset of `shifted` may depend on the states. A displacement of whole sites reads the neighbour tables and stays
compilable to Numba. Any other displacement interpolates with `order=1` or `order=3`, following the boundary of the
field. `cumulative_integral` with `reverse=True` integrates from every site to the end.

On a [`PhaseSpace`](../core_components/spaces.md#phasespace), a convolution acts along the position axes at every
class, and `integral_transform` integrates over the class axes against a kernel of two points that need not be a
function of their displacement, as [phase-space fields](phase_space_fields.md) describes.

The stencil operators read a nonlocal result at the neighbouring sites, so `partial` and `gradient` apply to an
inverted streamfunction. Laws with these operators run on the NumPy backend, except reads of whole sites. The sparsity
pattern of the Jacobian marks a convolution as coupling the sites within its radius, and an inversion as dense. Implicit
solvers therefore stay correct but slow, and explicit or exponential solvers suit these laws best. An observable may
use the operators too, which streams a streamfunction as an image.

`prepare` rejects four misuses with a `ValidationError` that names each issue with the path of the law and a fix.

| Code | The misuse |
| --- | --- |
| `law-space` | A convolution or a shifted read on a network or a mesh, or a spectral operator on a lattice without periodic edges |
| `kernel-state` | A kernel that reads a state |
| `screening` | A screening that reads a state or whose square can be negative |
| `operator-spaces` | An operand that reads fields of more than one space |

## Coupling through a function of both ends

Sites of a field can couple without an operator. `neighbors(expression)` of `skcomplex.components.laws.utils` sums
a function of each site and one neighbour over the neighbours of every site, and reads a fixed boundary value as
`laplacian` does. In the expression, `s.get_value('cells.u')` is the value of the site and `s.get_value('cells.other').u` that of
the neighbour. Each cell of a periodic ring of 32 exchanges a fifth of its difference with each neighbour, starting from
one unit at cell 16.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def exchange_laws(s):
    u = s.get_value('cells.u')
    return [DynamicLaw(target=u.diff(s.get_value('time')), rate=neighbors(0.2 * (s.get_value('cells.other').u - u)))]


cells = Element('cells', states={'u': np.eye(32)[16]}, space=LatticeSpace(32))
exchange = Interaction('exchange', laws=exchange_laws)
trajectory = System(components=[cells, exchange]).prepare().simulate(horizon=np.arange(5) * 0.5)
trajectory.get_values('cells.u')[-1].sum().round(6)
```

The total stays at 1.0 after two units of time, since each exchange moves as much into one cell as out of the other.

A constant times the difference of the neighbour and the site becomes `laplacian`, so spectral and finite-element fields keep their
own operator.

The gallery uses these operators in its scripts. The [neural field of Amari][amari-neural-field] holds a bump of
activity with a convolution, the [double gyre][double-gyre] streams the streamfunction of a closed basin, the [GKT
traffic][gkt-traffic] brakes on the traffic read ahead, and the [active viscoelastic gel][active-viscoelastic-gel]
solves its force balance at every step.

[active-viscoelastic-gel]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/active_matter/plot_active_viscoelastic_gel.py
[amari-neural-field]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/neuroscience/plot_amari_neural_field.py
[brusselator]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/pattern_formation/plot_brusselator.py
[burgers]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_burgers.py
[complex-ginzburg-landau]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/pattern_formation/plot_complex_ginzburg_landau.py
[decaying-turbulence]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_decaying_turbulence.py
[double-gyre]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/oceanography/plot_double_gyre.py
[fisher-kpp]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_fisher_kpp.py
[fitzhugh-nagumo]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/neuroscience/plot_fitzhugh_nagumo.py
[gkt-traffic]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/traffic/plot_gkt_traffic.py
[gray-scott]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/pattern_formation/plot_gray_scott.py
[heat-diffusion]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/heat/plot_heat_diffusion.py
[heat-l-shape]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/heat/plot_heat_l_shape.py
[kuramoto-sivashinsky]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_kuramoto_sivashinsky.py
[pheromone-foraging]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/collective_behaviour/plot_pheromone_foraging.py
[rayleigh-benard]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_rayleigh_benard.py
[schnakenberg]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/pattern_formation/plot_schnakenberg.py
[shallow-water]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_shallow_water.py
[swift-hohenberg]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/pattern_formation/plot_swift_hohenberg.py
