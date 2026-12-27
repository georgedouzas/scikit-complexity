# Kinds of dynamics

A kind of dynamics is the form of the change, such as rates in continuous time, local updates on a lattice, or operators
on a quantum state. `prepare` turns the laws of a system into the problem of its kind, and a
[solver](../glossary.md#solver) runs that problem.

The tags of a system name its kind. A pill of 100 milligrams dissolves in the gut and the drug passes into the blood at
the rate $k_a G$, where $G$ is the amount left in the gut. The kidneys clear it from the blood at the rate $k_e B$,
where $B$ is the amount in the blood. A target that maps values to their changes moves the amount from one element to
another, so the drug is never lost.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def pharmacokinetics(s):
    absorption, elimination = s.ka * s.gut.x, s.ke * s.blood.x
    return [
        DynamicLaw(target={s.gut.x: -1, s.blood.x: +1}, rate=absorption, label='absorption'),
        DynamicLaw(target={s.blood.x: -1, s.cleared.x: +1}, rate=elimination, label='elimination'),
    ]


body = [Element(name, values={'x': dose}) for name, dose in {'gut': 100.0, 'blood': 0.0, 'cleared': 0.0}.items()]
roles = {'gut': 'gut', 'blood': 'blood', 'cleared': 'cleared'}
drug = Interaction('drug', roles=roles, constants={'ka': 1.0, 'ke': 0.2}, laws=pharmacokinetics)
system = System(elements=body, interactions=[drug]).prepare()
tags = system.get_tags().system_tags
run = system.simulate(horizon=np.arange(25.0))
blood = run.get_values('blood.x')
cleared = run.get_values('cleared.x')[-1]
sorted(tags.laws), sorted(tags.time), int(blood.argmax()), blood.max().round(1), cleared.round(1)
```

The tags read `['rate']` and `['continuous']`, so the laws give rates in continuous time and `prepare` picks a solver of
ordinary differential equations. The blood holds most drug after 2 hours, 66.9 milligrams, close to the exact peak time
$\ln(k_a / k_e) / (k_a - k_e) \approx 2.01$ hours. After a day the kidneys have cleared 99.0 milligrams.

## Where each kind lives

The table finds the classes that a kind of dynamics needs. The column "Core" names the components you build a
system from, and the column "Engine" names what compiles and runs them.

| Kind | Core | Engine |
| --- | --- | --- |
| Agents | [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with an update function on a group, `pairs` | the agents passes, `MesaSolver` |
| Lattices | [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with a neighbourhood, [`relax`](../core_components/laws.md#relax), [`Element`](../core_components/elements.md#element) with `space=`, [`LatticeSpace`](../core_components/spaces.md#latticespace), [`StaticLaw`](../core_components/laws.md#staticlaw) | `LatticeSolver` |
| Finitely generated groups | `DynamicLaw`, with the space and the neighbourhood of [the group automata of the gallery][cayley] | `LatticeSolver` |
| Rewriting | the [production][productionlaw] and [substitution][substitutionlaw] rules, the [words][wordelement], and the [patches][patchelement] of the gallery | the compiler, the solver, and the visual of the same shared code |
| Operator | `local_operator`, `dagger`, and a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose `rate` and jumps are operators, with the [subsystem element][quantum] of the gallery, as in [quantum systems](quantum_systems.md) | the operator compiler, `UnitarySolver`, `LindbladSolver`, and `JumpTrajectoriesSolver` |
| Fields | [`Element`](../core_components/elements.md#element) with `space=`, `LatticeSpace(scheme=...)`, [`CellComplexSpace`](../core_components/spaces.md#cellcomplexspace) of a mesh, `laplacian` and the other operators | the fields passes, `SplitSolver`, `SplitSolver(method='crank-nicolson')`, `RungeKuttaSolver(method='ssprk')` |
| Kinetics | [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with a rate of [`bilinear`](kinetic_systems_of_active_particles.md#the-bilinear-form), `moment` | the encounter passes, `KineticSolver` |
| Fractional | [`fractional`](../core_components/laws.md#fractional)`(x, alpha)` with `alpha` in `(0, 1)`, [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with `noise_params={'hurst': ...}` | the fractional passes, `FractionalSolver`, `FractionalSolver(method='grunwald-letnikov')`, `FractionalEulerMaruyamaSolver` |
| Topology | jumps of a `DynamicLaw` that change `node`, `edge`, and `hyperedge` counts | the topology passes |
| Particles | a vector position `x` with laws of `x.diff(s.t, 2)`, `neighbors` within `Neighborhood('radius')`, [gradients of a potential][gradientinteraction] | `SymplecticSolver`, `SymplecticSolver(order=4)`, `LammpsSolver` |
| Control | allowed values in `Annotated`, [`StaticLaw`](../core_components/laws.md#staticlaw)`(objective=integral(cost), over=controls)` | `OptimalControlSolver(method='pontryagin')`, `OptimalControlSolver` |

`prepare` compiles a system into the problem of its form, and `simulate` runs it. You never name the compiler of a
form that the library ships. An element can name the compiler of its system, as the words and patches of the gallery
name the [rewriting compiler][rewriting-compiler]. A system of operator elements compiles with the operator compiler,
and every other system with the pass compiler. That compiler runs in passes, steps that each turn one kind of law into
the problem of its form, such as the right-hand side of an ordinary differential equation.

A package of your own can bring a form of its own. Its compiler derives from `BaseCompiler` of
`skcomplex.engine.compile`, with passes on `BasePass` and lowerings on `BaseLowering`. An element or a value of the
package names it, as the [subsystem element][quantum] of the gallery names the operator compiler, and `prepare`
chooses it by itself. The compiler has two main public methods. `prepare(system)` checks its own arguments and the
system, and sets `report_` to the issues it found. `apply(initial_state)` raises the errors of that report, and sets
`problem_` to the problem and `solver_` to the solver it names for the problem.

[cayley]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/computer_science/automata/_cayley.py
[gradientinteraction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#gradientinteraction
[patchelement]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#patchelement
[productionlaw]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#production
[quantum]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/quantum.py
[rewriting-compiler]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/rewriting/_rewriting_compiler.py
[substitutionlaw]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#substitution
[wordelement]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#wordelement
