# Kinds of dynamics

This page shows where the classes of each kind of dynamics live, and how `prepare` turns the laws of a system into a
problem that a [solver](../glossary.md#solver) runs. A kind of dynamics is the form of the change, such as rates in
continuous time, local rules on a lattice, or operators on a quantum state.

The tags of a system name its kind. Here an epidemic of 990 susceptible and 10 infected people runs for 160 days. The
infection moves people from `S` to `I` at the rate `beta S I`, and the recovery moves them from `I` to `R` at the rate
`gamma I`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def spread(s):
    infections, recoveries = s.beta * s.S.x * s.I.x, s.gamma * s.I.x
    return [
        DynamicLaw(target={s.S.x: -1, s.I.x: +1}, rate=infections, label='infections'),
        DynamicLaw(target={s.I.x: -1, s.R.x: +1}, rate=recoveries, label='recoveries'),
    ]


people = [Element(name, values={'x': size}) for name, size in {'S': 990.0, 'I': 10.0, 'R': 0.0}.items()]
roles = {'S': 'S', 'I': 'I', 'R': 'R'}
epidemic = Interaction('epidemic', roles=roles, constants={'beta': 0.0003, 'gamma': 0.1}, laws=spread)
system = System(elements=people, interactions=[epidemic]).prepare()
tags = system.get_tags().system_tags
sorted(tags.laws), sorted(tags.time), system.simulate(horizon=160).get_values('R.x')[-1].round(1)
```

The tags read `['rate']` and `['continuous']`, so the system returns rates in continuous time and `prepare` picks a
solver of ordinary differential equations. After 160 days, 941.2 people have recovered.

Some kinds of dynamics, such as lattice dynamics or operator dynamics, serve few systems. None of them is a package of
its own. Its laws, elements, and spaces are components of the core, and its compiler passes, solvers, and visuals are
parts of the engine, beside those of every other kind.

## Where each kind lives

The table below finds the classes that a kind of dynamics needs. The column "Core" names the components you build a
system from, and the column "Engine" names what compiles and runs them.

| Kind | Core | Engine |
| --- | --- | --- |
| agents | [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with a rule on a group, `pairs` | the agents passes, `MesaSolver` |
| lattices | [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with a neighbourhood, [`relax`](../core_components/laws.md#relax), [`Element`](../core_components/elements.md#element) with `space=`, [`LatticeSpace`](../core_components/spaces.md#latticespace), [`StaticLaw`](../core_components/laws.md#staticlaw) | `LatticeSolver` |
| finitely generated groups | `DynamicLaw`, with the space and the neighbourhood of [the group automata of the gallery][cayley] | `LatticeSolver` |
| rewriting | the [production][productionlaw] and [substitution][substitutionlaw] rules, the [words][wordelement], and the [patches][patchelement] of the gallery | the compiler, the solver, and the visual of the same shared code |
| operator | `local_operator`, `dagger`, and a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose `rate` and jumps are operators, with the [subsystem element][quantum] of the gallery, as in [quantum systems](quantum_systems.md) | the operator compiler, `UnitarySolver`, `LindbladSolver`, and `JumpTrajectoriesSolver` |
| fields | [`Element`](../core_components/elements.md#element) with `space=`, `LatticeSpace(scheme=...)`, [`CellComplexSpace`](../core_components/spaces.md#cellcomplexspace) of a mesh, `laplacian` and the other operators | the fields passes, `SplitSolver`, `SplitSolver(method='crank-nicolson')`, `RungeKuttaSolver(method='ssprk')` |
| kinetics | [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with a rate of [`bilinear`](kinetic_systems_of_active_particles.md#the-bilinear-form), `moment` | the encounter passes, `KineticSolver` |
| fractional | [`fractional`](../core_components/laws.md#fractional)`(x, alpha)` with `alpha` in `(0, 1)`, [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with `noise_params={'hurst': ...}` | the fractional passes, `FractionalSolver`, `FractionalSolver(method='grunwald-letnikov')`, `FractionalEulerMaruyamaSolver` |
| topology | jumps of a `DynamicLaw` that change `node`, `edge`, and `hyperedge` counts | the topology passes |
| particles | a vector position `x` with laws of `x.diff(t, 2)`, `neighbors` within `Neighborhood('radius')`, [gradients of a potential][gradientinteraction] | `SymplecticSolver`, `SymplecticSolver(order=4)`, `LammpsSolver` |
| control | allowed values in `Annotated`, [`StaticLaw`](../core_components/laws.md#staticlaw)`(objective=integral(cost), over=controls)` | `OptimalControlSolver(method='pontryagin')`, `OptimalControlSolver` |

`prepare` compiles a system into the problem of its form, and `simulate` runs it. You never name the compiler of a
form that the library ships. An element can name the compiler of its system, as the words and patches of the gallery
name the [rewriting compiler][rewriting-compiler]. A system of operator elements compiles with the operator compiler,
and every other system with the pass compiler. A pass is one step of that compiler, and it lowers each law to the
problem of its form, such as a right-hand side of an ordinary differential equation.

A package of your own can bring a form of its own. Its compiler derives from `BaseCompiler` of
`skcomplex.engine.compile`, with passes on `BasePass` and lowerings on `BaseLowering`. An element or a value of the
package names it, as the [subsystem element][quantum] of the gallery names the operator compiler, and `prepare`
chooses it by itself. This is the one hook to the compiled form. The compiler has two main public methods.

- `prepare(system)` validates its settings and the system, and sets `report_`, the issues it found.
- `apply(initial_state)` raises the errors of the report, sets `problem_`, the problem, and sets `solver_`, the solver
  it names for the problem.

[cayley]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/computer_science/automata/_cayley.py
[gradientinteraction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#gradientinteraction
[patchelement]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#patchelement
[productionlaw]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#production
[quantum]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/quantum.py
[rewriting-compiler]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/rewriting/_rewriting_compiler.py
[substitutionlaw]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#substitution
[wordelement]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#wordelement
