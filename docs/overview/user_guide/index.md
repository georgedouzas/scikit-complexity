# User guide

The pages follow the work of a modeler in order. You start from a system, change it, build a system of your own, and
then simulate, analyse, evaluate, calibrate, and share it. Each page builds on the ones before it. The first run is an
epidemic with an infection and a recovery.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.systems import System


def spread(s):
    infected, recovered = 0.0003 * s.get_value('S.x') * s.get_value('I.x'), 0.1 * s.get_value('I.x')
    return [
        DynamicLaw(target=s.get_value('S.x').diff(s.get_value('time')), rate=-infected),
        DynamicLaw(target=s.get_value('I.x').diff(s.get_value('time')), rate=infected - recovered),
        DynamicLaw(target=s.get_value('R.x').diff(s.get_value('time')), rate=recovered),
    ]


people = [Element(name, states={'x': count}) for name, count in (('S', 990.0), ('I', 10.0), ('R', 0.0))]
epidemic = Interaction('epidemic', laws=spread)
sir = System(components=[*people, epidemic])
sir.prepare().simulate(horizon=160).get_values('I.x').max().round()
```

The epidemic peaks at 304 infected people out of 1000 within the 160 days of the horizon.

## Where the ready-made systems are

The library holds the components that systems are built from, and no system of a field. Every system that earlier
releases exported from `skcomplex.systems`, such as `SIRSystem`, is now a script of the
[gallery](https://georgedouzas.github.io/scikit-complexity), grouped by field and subfield. The package
`skcomplex.systems` holds `BaseSystem` and `System` alone.

A script defines its system as a class, runs it, plots it, and checks its results against theory or data. To use one,
copy it.

1. Find the example in the gallery and open its script, such as
   [`plot_lotka_volterra.py`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py).
2. Copy the class into a module of your own. Its imports from `skcomplex` need no change.
3. Copy the classes it imports from `shared` too. The page of the example links the source of each module under Shared
   code. They are part of the repository and not of the installed package.
4. Change its params or its components as [Change it](change_it.md) shows, since the copy is yours.

## If you know scikit-learn

The components you build are estimators, and the analyses and experiments you run on them are functions.

| scikit-learn | scikit-complexity |
| --- | --- |
| an estimator, such as `Ridge`, with `get_params`, `set_params`, and `clone` | a component of a system, an element, an interaction, a space, or a system |
| `Pipeline` | `System`, the composite of elements, interactions, and nested systems, with nested params such as `gravity__g` |
| `fit` | `prepare`, which turns the laws into equations and chooses a solver |
| `predict` | `simulate`, which returns a `TrajectoryResult` |
| estimator tags | capability tags, from `get_tags()` |
| `solver=` of `LogisticRegression`, `metric_params` | `solver=` of a system, a name such as `'gillespie'` or a solver such as `ScipyODESolver()`, with `solver_params` |
| `n_jobs` | `backend=`, a name such as `'numba'` or a backend, with `backend_params` |
| `sklearn.metrics` | the analysis functions, such as `lyapunov` and `entropy` |
| `sklearn.model_selection` | the experiment functions of `skcomplex.experiments` |
| `validation_curve` and repeated cross-validation | the experiment functions, such as `sweep` and `ensemble` |
| `GridSearchCV` | `calibrate`, which returns the fitted system in its result |

A [system](glossary.md#system) stores the params it was built with. `set_params` changes them, and `clone` copies
them. `prepare` gets the system ready once, and `simulate`, the analyses, and the experiments read it and return frozen
results. They never change its params.

## The running examples

Four small systems come back on many pages, each built on one kind of law. The README builds them, and the pages below
take them further.

- **A falling ball.** `Element('ball', states={'x': 10.0}, constants={'m': 1.0})` and a gravity with the constant `g`, whose
  `DynamicLaw` says that $x'' = -g$. It shows states, constants, equations, and one prepared system run many times.
- **A reaction network.** The reaction $A + B \to C$ as a jump of a `DynamicLaw` that removes one `A` and one `B` and
  adds one `C`. It runs as random jumps with `GillespieSolver` and as rate equations with `ScipyODESolver`, by changing
  only `solver=`.
- **Heat in a rod.** One value `u` per cell of a `LatticeSpace`, with
  `DynamicLaw(target=u.diff(t), rate=D * laplacian(u))`. It shows elements with one member per site and the operators of
  a space.
- **The Ising model.** One spin per site of a square lattice, with its energy over the temperature as the `objective` of
  a `StaticLaw`, sampled by `MetropolisSolver`. It shows objectives, sampling solvers, and sweeps over a param.

The four look like this in one block, with the reaction built once for each solver. The README explains each line.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import laplacian, neighbors
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.solvers import MetropolisSolver, ScipyODESolver
from skcomplex.systems import System

gravity = Interaction(
    'gravity',
    constants={'g': 9.81},
    laws=lambda s: [DynamicLaw(target=s.get_value('ball.x').diff(s.get_value('time'), 2), rate=-s.get_value('g'))],
)
ball = System(components=[Element('ball', states={'x': 10.0}, constants={'m': 1.0}), gravity])

bind = Interaction(
    'bind',
    laws=lambda s: [
        DynamicLaw(
            jumps={
                'jump': {
                    'frequency': 0.01 * s.get_value('A.n') * s.get_value('B.n'),
                    'change': {s.get_value('A.n'): -1, s.get_value('B.n'): -1, s.get_value('C.n'): +1},
                }
            }
        )
    ],
)
molecules = [Element(name, states={'n': n}) for name, n in (('A', 100), ('B', 80), ('C', 0))]
jumps = System(components=[*molecules, bind])
mean = System(components=[*molecules, bind], solver=ScipyODESolver())

start = np.zeros(21)
start[10] = 1.0
rod = Element('rod', states={'u': start}, space=LatticeSpace(21, boundary={'u': ('fixed', 0.0)}))
conduction = Interaction(
    'conduction',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('rod.u').diff(s.get_value('time')), rate=laplacian(s.get_value('rod.u')))
    ],
)
heat = System(components=[rod, conduction])

nearest = Neighborhood('lattice', {'offsets': ((-1, 0), (0, -1), (0, 1), (1, 0))})


def ising(s):
    spin = s.get_value('spins.spin')
    return [StaticLaw(objective=-spin * sum(neighbors(spin, kind='each', neighborhood=nearest)) / 1.5, over=spin)]


spins = Element('spins', states={'spin': np.ones(256)}, space=LatticeSpace((16, 16)))
magnet = System(
    components=[spins, Interaction('ising', laws=ising)],
    solver=MetropolisSolver(moves={'spins.spin': 'flip'}, neighborhood=nearest),
)
[system.prepare().form_ for system in (ball, jumps, mean, heat, magnet)]
```

The five systems are ordinary differential equations, a jump process, ordinary differential equations again, ordinary
differential equations with one equation per cell, and Monte Carlo sampling. You never named the problem. `prepare`
worked it out from the laws and the solver.

## Two ways in

You can start from the gallery or from the components.

- **Copy a system of the gallery.** Find a script close to your problem, copy its class, and change it, as the section
  [Where the ready-made systems are](#where-the-ready-made-systems-are) describes.
- **Build a custom system.** Write elements and interactions with `skcomplex.components`, put them in a `System`
  of `skcomplex.systems`, run it with `prepare().simulate(horizon)`, and study the results with
  `skcomplex.analysis`.

Every system of the gallery is written with the same classes as a custom one, so its script also serves as a pattern.

## The order of the guide

Read the pages in order. Each line says what you can do after reading the page.

1. [Install](install.md). Install the library with the extras your system needs.
2. [Change it](change_it.md). Give a system your own params, replace its components, and nest it in
   a larger system.
3. [Learn the core components](core_components/index.md). Know how elements, interactions, laws, spaces, and systems
   fit together. The reference pages on [elements](core_components/elements.md),
   [interactions](core_components/interactions.md), [laws](core_components/laws.md),
   [spaces](core_components/spaces.md), and [systems](core_components/systems.md) explain each class, and
   [Choosing components](core_components/choosing_components.md) leads from the features of a problem to its components.
4. [Build a custom system](build_a_custom_system/index.md). Write a model of hares and lynx from the components of the
   library.
5. [Check a system](check.md). Read the tags and requirements of components, and fix the validation errors a builder
   meets most.
6. [Simulate](simulate.md). Choose the params of a run, the solver, and the backend, and read the trajectory a run
   returns.
7. [Analyse](analyse.md). Find the analyses that apply to a system and read their results.
8. [Evaluate](evaluate.md). Compare a model with data and judge the fit and the identifiability of its params.
9. [Calibrate](calibrate.md). Fit the params of a system to data with each method of `calibrate`.
10. [Run experiments](run_experiments.md). Sweep params, run ensembles, measure sensitivity, and compare scenarios
    over many runs.
11. [Visualise](observe.md). Stream a run to the Rerun viewer and plot trajectories and results.
12. [Share](share.md). Turn a model into a script of the gallery with its checks.
13. [Extend the library](extend_the_library.md). Give the general classes the words of your field, and find where a
    new component belongs.
14. [Case studies](case_studies/index.md). Follow one system of each of three fields through the whole workflow,
    against data or an exact result.

The [glossary](glossary.md) defines the terms of the guide, and [Troubleshooting](troubleshooting.md) shows each error
of the library with its cause and its fix.
