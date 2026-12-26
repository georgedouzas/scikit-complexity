[black badge]: <https://img.shields.io/badge/%20style-black-000000.svg>
[black]: <https://github.com/psf/black>
[pydocstringformatter badge]: <https://img.shields.io/badge/%20formatter-pydocstringformatter-fedcba.svg>
[pydocstringformatter]: <https://github.com/DanielNoord/pydocstringformatter>
[ruff badge]: <https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v1.json>
[ruff]: <https://github.com/charliermarsh/ruff>
[mypy badge]: <http://www.mypy-lang.org/static/mypy_badge.svg>
[mypy]: <http://mypy-lang.org>
[properdocs badge]: <https://img.shields.io/badge/docs-properdocs-blue.svg?style=flat>
[properdocs]: <https://properdocs.org>
[pip-audit badge]: <https://img.shields.io/badge/security-pip--audit-green>
[pip-audit]: <https://github.com/pypa/pip-audit>
[bandit badge]: <https://img.shields.io/badge/security-bandit-yellow>
[bandit]: <https://github.com/PyCQA/bandit>
[pytest badge]: <https://img.shields.io/badge/tests-pytest-blue>
[pytest]: <https://github.com/pytest-dev/pytest>
[coverage badge]: <https://img.shields.io/badge/coverage-pytest--cov-blue>
[coverage]: <https://github.com/nedbat/coveragepy>
[interrogate badge]: <https://img.shields.io/badge/docstring-interrogate-blue>
[interrogate]: <https://github.com/econchick/interrogate>
[pre-commit badge]: <https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit>
[pre-commit]: <https://github.com/pre-commit/pre-commit>
[nox badge]: <https://img.shields.io/badge/%F0%9F%A6%8A-Nox-D85E00.svg>
[nox]: <https://github.com/wntrblm/nox>
[version badge]: <https://img.shields.io/pypi/v/scikit-complexity.svg>
[pythonversion badge]: <https://img.shields.io/pypi/pyversions/scikit-complexity.svg>
[downloads badge]: <https://img.shields.io/pypi/dd/scikit-complexity>
[discussions]: <https://github.com/georgedouzas/scikit-complexity/discussions>
[discussions badge]: <https://img.shields.io/github/discussions/georgedouzas/scikit-complexity>
[ci]: <https://github.com/georgedouzas/scikit-complexity/actions?query=workflow>
[ci badge]: <https://github.com/georgedouzas/scikit-complexity/actions/workflows/ci.yml/badge.svg?branch=main>
[doc]: <https://github.com/georgedouzas/scikit-complexity/actions?query=workflow>
[doc badge]: <https://github.com/georgedouzas/scikit-complexity/actions/workflows/doc.yml/badge.svg?branch=main>

# scikit-complexity

| Category          | Tools    |
| ------------------| -------- |
| **Development**   | [![black][black badge]][black] [![ruff][ruff badge]][ruff] [![mypy][mypy badge]][mypy] [![pydocstringformatter][pydocstringformatter badge]][pydocstringformatter] |
| **Testing**       | [![pytest][pytest badge]][pytest] [![coverage][coverage badge]][coverage] [![interrogate][interrogate badge]][interrogate] |
| **Security**      | [![pip-audit][pip-audit badge]][pip-audit] [![bandit][bandit badge]][bandit] |
| **Automation**    | [![nox][nox badge]][nox] [![pre-commit][pre-commit badge]][pre-commit] |
| **Package**       | ![version][version badge] ![pythonversion][pythonversion badge] ![downloads][downloads badge] |
| **Documentation** | [![properdocs][properdocs badge]][properdocs]|
| **Communication** | [![discussions][discussions badge]][discussions] |

## Overview

`scikit-complexity` is a Python library for complex systems, such as a swinging pendulum, a chemical reaction, an epidemic, a
market, opinions spreading through a society, an electric circuit, a random walk, or the Game of Life. You write down the parts ie
elements, interactions and laws. The library turns that into equations, solves them, and lets you observe the simulation of the
system in the [Rerun](https://rerun.io) viewer.

Each field usually has its own tools for this, with its own conventions, so a model from one field is hard to reuse in another.
`scikit-complexity` uses the same few pieces, named the way [scikit-learn](https://scikit-learn.org) names things. If you have
fitted a model with scikit-learn, you already know most of the concepts:

The examples below follow one system, the first one of classical mechanics: a ball that falls under constant gravity.
By Newton's second law, `m x'' = -m g`, its mass cancels, so its height `x` follows `x'' = -g`. The exact solution,
`x(t) = x0 + v0 t - g t² / 2` from the start height `x0` and the start velocity `v0`, lets you check every number the
code prints.

An `Element` is a part of the system, such as a ball. It holds values. A value is a property of an element or an
interaction, such as the height of the ball or the acceleration of gravity. Here the ball starts at a height `x` of 10
metres and has a mass `m` of 1 kilogram.

```python
from skcomplex.components.elements import Element

ball = Element('ball', values={'x': 10.0, 'm': 1.0})
```

An `Interaction` connects elements, such as gravity pulling the ball. Its roles name the elements it acts on, here the
ball as its target. It can hold values of its own, such as the acceleration `g` of gravity, and it holds the laws. A law
is a rule that values follow. A `DynamicLaw` says how values change over time. A `StaticLaw` gives a condition the
values meet at every moment, either an equation, such as the currents that meet at a node of a circuit adding up to
zero, or a quantity they minimise, such as the cost of a diet. The function `laws` gets the symbols of the interaction
in `s`: `s.target.x` is the height of the ball, `s.t` is the time, and `s.g` is the acceleration. Its law says that
`x'' = -g`.

```python continuation
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw


def laws(s):
    return [DynamicLaw(target=s.target.x.diff(s.t, 2), rate=-s.g)]


gravity = Interaction('gravity', roles={'target': 'ball'}, constants={'g': 9.81}, laws=laws)
```

A `System` holds elements and interactions, as a scikit-learn `Pipeline` holds its steps.

```python continuation
from skcomplex.systems import System

earth = System(elements=[ball], interactions=[gravity])
```

`system.prepare()` plays the part of `pipeline.fit(X, y)`. It turns the laws into equations and chooses a solver for
them.

```python continuation
earth.prepare()
```

`system.simulate(horizon)` plays the part of `pipeline.predict(X)`. It runs the system and returns its values at
the times of the horizon, here every quarter of a second for 1 second.

```python continuation
import numpy as np

trajectory = earth.simulate(horizon=np.arange(5) * 0.25)
trajectory.get_values('ball.x').round(3).tolist()
```

The ball is at 10, 9.693, 8.774, 7.241, and 5.095 metres at times 0.0, 0.25, 0.5, 0.75 and 1.0, as `10 - 9.81 t² / 2` predicts.
What `prepare` works out goes to attributes that end in an underscore, as the learned attributes of scikit-learn, such as `coef_`,
do.

```python continuation
earth.equations_, earth.solver_
```

`prepare` turned the law into two first-order equations: the height changes at the velocity `ball.x'`, and the velocity
changes at `-gravity.g`. These are ordinary differential equations, so it chose `ScipyODESolver`, which steps through
time and keeps the error below a relative `1e-6` and an absolute `1e-9`.

The laws split the values into two kinds. A state is a value that a law changes, such as the height of the ball. A
constant is a value that no law changes, such as the mass of the ball or the acceleration of gravity.

```python continuation
earth.states_, earth.constants_
```

The states are the height `ball.x` and the velocity `ball.x'`, which `prepare` adds because the law is of second order.
The constants are the mass `ball.m` and the acceleration `gravity.g`.

`get_params` returns the params of the system under nested names, as it returns the params of a scikit-learn
estimator. They are everything the system was built with: the start values of the states, such as the height
`ball__x` the ball starts from, the constants, such as the mass `ball__m` and the acceleration `gravity__g`, and the
other arguments, such as `solver`. So `system.set_params(ball__x=5.0)` changes where the ball starts as
`pipeline.set_params(svc__C=10)` changes the classifier.

```python continuation
params = earth.get_params()
params['ball__x'], params['ball__m'], params['gravity__g'], params['solver']
```

The ball starts at 10 metres with a mass of 1 kilogram, gravity is 9.81, and the solver is still `'auto'`, since the
solver `prepare` chose is in `solver_`.

`system.prepare(data)` can also start a run from other values, as `pipeline.fit(X, y)` learns from data. Here the ball
is thrown up at 3 metres per second. The data leave the params as they are, as `fit` leaves the params of a
pipeline.

```python continuation
earth.prepare({"ball.x'": 3.0})
earth.simulate(horizon=[0.0, 1.0]).get_values('ball.x').round(3).tolist(), earth.get_params()['ball__x']
```

After 1 second the ball is 8.095 metres high, as `10 + 3 - 9.81 / 2` gives, and `ball__x` is still 10.

The solver is a param too. The equations of the ball are linear in its height and velocity, so they can be solved
exactly. `ExactLinearSDESolver` computes the solution at every frame with no approximation. A numerical solver takes its
own params in `solver_params`, such as `solver_params={'rtol': 1e-10}` for `ScipyODESolver`.

```python continuation
earth.set_params(solver='exact_linear_sde').prepare()
heights = earth.simulate(horizon=np.arange(5) * 0.25).get_values('ball.x')
type(earth.solver_).__name__, float(np.abs(heights - (10 - 9.81 * (np.arange(5) * 0.25) ** 2 / 2)).max())
```

The heights now differ from the formula by about `1e-15`, the rounding of floating point numbers.

`clone` copies the system with its params, as it copies a scikit-learn estimator, and `set_params` changes a
param by its nested name. Here the copy moves to the Moon, and the ball is thrown up at 3 metres per second.

```python continuation
from sklearn.base import clone

moon = clone(earth).set_params(gravity__g=1.62)
trajectory = moon.prepare({"ball.x'": 3.0}).simulate(horizon=np.arange(5) * 0.5)
moon.get_params()['gravity__g'], earth.get_params()['gravity__g'], trajectory.get_values('ball.x').round(4).tolist()
```

The Moon has a gravity of 1.62, and the Earth keeps 9.81. On the Moon the ball rises to 12.76 metres after 2 seconds,
as `10 + 3 * 2 - 1.62 * 2² / 2` gives.

The functions of `skcomplex.analysis` compute properties of a system or its runs, as `sklearn.metrics` does for a
model. `lyapunov` measures how fast two runs that start close together drift apart.

```python continuation
from skcomplex.analysis import lyapunov

exponents = lyapunov(trajectory).exponents
exponents.tolist()
```

Both exponents are 0, so two throws that start close together neither drift apart nor come together exponentially.

The functions of `skcomplex.experiments` run a system many times with different params, as
`sklearn.model_selection` does for a model. `sweep` runs the system once for each value of a param and scores
every run.

```python continuation
from skcomplex.experiments import sweep

heights = sweep(earth, {'gravity__g': [1.62, 3.71, 9.81]}, horizon=1, scoring={'height': 'ball.x'})
heights['score_height'].round(3).tolist()
```

Dropped from rest on the Moon, Mars, and the Earth, the ball is 9.19, 8.145, and 5.095 metres high after 1 second,
as `10 - g / 2` gives.

In short:

| Concept | In scikit-learn | What it is | Example | Code |
| --- | --- | --- | --- | --- |
| `System` | `Pipeline` | Holds elements, interactions, and other systems | A ball falling under the gravity of the Earth | `earth = System(elements=[ball], interactions=[gravity])` |
| `Element` | A named step | A part of the system and its values | A ball at a height of 10 metres, with a mass of 1 kilogram | `ball = Element('ball', values={'x': 10.0, 'm': 1.0})` |
| `Interaction` | A named step | Connects elements and changes their values through laws | Gravity pulling the ball | `gravity = Interaction('gravity', roles={'target': 'ball'}, constants={'g': 9.81}, laws=laws)` |
| `DynamicLaw`, `StaticLaw` | The objective function of the final step | A rule that values follow | The height of the ball falls with an acceleration of `g` | `def laws(s): return [DynamicLaw(target=s.target.x.diff(s.t, 2), rate=-s.g)]` |
| `system.prepare(data)` | `pipeline.fit(X, y)` | Gets the system ready to run, from the values of its elements or from data | The ball thrown up at 3 metres per second | `earth.prepare({"ball.x'": 3.0})` |
| `system.simulate(horizon, data)` | `pipeline.predict(X)` | Runs the system and returns its values over time | The height of the ball every quarter of a second for 1 second | `trajectory = earth.simulate(horizon=np.arange(5) * 0.25)` |
| `solver`, `solver_params` | The `solver` param of a step | The method that solves the equations, and its params | The exact solution in place of a numerical one | `earth.set_params(solver='exact_linear_sde')` |
| `get_params`, `set_params`, `clone` | The same methods | Read, change, and copy the params | A copy of the system moved to the Moon | `moon = clone(earth).set_params(gravity__g=1.62)` |
| `random_state` | The `random_state` param of a step | Makes random runs repeatable | The same random draws in every run | `earth.set_params(random_state=0)` |
| `skcomplex.analysis` | `sklearn.metrics` | Compute properties of a system or its runs | How fast two nearby runs drift apart | `exponents = lyapunov(trajectory).exponents` |
| `skcomplex.experiments` | `sklearn.model_selection` | Run a system many times with different params | The height after 1 second on the Moon, Mars, and the Earth | `heights = sweep(earth, {'gravity__g': [1.62, 3.71, 9.81]}, horizon=1, scoring={'height': 'ball.x'})` |

## Features

- **One interface for many kinds of dynamics.** Differential equations, stochastic processes, jump processes, discrete
  maps, cellular automata, agents, networks and hypergraphs, fields and partial differential equations, quantum
  systems, and systems that learn by gradient descent all run through `prepare` and `simulate`.
- **The problem is inferred.** The library reads the kinds of law of a system and decides what it is, such as
  ordinary differential equations for rates, a jump process for random events, a map for next values, or a
  minimisation for an objective. It then picks a default solver and compiles the system for NumPy, Numba, or JAX.
- **The solver is a param.** The same reaction network runs as random jumps or as rate equations by changing only
  `solver=`, as `LogisticRegression` changes `solver` beside `C`. A solver or a backend is a name, such as
  `solver='scipy_ode'` with `solver_params={'method': 'LSODA'}`, or an object.
- **Symbolic or numeric laws.** A law is a Sage symbolic expression, which you can inspect and solve exactly, or a
  Python function.
- **Live runs.** A simulation streams to Rerun as it runs, and drive data change its constants during the run.
- **Analyses and experiments.** The analysis functions range from Lyapunov exponents and entropy to network motifs,
  scaling laws, and system identification. The experiment functions run sweeps, sensitivity analyses,
  calibrations, and studies of basin stability.
- **Mature libraries underneath.** SciPy, NetworkX, Mesa, LAMMPS, QuTiP, JAX, and others do the numerical work.
- **Components of your own.** The systems of the gallery use the same public classes as you do, so each one is also
  an example for a system of your own.

## Installation

`scikit-complexity` supports Python 3.12, 3.13, and 3.14 on Linux and on macOS 13 or later with Apple silicon. It is
available on PyPI. On Python 3.14 the install builds `memory-allocator` from source, so it needs a C compiler.

```bash
pip install scikit-complexity
```

The core install includes Sage through the [passagemath](https://github.com/passagemath/passagemath) distributions,
Numba, Mesa, and Rerun. Windows has no passagemath wheels, so on
Windows the package runs in WSL. Optional extras add the libraries of one group of features, such as `physics-quantum`
for QuTiP or `analysis` for the series analyses, and `all` adds every extra:

```bash
pip install 'scikit-complexity[physics-quantum]'
pip install 'scikit-complexity[all]'
```

A feature whose extra is missing raises `MissingExtraError` with the install command. The
[Install](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/install/) page lists every extra with its
libraries and the features that need it.

For development, clone the repository and install the project with [PDM](https://github.com/pdm-project/pdm),
which installs through [uv](https://github.com/astral-sh/uv), so both must be installed:

```bash
git clone https://github.com/georgedouzas/scikit-complexity.git
cd scikit-complexity
pdm install -G all
```

## Usage

The library follows the conventions of scikit-learn. A system is built from components that hold values. It is
prepared once, as a model is fitted, and simulated many times, as a fitted model predicts:

- `prepare()` checks every component, works out the equations, chooses a solver, and returns the system.
- `prepare(data)` also takes the history of the system, such as start values and measured series.
- `simulate(horizon, data)` runs the prepared system over the horizon, an end time or the times of the frames, with
  data that drive its constants, and returns a trajectory, the values at every recorded time.
- `get_params`, `set_params`, and `clone` read, change, and copy the params, with nested names such as
  `gravity__g`.

Analyses and experiments are functions. An analysis measures a run, as `sklearn.metrics` scores a model, and an
experiment runs many copies of a system, as the model selection functions do.

You can start in two ways. Copy a ready-made system from a script of the gallery, or build a custom system from the
classes of `skcomplex`.

### Start from a system of the gallery

The [gallery](https://georgedouzas.github.io/scikit-complexity) holds systems of every field, one script each. A script
defines its system as a class, runs it, and checks its results. The package itself holds no system of a field, so you
copy the class into your own project and change it. The script
[`plot_lotka_volterra.py`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py)
holds the predators and prey of Lotka (1925) and Volterra (1926), and the
[user guide](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/#where-the-ready-made-systems-are)
says how to copy a script with the code it shares with others.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/lotka_volterra.png" alt="Prey and predators cycle" width="100%"><br><code>lotka_volterra</code><br><sub>Prey and predators cycle</sub></td>
    <td align="center" valign="top" width="33%"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/sir.png" alt="An epidemic rises and fades" width="100%"><br><code>sir</code><br><sub>An epidemic rises and fades</sub></td>
    <td align="center" valign="top" width="33%"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/wolf_sheep.png" alt="Wolves, sheep and grass on a grid" width="100%"><br><code>wolf_sheep</code><br><sub>Wolves, sheep and grass on a grid</sub></td>
  </tr>
</table>

### Build a custom system

A custom system has three kinds of component:

- An `Element` holds values, such as `Element('ball', values={'x': 10.0, 'm': 1.0})` for a ball at the height 10 with
  the mass 1.
- An `Interaction` binds elements through its roles and sets the laws that change their values. A class of your own
  sets them in `laws_` from its method `_prepare`, where `s` holds the values of the bound elements, the constants of
  the interaction, and the time `s.t`. A rule used once needs no class: `Interaction(label, roles=..., laws=...)`.
- A `System` holds the elements and the interactions, and optionally a space, a solver, and a backend.

A value that some law changes is a state, and every other value is a constant. Nobody declares which is which. A law
is a `DynamicLaw`, how values change over time, or a `StaticLaw`, which values are allowed or chosen, and every field
is given by keyword. The fields a system uses decide what problem it is and which solver runs it by default.

| Field | What it says | Example |
| --- | --- | --- |
| `DynamicLaw(target=x, rate=f)` | how fast a value changes, `dx/dt = f(x)` | a falling ball, heat in a rod |
| `DynamicLaw(target=x, noise=g)` | a random kick added to the rate, `dx = g(x) dW` | a stock price |
| `DynamicLaw(jumps={...})` | random events that change values by whole amounts | one reaction between two molecules |
| `DynamicLaw(target=x, update=F)` | the next value from the current one, `x_next = F(x)` | a cellular automaton |
| `DynamicLaw(events={...})` | a change made when a value crosses zero | a ball that bounces |
| `StaticLaw(constraint=...)` | an equation that must hold, `0 = g(x)` | the currents at a node of a circuit |
| `StaticLaw(objective=...)` | a number to make small or to sample by | the energy of a magnet |

Four short systems follow, each on one field of a law.

#### A falling ball

Gravity pulls a ball down at 9.81 metres per second squared. The interaction `Gravity` binds the role `target` to the
ball and owns the constant `g`. Its law says that the second derivative of the height `x` is `-g`, written in Sage as
`x.diff(t, 2)`.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Gravity(Interaction):
    def __init__(self, label, *, target: Role, g=9.81):
        super().__init__(label)
        self.target = target
        self.g = g

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target.x.diff(s.t, 2), rate=-s.g)]


ball = Element('ball', values={'x': 10.0, 'm': 1.0})
system = System(elements=[ball], interactions=[Gravity('gravity', target='ball')]).prepare()
earth = system.simulate(horizon=np.arange(3) * 0.7)
system.states_, system.constants_, system.equations_
```

The states are the height `ball.x` and its velocity `ball.x'`, the constants are `ball.m` and `gravity.g`, and the
equations say that the height changes at the velocity and the velocity at `-gravity.g`. The run above starts the ball
at rest. One prepared system runs many times, here also thrown up at 3 metres per second, a start value given to
`prepare`, and `set_params` moves it to the Moon.

```python continuation
thrown = system.prepare({"ball.x'": 3.0}).simulate(horizon=np.arange(3) * 0.7)
moon = system.set_params(gravity__g=1.62).prepare().simulate(horizon=np.arange(3) * 0.7)
earth.get_values('ball.x').round(2), thrown.get_values('ball.x').round(2), moon.get_values('ball.x').round(2)
```

After 1.4 seconds the ball is 0.39 metres above the ground on Earth, 4.59 metres when thrown up, and 8.41 metres on the
Moon. The same gravity written once, without a class, gives the same run.

```python continuation
gravity = Interaction(
    'gravity', roles={'target': 'ball'}, laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t, 2), rate=-9.81)]
)
fallen = System(elements=[ball], interactions=[gravity]).prepare().simulate(horizon=np.arange(3) * 0.7)
fallen.get_values('ball.x').round(2)
```

#### A reaction network with two solvers

In the reaction `A + B -> C`, each meeting of one molecule of `A` and one of `B` makes one molecule of `C`. A jump of a
`DynamicLaw` fires at the rate `k a b` and changes the counts by whole molecules. Its system is a jump process, run by
the exact algorithm of Gillespie. The same system given an ODE solver by name, `solver='scipy_ode'`, runs the mean of
the jumps instead, as the rate equations of chemistry.

```python continuation
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Reaction(Interaction):
    def __init__(self, label, *, a: Role, b: Role, c: Role, k=0.01):
        super().__init__(label)
        self.a = a
        self.b = b
        self.c = c
        self.k = k

    def _prepare(self, s):
        super()._prepare(s)
        a, b, c = s.a.n, s.b.n, s.c.n
        self.laws_ = [DynamicLaw(jumps={'jump': {'frequency': s.k * a * b, 'change': {a: -1, b: -1, c: +1}}})]


molecules = [Element('A', values={'n': 100}), Element('B', values={'n': 80}), Element('C', values={'n': 0})]
reaction = Reaction('bind', a='A', b='B', c='C')
jumps = System(elements=molecules, interactions=[reaction], random_state=0).prepare()
mean = System(elements=molecules, interactions=[reaction], solver='scipy_ode').prepare()
jumps.form_, mean.form_
```

The first system is a jump process and the second ordinary differential equations. Both make about 70 molecules of `C`
in five time units.

```python continuation
counted = jumps.simulate(horizon=np.arange(6.0)).get_values('C.n')
averaged = mean.simulate(horizon=np.arange(6.0)).get_values('C.n')
counted.tolist(), averaged.round(1).tolist()
```

The jumps count 43, 58, 65, 68, and 69 molecules after one to five time units, whole numbers that change with the
seed, and the mean grows smoothly through 42.0, 56.9, 64.3, 68.8, and 71.7.

#### Heat in a rod

A rod of 21 cells starts cold, with one unit of heat in its middle cell, and its two ends are held at zero. An element
with `space=` holds one member on every site of the space, here a `LatticeSpace` of 21 sites, so its value `u` is one
number per cell. The law reads `laplacian(u)`, which the space works out from the neighbours of each cell, and gives
the heat equation `du/dt = D laplacian(u)`.

```python continuation
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Conduction(Interaction):
    def __init__(self, label, *, target: Role, D=1.0):
        super().__init__(label)
        self.target = target
        self.D = D

    def _prepare(self, s):
        super()._prepare(s)
        u = s.target.u
        self.laws_ = [DynamicLaw(target=u.diff(s.t), rate=s.D * laplacian(u))]


start = np.zeros(21)
start[10] = 1.0
rod = Element('rod', values={'u': start}, space=LatticeSpace(21, boundary={'u': ('fixed', 0.0)}))
heat = System(elements=[rod], interactions=[Conduction('conduction', target='rod')]).prepare()
heat.equations_
```

The prepared system has one equation for every cell `i`, `conduction.D*laplacian(rod.u[i])`.

```python continuation
heat.simulate(horizon=np.arange(3.0)).get_values('rod.u').max(axis=1).round(3).tolist()
```

The hottest cell cools from 1 to 0.309 after one time unit and to 0.207 after two, as the heat spreads to its
neighbours.

#### A magnet

In the Ising model every site of a square lattice holds a spin of plus or minus one, and neighbouring spins lower the
energy when they point the same way. The `objective` of a `StaticLaw` gives the energy of each spin over the temperature
`T`, and the `MetropolisSolver` flips spins at random, keeping a flip more often the more it lowers the energy.
`neighbors` reads the spins of the four nearest sites.

```python continuation
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import Neighborhood, LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System
from skcomplex.types import Role

NEAREST = Neighborhood('lattice', {'offsets': ((-1, 0), (0, -1), (0, 1), (1, 0))})


class Ising(Interaction):
    def __init__(self, label, *, target: Role, J=1.0, T=2.0):
        super().__init__(label)
        self.target = target
        self.J = J
        self.T = T

    def _prepare(self, s):
        super()._prepare(s)
        spin = s.target.spin
        energy = -s.J * spin * sum(neighbors(spin, kind='each', neighborhood=NEAREST))
        self.laws_ = [StaticLaw(objective=energy / s.T, over=spin)]


spins = Element('spins', values={'spin': np.ones(256)}, space=LatticeSpace((16, 16)))
magnet = System(
    elements=[spins],
    interactions=[Ising('ising', target='spins', T=1.5)],
    solver=MetropolisSolver(moves={'spins.spin': 'flip'}, neighborhood=NEAREST),
    random_state=0,
)
order = []
for temperature in (1.5, 3.5):
    run = magnet.set_params(ising__T=temperature).prepare().simulate(horizon=200)
    order.append(float(np.abs(run.get_values('spins.spin')[50:].mean(axis=1)).mean().round(2)))
order
```

One unit of time is one sweep, a proposed flip of every spin. After 50 sweeps the mean spin stays near 0.99 at
`T = 1.5`, where the spins stay aligned, and falls to 0.12 at `T = 3.5`, where heat scrambles them. The exact
transition of the square lattice lies at about 2.27.

### Record a run and change it as it runs

A `RerunObserver` records a run for the [Rerun](https://rerun.io) viewer, and `RerunObserver('ball', spawn=True)`
opens the viewer during the run. Drive data change a constant while the system runs, here gravity that weakens to
a tenth at 0.7 seconds.

```python continuation
import tempfile
from pathlib import Path

from skcomplex.engine.viz import RerunObserver

recording = Path(tempfile.mkdtemp()) / 'ball.rrd'
falling = System(elements=[ball], interactions=[Gravity('gravity', target='ball')]).prepare()
trajectory = falling.simulate(
    np.arange(3) * 0.7,
    data={'gravity.g': ([0.7], [0.981])},
    observers=[RerunObserver('ball', save_path=recording)],
)
trajectory.get_values('ball.x').round(2).tolist()
```

The ball falls to 7.6 metres in the first 0.7 seconds. It then gains speed more slowly and ends at 2.55 metres, where
full gravity would have brought it to 0.39.

### Find out which components fit

`prepare` checks that every element bound to a role carries the values its interaction reads. Here the role `target`
of `Gravity` is bound to a tank, which carries a level and no height.

```python continuation
from skcomplex.errors import RoleElementError

wrong = System(elements=[Element('tank', values={'level': 1.0})], interactions=[Gravity('gravity', target='tank')])
try:
    wrong.prepare()
except RoleElementError as error:
    message = str(error)
message
```

The message says that the role `target` reads `x` but the element `tank` carries `level`, and it proposes three fixes:
bind the role to an element that carries the value, give the element that value, or read another value.

The [component pages](https://georgedouzas.github.io/scikit-complexity/components/elements/) list every element,
interaction, law, solver, and backend with the tags that `get_tags` reads and `check_compatible` compares, and the
[user guide](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/) walks through the whole workflow
with these four systems.

## Spec-driven development

The project develops from specifications with [OpenSpec](https://github.com/Fission-AI/OpenSpec). Its engineering
constitution, `openspec/constitution.md`, binds all work, and `openspec/config.yaml` names it as binding.
