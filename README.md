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

`scikit-complexity` is a Python library for simulating complex systems, such as a swinging pendulum, a chemical
reaction, an epidemic, a market, opinions spreading through a society, an electric circuit, a random walk, or the Game
of Life. You describe the elements of a system, how they interact, and the laws they follow. The library turns this
description into equations, solves them, and lets you watch the simulation in the [Rerun](https://rerun.io) viewer.

Each field usually has its own tools for this, with its own conventions, so a model from one field is hard to reuse in
another. `scikit-complexity` describes every system with the same few pieces, named the way
[scikit-learn](https://scikit-learn.org) names things. If you have fitted a model with scikit-learn, you already know
most of the concepts.

Every example below uses the same system, a ball falling under constant gravity. It is usually the first system people
meet in classical mechanics. Newton's second law gives $m x'' = -m g$. The mass cancels, so the height $x$ follows
$x'' = -g$. Its exact solution, $x(t) = x_0 + v_0 t - \frac{1}{2} g t^2$ for a ball that starts at height $x_0$
with velocity $v_0$, lets you check every number the code prints.

An `Element` is one of the entities a system is made of, such as a ball, a molecule, a person, or a firm. It holds
values, the properties that describe it. Here the ball starts at a height `x` of 10 metres and has a mass `m` of 1
kilogram.

```python
from skcomplex.systems import Element

ball = Element('ball', states={'x': 10.0}, constants={'m': 1.0})
```

An `Interaction` acts on elements and changes their values, as gravity pulls the ball down and changes its height.
Its laws name the values they read by path, such as `'ball.x'`. It can hold values of its own, such as the
acceleration `g` of gravity.

An interaction changes values through its laws. A law is a rule that values follow. A `DynamicLaw` says how values
change over time. A `StaticLaw` gives a condition the values meet at every moment, either an equation, such as the
currents at a node of a circuit adding up to zero, or a quantity to minimise, such as the cost of a diet. The function
`laws` receives a view `s` and reads every value by path with `s.get_value`. `'ball.x'` is the height of the ball, its
`order=2` the second derivative in time, and the short path `'g'` the acceleration of the interaction itself, so the law
says that $x'' = -g$.

```python continuation
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw


def laws(s):
    return [DynamicLaw(target=s.get_value('ball.x', order=2), rate=-s.get_value('g'))]


gravity = Interaction('gravity', constants={'g': 9.81}, laws=laws)
```

A `System` holds elements and interactions, as a scikit-learn `Pipeline` holds its steps.

```python continuation
from skcomplex.systems import System

earth = System(components=[ball, gravity])
```

`system.prepare()` works like `pipeline.fit(X, y)`. It turns the laws into equations and chooses a solver for them.

```python continuation
earth.prepare()
```

`system.simulate(horizon)` works like `pipeline.predict(X)`. It runs the system and returns its values at the times of
the horizon, here every quarter of a second for 1 second.

```python continuation
import numpy as np

trajectory = earth.simulate(horizon=np.arange(5) * 0.25)
trajectory.get_values('ball.x').round(3).tolist()
```

The ball is at 10, 9.693, 8.774, 7.241 and 5.095 metres after 0, 0.25, 0.5, 0.75 and 1 seconds, as
$10 - \frac{1}{2} 9.81 t^2$ predicts. What `prepare` works out goes into attributes that end in an underscore, like the
fitted attributes of scikit-learn such as `coef_`.

```python continuation
earth.equations_, earth.solver_
```

`prepare` turned the law into two first-order equations. The height changes at the velocity `ball.x'`, and the velocity
changes at `-gravity.g`. These are ordinary differential equations, so it chose `ScipyODESolver`, which steps through
time and keeps the error below a relative `1e-6` and an absolute `1e-9`.

The laws split the values into two kinds. A state is a value that a law changes, such as the height of the ball. A
constant is a value that no law changes, such as the mass of the ball or the acceleration of gravity.

```python continuation
earth.states_, earth.constants_
```

The states are the height `ball.x` and the velocity `ball.x'`, which `prepare` adds because the law is of second order.
The constants are the mass `ball.m` and the acceleration `gravity.g`.

`get_params` returns the params of the system under nested names, as a scikit-learn estimator does. They are
everything the system was built with: the start values of the states, such as the start height `ball__x`, the
constants, such as the mass `ball__m` and the acceleration `gravity__g`, and the other arguments, such as `solver`. So
`system.set_params(ball__x=5.0)` changes where the ball starts, as `pipeline.set_params(svc__C=10)` changes the
classifier.

```python continuation
params = earth.get_params()
params['ball__x'], params['ball__m'], params['gravity__g'], params['solver']
```

The ball starts at 10 metres with a mass of 1 kilogram, gravity is 9.81, and the solver is still `'auto'`. The solver
that `prepare` chose is in `solver_`.

`system.prepare(data)` can start a run from other values, as `pipeline.fit(X, y)` learns from data. Here the ball is
thrown up at 3 metres per second. The data leave the params unchanged, as `fit` leaves the params of a pipeline
unchanged.

```python continuation
earth.prepare({"ball.x'": 3.0})
earth.simulate(horizon=[0.0, 1.0]).get_values('ball.x').round(3).tolist(), earth.get_params()['ball__x']
```

After 1 second the ball is 8.095 metres high, as $10 + 3 - \frac{9.81}{2}$ gives, and `ball__x` is still 10.

The solver is a param too. The equations of the ball are linear in its height and velocity, so they have an exact
solution, and `ExactLinearSDESolver` computes it at every frame without approximation. A numerical solver takes its own
params in `solver_params`, such as `solver_params={'rtol': 1e-10}` for `ScipyODESolver`.

```python continuation
earth.set_params(solver='exact_linear_sde').prepare()
heights = earth.simulate(horizon=np.arange(5) * 0.25).get_values('ball.x')
type(earth.solver_).__name__, float(np.abs(heights - (10 - 9.81 * (np.arange(5) * 0.25) ** 2 / 2)).max())
```

The heights now differ from the formula by about `1e-15`, the rounding error of floating point numbers.

`clone` copies the system with its params, as it copies a scikit-learn estimator. Here the copy moves to the Moon, and
the ball is thrown up at 3 metres per second.

```python continuation
from sklearn.base import clone

moon = clone(earth).set_params(gravity__g=1.62)
trajectory = moon.prepare({"ball.x'": 3.0}).simulate(horizon=np.arange(5) * 0.5)
moon.get_params()['gravity__g'], earth.get_params()['gravity__g'], trajectory.get_values('ball.x').round(4).tolist()
```

The Moon has a gravity of 1.62 and the Earth keeps 9.81. On the Moon the ball is 12.76 metres high after 2 seconds, as
$10 + 3 \cdot 2 - \frac{1}{2} 1.62 \cdot 2^2$ gives.

The functions of `skcomplex.analysis` compute properties of a system or its runs, as `sklearn.metrics` does for a
model. `lyapunov` measures how fast two runs that start close together drift apart.

```python continuation
from skcomplex.analysis import lyapunov

exponents = lyapunov(trajectory).exponents
exponents.tolist()
```

Both exponents are 0, so two throws that start close together neither drift apart nor come together exponentially.

The functions of `skcomplex.experiments` run a system many times with different params, as `sklearn.model_selection`
does for a model. `sweep` runs the system once for each value of a param and scores every run.

```python continuation
from skcomplex.experiments import sweep

heights = sweep(earth, {'gravity__g': [1.62, 3.71, 9.81]}, horizon=1, scoring={'height': 'ball.x'})
heights['score_height'].round(3).tolist()
```

Dropped from rest on the Moon, Mars and the Earth, the ball is 9.19, 8.145 and 5.095 metres high after 1 second, as
$10 - \frac{g}{2}$ gives.

In short:

| Concept | In scikit-learn | What it is | Example | Code |
| --- | --- | --- | --- | --- |
| `System` | `Pipeline` | Holds elements, interactions, and other systems | A ball falling under the gravity of the Earth | `earth = System(components=[ball, gravity])` |
| `Element` | A named step | An entity the system is made of, with its values | A ball at a height of 10 metres, with a mass of 1 kilogram | `ball = Element('ball', states={'x': 10.0}, constants={'m': 1.0})` |
| `Interaction` | A named step | Acts on elements and changes their values through laws | Gravity pulling the ball | `gravity = Interaction('gravity', constants={'g': 9.81}, laws=laws)` |
| `DynamicLaw`, `StaticLaw` | The objective function of the final step | A rule that values follow | The height of the ball falls with an acceleration of `g` | `def laws(s): return [DynamicLaw(target=s.get_value('ball.x', order=2), rate=-s.get_value('g'))]` |
| `system.prepare(data)` | `pipeline.fit(X, y)` | Gets the system ready to run, from the values of its elements or from data | The ball thrown up at 3 metres per second | `earth.prepare({"ball.x'": 3.0})` |
| `system.simulate(horizon, data)` | `pipeline.predict(X)` | Runs the system and returns its values over time | The height of the ball every quarter of a second for 1 second | `trajectory = earth.simulate(horizon=np.arange(5) * 0.25)` |
| `solver`, `solver_params` | The `solver` param of a step | The method that solves the equations, and its params | The exact solution in place of a numerical one | `earth.set_params(solver='exact_linear_sde')` |
| `get_params`, `set_params`, `clone` | The same methods | Read, change, and copy the params | A copy of the system moved to the Moon | `moon = clone(earth).set_params(gravity__g=1.62)` |
| `random_state` | The `random_state` param of a step | Makes random runs repeatable | The same random draws in every run | `earth.set_params(random_state=0)` |
| `skcomplex.analysis` | `sklearn.metrics` | Compute properties of a system or its runs | How fast two nearby runs drift apart | `exponents = lyapunov(trajectory).exponents` |
| `skcomplex.experiments` | `sklearn.model_selection` | Run a system many times with different params | The height after 1 second on the Moon, Mars, and the Earth | `heights = sweep(earth, {'gravity__g': [1.62, 3.71, 9.81]}, horizon=1, scoring={'height': 'ball.x'})` |

## Features

- **One interface for many kinds of dynamics.** Differential equations, stochastic processes, jump processes, discrete
  maps, cellular automata, agents, networks and hypergraphs, partial differential equations, quantum systems, and
  systems that learn by gradient descent all run through `prepare` and `simulate`.
- **You write the laws, the library works out the problem.** From the laws of a system it tells whether it is a set of
  ordinary differential equations, a jump process, a map, or a minimisation. It then picks a solver and compiles the
  system for NumPy, Numba, or JAX.
- **Swap the solver, keep the model.** The same reaction network runs as random jumps or as rate equations when you
  change only `solver`, as `LogisticRegression` changes its `solver`. A solver is a name, such as
  `solver='scipy_ode'` with `solver_params={'method': 'LSODA'}`, or an object.
- **Symbolic or numeric laws.** Write a law as a Sage expression to inspect it and solve it exactly, or as a plain
  Python function.
- **Watch and steer a run.** A run streams to Rerun as it goes, and data can change its constants along the way, such
  as a lockdown that slows an epidemic.
- **Analyses and experiments.** Lyapunov exponents, entropy, network motifs, scaling laws, and system identification
  sit next to sweeps, sensitivity analysis, calibration, and basin stability.
- **Built on mature libraries.** SciPy, NetworkX, Mesa, LAMMPS, QuTiP, JAX, and others do the numerical work.
- **A gallery of more than 700 systems.** Physics, chemistry, biology, economics, engineering, the social sciences,
  mathematics, and computer science each have their own scripts. They use the same public classes as you do, so any
  of them is a starting point for a system of your own.

## Installation

`scikit-complexity` supports Python 3.12, 3.13, and 3.14 on Linux and on macOS 13 or later with Apple silicon. It is
available on PyPI. On Python 3.14 the install builds `memory-allocator` from source, so it needs a C compiler.

```bash
pip install scikit-complexity
```

The core install includes Sage through the [passagemath](https://github.com/passagemath/passagemath) distributions,
Numba, Mesa, and Rerun. Windows has no passagemath wheels, so on Windows the package runs in WSL. Optional extras add
the libraries of one group of features, such as `physics-quantum` for QuTiP or `analysis` for the series analyses, and
`all` adds every extra.

```bash
pip install 'scikit-complexity[physics-quantum]'
pip install 'scikit-complexity[all]'
```

A feature whose extra is missing raises `MissingExtraError` with the command that installs it. The
[Install](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/install/) page lists every extra with its
libraries and the features that need it.

For development, clone the repository and install the project with [PDM](https://github.com/pdm-project/pdm), which
installs through [uv](https://github.com/astral-sh/uv), so you need both.

```bash
git clone https://github.com/georgedouzas/scikit-complexity.git
cd scikit-complexity
pdm install -G all
```

## Usage

You can start in two ways. Copy a ready-made system from the gallery, or build your own from the classes of
`skcomplex`.

### Start from the gallery

The [gallery](https://georgedouzas.github.io/scikit-complexity) has one script for each system. A script defines its
system as a class, runs it, and checks the results against theory. The package itself ships no ready-made systems, so
you copy the class into your project and change it. The
[user guide](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/#where-the-ready-made-systems-are)
shows how to copy a script together with the code it shares with other scripts.

<table>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/fractals/plot_julia.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/julia.png" alt="A Julia set" width="100%"></a><br><b>Mathematics</b><br><sub>A Julia set of the map z² + c</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/kinetics/plot_cyclic_cellular_automaton.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/cyclic_cellular_automaton.png" alt="Waves of a cyclic cellular automaton" width="100%"></a><br><b>Chemistry</b><br><sub>Waves of an excitable medium</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_game_of_life.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/game_of_life.png" alt="The Game of Life" width="100%"></a><br><b>Computer science</b><br><sub>Still lifes and gliders of the Game of Life</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/lotka_volterra.png" alt="Prey and predators cycle" width="100%"></a><br><b>Ecology</b><br><sub>Prey and predators cycle</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/epidemiology/plot_sir.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/sir.png" alt="An epidemic rises and fades" width="100%"></a><br><b>Epidemiology</b><br><sub>An epidemic rises and fades</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_boolean_repressilator.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/boolean_repressilator.png" alt="Three genes switch on and off in turn" width="100%"></a><br><b>Systems biology</b><br><sub>Three genes switch on and off in turn</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/circuits/plot_chua.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/chua.png" alt="Chua's circuit" width="100%"></a><br><b>Electronics</b><br><sub>The chaos of Chua's circuit</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/nonlinear_oscillators/plot_duffing.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/duffing.png" alt="A Duffing oscillator hops between two wells" width="100%"></a><br><b>Physics</b><br><sub>A forced particle hops between two wells</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/synchronization/plot_mirollo_strogatz.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/mirollo_strogatz.png" alt="Fireflies fall into step" width="100%"></a><br><b>Synchronization</b><br><sub>Fireflies fall into step</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/finance/plot_correlated_geometric_brownian_motion.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/correlated_geometric_brownian_motion.png" alt="Two correlated stock prices" width="100%"></a><br><b>Finance</b><br><sub>Two correlated stock prices</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/opinion_dynamics/plot_hegselmann_krause.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/hegselmann_krause.png" alt="Opinions settle into three camps" width="100%"></a><br><b>Social science</b><br><sub>Opinions settle into three camps</sub></td>
    <td align="center" valign="top" width="33%"><a href="https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_wolf_sheep.py"><img src="https://raw.githubusercontent.com/georgedouzas/scikit-complexity/main/docs/assets/readme/wolf_sheep.png" alt="Wolves, sheep and grass on a grid" width="100%"></a><br><b>Agents</b><br><sub>Wolves, sheep and grass on a grid</sub></td>
  </tr>
</table>

### Build a custom system

A rule you use more than once is best written as a class of its own. It takes the labels of the elements it acts on
and its constants as keyword arguments, as a scikit-learn estimator takes its params, and sets its laws in `laws_` from
its method `_prepare`. There `s.get_value` reads the values of the elements, the constants of the interaction, and the
time `'time'` by path.

You never say which values are states. A value that some law changes is a state, and every other value is a constant.
The fields of the laws decide what kind of problem the system is and which solver runs it by default.

| Field | What it says | Example |
| --- | --- | --- |
| `DynamicLaw(target=x, rate=f)` | How fast a value changes, $\frac{dx}{dt} = f(x)$ | An epidemic, heat in a rod |
| `DynamicLaw(target=x, noise=g)` | A random kick added to the rate, $dx = g(x)\, dW$ | A stock price |
| `DynamicLaw(jumps={...})` | Random events that change values by whole amounts | A reaction between two molecules |
| `DynamicLaw(target=x, update=F)` | The next value from the current one, $x_{n+1} = F(x_n)$ | Insects that breed once a year |
| `DynamicLaw(events={...})` | A change made when a value crosses zero | A ball that bounces |
| `StaticLaw(constraint=...)` | An equation that must hold, $0 = g(x)$ | The currents at a node of a circuit |
| `StaticLaw(objective=...)` | A number to minimise or to sample by | The energy of a magnet |

Six short systems from different fields follow. Each code block continues the one before it, so it imports only what is
new.

#### An epidemic

In the SIR model of Kermack and McKendrick (1927) the people of a town are susceptible $S$, infected $I$, or recovered
$R$. Infected people pass the disease on at the rate $\beta$ and recover at the rate $\gamma$, so $\beta S I / N$
people fall ill and $\gamma I$ recover every day, where $N = S + I + R$. `Epidemic` gives one rate for each group.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


class Epidemic(Interaction):
    def __init__(self, label, *, target: str, beta=0.3, gamma=0.1):
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.gamma = gamma

    def _prepare(self, s):
        super()._prepare(s)
        S, I, R = s.get_value(f'{self.target}.S'), s.get_value(f'{self.target}.I'), s.get_value(f'{self.target}.R')
        infections = s.get_value('beta') * S * I / (S + I + R)
        self.laws_ = [
            DynamicLaw(target=S.diff(s.get_value('time')), rate=-infections),
            DynamicLaw(target=I.diff(s.get_value('time')), rate=infections - s.get_value('gamma') * I),
            DynamicLaw(target=R.diff(s.get_value('time')), rate=s.get_value('gamma') * I),
        ]


town = Element('town', states={'S': 9990.0, 'I': 10.0, 'R': 0.0})
outbreak = System(components=[town, Epidemic('flu', target='town')]).prepare()
days = np.arange(301.0)
run = outbreak.simulate(horizon=days)
infected = run.get_values('town.I')
outbreak.form_, int(days[infected.argmax()]), round(infected.max()), round(run.get_values('town.S')[-1])
```

The system is a set of ordinary differential equations. The infected peak at 3006 on day 38, and only 594 of the 10000
people never fall ill. Halving `beta`, as distancing would, slows the spread.

```python continuation
run = outbreak.set_params(flu__beta=0.15).prepare().simulate(horizon=days)
infected = run.get_values('town.I')
int(days[infected.argmax()]), round(infected.max()), round(run.get_values('town.S')[-1])
```

The peak now comes on day 114 with 637 infected, and 4164 people escape the disease.

#### A stock price

In the model behind the option prices of Black and Scholes (1973), the price $S$ of a stock grows on average at the
rate $\mu$ and takes random kicks of size $\sigma S$, so $dS = \mu S\, dt + \sigma S\, dW$. A law with both a `rate`
and a `noise` makes a stochastic differential equation, and `random_state` fixes the draws.

```python continuation
class Market(Interaction):
    def __init__(self, label, *, target: str, mu=0.05, sigma=0.2):
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.sigma = sigma

    def _prepare(self, s):
        super()._prepare(s)
        price = s.get_value(f'{self.target}.price')
        self.laws_ = [
            DynamicLaw(
                target=price.diff(s.get_value('time')),
                rate=s.get_value('mu') * price,
                noise=s.get_value('sigma') * price,
            )
        ]


stock = Element('stock', states={'price': 100.0})
market = System(components=[stock, Market('market', target='stock')]).prepare()
paths = []
for seed in range(3):
    run = market.set_params(random_state=seed).prepare().simulate(horizon=[0.0, 5.0, 10.0])
    paths.append(run.get_values('stock.price').round(1).tolist())
market.form_, paths
```

The three seeds give three different decades, and after ten years the price is 132.9, 226.3 and 76.2. It stays
positive, since every kick is proportional to the price.

#### Insects that breed once a year

Some insects live for one season. Their number next year depends only on their number this year, as in the logistic
map of May (1976), $x_{n+1} = r x_n (1 - x_n)$, where $x_n$ is the population in year $n$ as a share of the most the
land can feed. A law
with an `update` makes a discrete map, and every step of time is one year.

```python continuation
class Breeding(Interaction):
    def __init__(self, label, *, target: str, r=2.8):
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=x, update=s.get_value('r') * x * (1 - x))]


insects = Element('insects', states={'x': 0.2})
seasons = System(components=[insects, Breeding('breeding', target='insects')])
cycles = {}
for r in (2.8, 3.2, 3.9):
    run = seasons.set_params(breeding__r=r).prepare().simulate(horizon=60)
    cycles[r] = run.get_values('insects.x')[-4:].round(3).tolist()
cycles
```

At $r = 2.8$ the population settles at 0.643, the fixed point $1 - 1/r$. At $r = 3.2$ it alternates between 0.513
and 0.799 from one year to the next. At $r = 3.9$ it never repeats, which is chaos.

#### A reaction with two solvers

In the reaction $\mathrm{A} + \mathrm{B} \to \mathrm{C}$, each meeting of a molecule of `A` with a molecule of `B`
makes a molecule of `C`. A jump of a `DynamicLaw` fires at the rate $k a b$ and changes the counts by whole molecules.
The system is a jump process, which the exact algorithm of Gillespie runs. Given an ODE solver by name,
`solver='scipy_ode'`, the same system runs the average of the jumps instead, which is the rate equation of chemistry.

```python continuation
class Reaction(Interaction):
    def __init__(self, label, *, a: str, b: str, c: str, k=0.01):
        super().__init__(label)
        self.a = a
        self.b = b
        self.c = c
        self.k = k

    def _prepare(self, s):
        super()._prepare(s)
        a, b, c = s.get_value(f'{self.a}.n'), s.get_value(f'{self.b}.n'), s.get_value(f'{self.c}.n')
        self.laws_ = [
            DynamicLaw(jumps={'jump': {'frequency': s.get_value('k') * a * b, 'change': {a: -1, b: -1, c: +1}}})
        ]


molecules = [Element('A', states={'n': 100}), Element('B', states={'n': 80}), Element('C', states={'n': 0})]
reaction = Reaction('bind', a='A', b='B', c='C')
jumps = System(components=[*molecules, reaction], random_state=0).prepare()
mean = System(components=[*molecules, reaction], solver='scipy_ode').prepare()
jumps.form_, mean.form_
```

The first system is a jump process and the second a set of ordinary differential equations. Both make about 70
molecules of `C` in five units of time.

```python continuation
counted = jumps.simulate(horizon=np.arange(6.0)).get_values('C.n')
averaged = mean.simulate(horizon=np.arange(6.0)).get_values('C.n')
counted.tolist(), averaged.round(1).tolist()
```

The jumps count 43, 58, 65, 68 and 69 molecules after one to five units of time, whole numbers that change with the
seed. The average grows smoothly through 42.0, 56.9, 64.3, 68.8 and 71.7.

#### Heat in a rod

A rod of 21 cells starts cold, with one unit of heat in its middle cell, and its two ends are held at zero. An element
with a `space` holds one member on every site of the space, here a `LatticeSpace` of 21 sites, so its value `u` is one
number per cell. The law reads `laplacian(u)`, which the space works out from the neighbours of each cell, and gives
the heat equation $\partial u / \partial t = D \nabla^2 u$.

```python continuation
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace


class Conduction(Interaction):
    def __init__(self, label, *, target: str, D=1.0):
        super().__init__(label)
        self.target = target
        self.D = D

    def _prepare(self, s):
        super()._prepare(s)
        u = s.get_value(f'{self.target}.u')
        self.laws_ = [DynamicLaw(target=u.diff(s.get_value('time')), rate=s.get_value('D') * laplacian(u))]


start = np.zeros(21)
start[10] = 1.0
rod = Element('rod', states={'u': start}, space=LatticeSpace(21, boundary={'u': ('fixed', 0.0)}))
heat = System(components=[rod, Conduction('conduction', target='rod')]).prepare()
heat.equations_
```

The prepared system has one equation for every cell `i`, `conduction.D*laplacian(rod.u[i])`.

```python continuation
heat.simulate(horizon=np.arange(3.0)).get_values('rod.u').max(axis=1).round(3).tolist()
```

The hottest cell cools from 1 to 0.309 after one unit of time and to 0.207 after two, as the heat spreads to its
neighbours.

#### A magnet

In the Ising model every site of a square lattice holds a spin of plus or minus one, and neighbouring spins lower the
energy when they point the same way. The `objective` of a `StaticLaw` gives the energy of each spin over the
temperature `T`, and `MetropolisSolver` flips spins at random, keeping a flip more often the more it lowers the energy.
`neighbors` reads the spins of the four nearest sites.

```python continuation
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import Neighborhood
from skcomplex.engine.solvers import MetropolisSolver

NEAREST = Neighborhood('lattice', {'offsets': ((-1, 0), (0, -1), (0, 1), (1, 0))})


class Ising(Interaction):
    def __init__(self, label, *, target: str, J=1.0, T=2.0):
        super().__init__(label)
        self.target = target
        self.J = J
        self.T = T

    def _prepare(self, s):
        super()._prepare(s)
        spin = s.get_value(f'{self.target}.spin')
        energy = -s.get_value('J') * spin * sum(neighbors(spin, kind='each', neighborhood=NEAREST))
        self.laws_ = [StaticLaw(objective=energy / s.get_value('T'), over=spin)]


spins = Element('spins', states={'spin': np.ones(256)}, space=LatticeSpace((16, 16)))
magnet = System(
    components=[spins, Ising('ising', target='spins', T=1.5)],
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
$T = 1.5$, where the spins stay aligned, and falls to 0.12 at $T = 3.5$, where heat scrambles them. The exact
transition of the square lattice lies at $T_c \approx 2.27$.

### Record a run and change it as it runs

A `RerunObserver` records a run for the [Rerun](https://rerun.io) viewer, and `RerunObserver('flu', spawn=True)` opens
the viewer during the run. Data can change a constant while the system runs. Here a lockdown on day 30 cuts `beta` of
the epidemic to 0.1.

```python continuation
import tempfile
from pathlib import Path

from skcomplex.engine.viz import RerunObserver

recording = Path(tempfile.mkdtemp()) / 'flu.rrd'
outbreak.set_params(flu__beta=0.3).prepare()
run = outbreak.simulate(
    days,
    data={'flu.beta': ([30.0], [0.1])},
    observers=[RerunObserver('flu', save_path=recording)],
)
infected = run.get_values('town.I')
int(days[infected.argmax()]), round(infected.max()), round(run.get_values('town.S')[-1])
```

The infected peak on the day of the lockdown at 2057 instead of 3006, and 4216 people never fall ill instead of 594.

### Find out which components fit

`prepare` checks that every element a label argument names carries the values its interaction reads. Here the label
argument `target` of `Epidemic` names a tank, which carries a water level and no people.

```python continuation
from skcomplex.errors import RoleElementError

wrong = System(components=[Element('tank', constants={'level': 1.0}), Epidemic('flu', target='tank')])
try:
    wrong.prepare()
except RoleElementError as error:
    message = str(error)
message
```

The message says that `target` reads `S` but the element it names carries `level`, and its fix proposes three ways out:
name an element that has `S`, give the tank the value, such as
`Element('tank', states={'S': 0.0}, constants={'level': 1.0})`, or read another value.

The [component pages](https://georgedouzas.github.io/scikit-complexity/components/elements/) list every element,
interaction, law, solver, and backend with the tags that `get_tags` reads and `check_compatible` compares, and the
[user guide](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/) walks through the whole workflow.

## Spec-driven development

The project develops from specifications with [OpenSpec](https://github.com/Fission-AI/OpenSpec). Its engineering
constitution, `openspec/constitution.md`, binds all work, and `openspec/config.yaml` names it as binding.
