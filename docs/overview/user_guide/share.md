# Share a system

This tutorial turns the hare and lynx model into a system class of your own, checks it the way the gallery does, and
writes the gallery script that shows it. It ends with the steps of a contribution to the repository. The library holds
no system of a field, so a system is shared as a script that defines its class, runs it, and checks it. The page [Extend
the library](extend_the_library.md) explains where a new component goes, and this page follows its placement rule.

## The system class

A system class is a subclass of [`BaseSystem`][skcomplex.systems.BaseSystem] whose name ends in `System`. It takes its
model parameters as arguments, stores each under its own name, and builds its components in `_build_system`, which
returns the [`System`][skcomplex.systems.System] of its components and which `prepare` prepares as `system_`. Its
docstring ends with a References section, which lists the works the model comes from, each an author and a year. The
class keeps no horizon: the caller passes one to `simulate`, as the call of `predict` passes the rows.

The tutorial [Build a custom system](build_a_custom_system/index.md) wrote the model as `PeltSystem` from core
components. The class below builds it from the same components. Its defaults are the rates of Carpenter (2018) and the
pelt records of 1900, and its docstring follows the style of the gallery: a summary, a paragraph on what the model
shows, the arguments, and the references.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import BaseSystem, System


class HareLynxSystem(BaseSystem):
    """Snowshoe hares and Canada lynx whose populations cycle through predation.

    The defaults are the posterior means that Carpenter (2018) fitted to the pelt records of the Hudson's Bay Company,
    and the initial populations are the records of 1900, in thousands of pelts. The system has the populations `hares`
    and `lynx`.

    Args:
        hares:
            The initial number of hares, in thousands, such as `30.0`.

        lynx:
            The initial number of lynx, in thousands, such as `4.0`.

        alpha:
            The birth rate of the hares, per year.

        beta:
            The rate at which the lynx remove hares, per thousand lynx and year.

        gamma:
            The death rate of the lynx, per year.

        delta:
            The rate at which eating hares feeds the lynx, per thousand hares and year.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of every data variable whose name or role differs from the default.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Hewitt 1921
        - Carpenter 2018
    """

    def __init__(
        self,
        *,
        hares=30.0,
        lynx=4.0,
        alpha=0.55,
        beta=0.028,
        gamma=0.80,
        delta=0.024,
        label='system',
        random_state=None,
        observables=(),
        invariants=None,
        bindings=None,
        learning=None,
        learning_params=None,
        solver='auto',
        solver_params=None,
        backend='auto',
        backend_params=None,
    ):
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
        self.hares = hares
        self.lynx = lynx
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def _build_system(self):
        alpha, beta, gamma, delta = self.alpha, self.beta, self.gamma, self.delta

        def predation(s):
            contacts = s.prey.x * s.predator.x
            return [
                DynamicLaw(target=s.prey.x, rate=-beta * contacts),
                DynamicLaw(target=s.predator.x, rate=delta * contacts),
            ]

        elements = [Element('hares', values={'x': self.hares}), Element('lynx', values={'x': self.lynx})]
        interactions = [
            Interaction(
                'births',
                roles={'target': 'hares'},
                laws=lambda s: [DynamicLaw(target=s.target.x, rate=alpha * s.target.x)],
            ),
            Interaction('predation', roles={'prey': 'hares', 'predator': 'lynx'}, laws=predation),
            Interaction(
                'deaths',
                roles={'target': 'lynx'},
                laws=lambda s: [DynamicLaw(target=s.target.x, rate=-gamma * s.target.x)],
            ),
        ]
        return System(self.label, elements=elements, interactions=interactions)


HareLynxSystem().get_params()
```

`get_params` returns the initial populations, the four rates, the label, and the run settings by name, as for any
estimator of scikit-learn, so `set_params`, `clone`, and the experiments of the library change them. The constructor
only stores its arguments, which is what makes this work.

## Checking the class

Every gallery script runs its system through one shared check, `check_system` of
[`shared.checks`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/checks.py). It builds
the class, simulates it for ten frames while a [`RerunObserver`][skcomplex.engine.viz.RerunObserver] saves the run, and
requires a frame logged for every simulated frame. Then it clones the system and compiles the copy. The module `shared`
is part of the repository and not of the installed package, so the block below runs the main steps of the check by hand,
saving to a temporary file so that no viewer opens.

```python continuation
import tempfile
from pathlib import Path

from sklearn.base import clone

from skcomplex.engine.viz import RerunObserver

system = HareLynxSystem().prepare()
observer = RerunObserver('hare_lynx', save_path=Path(tempfile.mkdtemp()) / 'run.rrd')
trajectory = system.simulate(np.arange(11.0), observers=[observer])
copy = clone(system).prepare()
hares = trajectory.get_values('hares.x').round(1)[:4].tolist()
observer.logged_frames_ == len(trajectory.times), copy is not system, hares
```

The observer logged all eleven frames, the clone is a new object, and the hares rise from 30.0 to 81.2 thousand in
1903, as in the build tutorial. The horizon `np.arange(11.0)`, frames one year apart, gives the ten steps.

A system class must also run like the same components put together by hand, and its form must be the one the model has.
The block below compares the states of a run with those of a `System` that holds the same equations in one interaction,
and reads the form of the prepared system.

```python continuation
def hunt(s):
    hares, lynx = s.prey.x, s.predator.x
    return [
        DynamicLaw(target=hares, rate=0.55 * hares - 0.028 * hares * lynx),
        DynamicLaw(target=lynx, rate=0.024 * hares * lynx - 0.80 * lynx),
    ]


reference = System(
    elements=[Element('hares', values={'x': 30.0}), Element('lynx', values={'x': 4.0})],
    interactions=[Interaction('hunting', roles={'prey': 'hares', 'predator': 'lynx'}, laws=hunt)],
)
years = np.arange(21.0)
difference = HareLynxSystem().prepare().simulate(years).states - reference.prepare().simulate(years).states
bool(np.abs(difference).max() < 1e-9), system.form_
```

The states of the two systems agree to within rounding error, below 1e-9 thousand animals, so the class adds the data
and the names, not a new model. The form says that the system is an ordinary differential equation.

## The files of a contribution

A new system adds one file, its gallery script. The gallery already holds this model as the [Lotka-Volterra
script](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py),
so the files below show the steps rather than a contribution the gallery needs. A real one adds a system the gallery
lacks.

```text
docs/examples/biology/ecology/
    plot_hare_lynx.py            the class HareLynxSystem, its run, its figure, and its checks
docs/examples/shared/biology/
    populations/                 the components that several scripts of biology use
```

The script holds one system with the components only it uses. A component that several systems of biology share goes to
`docs/examples/shared/biology`, and a component that several fields share goes to `docs/examples/shared/general`, as the
placement rule of [Extend the library](extend_the_library.md#where-a-new-component-goes) says. A script imports them as
`shared.biology.populations`, for example.

### The gallery example

The script `docs/examples/<field>/<subfield>/plot_<name>.py` has four parts. Its docstring gives the title and a
caption. Its first cell defines the class, sets `SYSTEM` to the gallery name, and runs the system with a `RerunObserver`
and a blueprint. The next cell draws a figure of an analysis whose result its text predicts. The last cell, Checks,
asserts what must hold. The class is the one above, shortened here.

```text
"""
# Hare and lynx pelts

The hares and the lynx of the Hudson's Bay Company records cycle out of phase, and every peak of the hares is followed
by a peak of the lynx a year later.
"""

# %%
# The system starts from the records of 1900 and runs for twenty years with the rates of Carpenter (2018).

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System


class HareLynxSystem(BaseSystem):
    ...


SYSTEM = 'hare_lynx'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = HareLynxSystem().prepare().simulate(horizon=np.arange(21.0), observers=[observer])

# %%
# The phase plane
# ---------------
# The run is one closed cycle around the equilibrium (gamma / delta, alpha / beta).

hares, lynx = trajectory.get_values('hares.x'), trajectory.get_values('lynx.x')
fig, axes = plt.subplots()
axes.plot(hares, lynx)
axes.set(xlabel='hares (thousands)', ylabel='lynx (thousands)', title='The phase plane')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the gallery must, the lynx peak a year after the hares, and the cycle encloses the
# equilibrium.

check_system(HareLynxSystem())
assert lynx[:8].argmax() - hares[:8].argmax() == 1
assert hares.min() < 0.80 / 0.024 < hares.max()
assert lynx.min() < 0.55 / 0.028 < lynx.max()
```

The caption describes the behaviour the thumbnail must show. The command
`PYTHONPATH=docs python -m gallery_tools run hare_lynx` runs the script and captures its screenshot, which a reviewer
compares with the caption. An assertion that fails stops the run and names the line.

## Contributing

A contribution goes to the repository as a pull request. The [contributing guide](../../development/contributing.md)
lists the tasks that format the code, run the checks and the tests, and build the documentation, with the convention of
commit messages and the guidelines of pull requests. Before the pull request, run the scripts of the field with
`nox -s "gallery-run(field='biology')"`, which runs the checks of the new script beside the others, and build the
documentation, which adds its page to the gallery.
