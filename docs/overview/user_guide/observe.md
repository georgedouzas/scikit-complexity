# Observe

An observable records a quantity of a run that the states do not hold. A run can also be watched in the
[Rerun](https://rerun.io) viewer with a layout of its views, and its trajectories and experiment results plotted with
matplotlib. The examples follow the hare and lynx model of [Build a custom system](build_a_custom_system/index.md).

## The running example

The system below holds the predator and prey model of Lotka and Volterra with the rates of Carpenter (2018). The hares
are the element `prey` and the lynx the element `predators`, and one interaction holds the four rates. It starts from
the pelt records of 1900, 30.0 thousand hares and 4.0 thousand lynx.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(
            target=prey.diff(s.get_value('time')), rate=s.get_value('r') * prey - s.get_value('a') * prey * predators
        ),
        DynamicLaw(
            target=predators.diff(s.get_value('time')),
            rate=s.get_value('b') * prey * predators - s.get_value('d') * predators,
        ),
    ]


predation = Interaction(
    'predation',
    constants={'r': 0.55, 'a': 0.028, 'b': 0.024, 'd': 0.80},
    laws=hunt,
)
system = System(
    components=[Element('prey', states={'x': 30.0}), Element('predators', states={'x': 4.0}), predation],
)
system.prepare().simulate(horizon=np.arange(21.0)).get_values('prey.x').round(1)[:6].tolist()
```

The hares rise from 30.0 to 81.2 thousand in 1903 and fall to 18.6 thousand in 1905, as in the build tutorial.

## Observables

An observable is a quantity that a run computes at every frame from the states, such as the total of two populations.
An [`Observable`][skcomplex.types.Observable] pairs a label with an expression, a function of the
namespace `s` of the system that returns a symbolic expression. `simulate` takes the observables in `observables`,
records them in the trajectory under their labels, and logs them to Rerun when an observer runs.

The Lotka and Volterra model conserves a quantity along every cycle, $V = b H - d \ln H + a L - r \ln L$ for hares
$H$ and lynx $L$. Recording it checks that the solver keeps it constant.

```python continuation
import numpy as np
from sage.all__sagemath_symbolics import log

from skcomplex.types import Observable


def total(s):
    return s.prey.x + s.predators.x


def conserved(s):
    return 0.024 * s.prey.x - 0.80 * log(s.prey.x) + 0.028 * s.predators.x - 0.55 * log(s.predators.x)


observables = [Observable('total', total), Observable('V', conserved)]
observed = system.set_params(observables=observables).prepare().simulate(horizon=np.arange(21.0))
observed.get_values('total').round(1)[:4].tolist(), np.ptp(observed.get_values('V')) < 1e-4
```

The two populations together grow from 34.0 to 103.7 thousand animals in 1903. The quantity $V$ varies by less than
0.0001 over the twenty years, so the solver keeps it constant up to its tolerance. A drift of $V$ would show that the
solver loses accuracy over long runs.

An observable must pickle with its system, so its functions are module-level functions. A lambda raises an error.

```python continuation
from skcomplex.errors import ValidationError

try:
    system.set_params(observables=[Observable('total', lambda s: s.prey.x + s.predators.x)]).prepare().simulate(
        horizon=1
    )
except ValidationError as error:
    message = str(error)
message.splitlines()[1][:80]
```

The message says that the expression of the observable `'total'` cannot be pickled, and asks for a module-level
function or a symbolic expression instead of a lambda or a local function.

An observable reads the derivatives of a state as a law does, with `x.diff(s.t)`. The damped oscillator below moves by
$x'' = -x - x'$, so its speed `x'` is a state the observable can read.

```python continuation
def swing(s):
    x = s.get_value('oscillator.x')
    return [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=-x - x.diff(s.get_value('time')))]


def speed(s):
    return s.oscillator.x.diff(s.t)


oscillator = System(
    components=[
        Element('oscillator', states={'x': 1.0}),
        Interaction('swing', laws=swing),
    ],
    observables=[Observable('speed', speed)],
)
damped = oscillator.prepare().simulate(horizon=10)
np.allclose(damped.get_values('speed'), damped.get_values("oscillator.x'"))
```

The observable equals the recorded derivative `oscillator.x'` at every frame. A derivative that no law reads, such as
the third derivative of `x` here, raises an error that names it.

### Observables of a group

A group holds many identical members, and an observable may reduce a variable of every member to one number. The
argument `kind` names the reduction, `'sum'`, `'mean'`, `'max'`, `'min'`, `'var'`, `'count'`, `'logsumexp'`, or a
function. Here a group of 100 phase oscillators, each turning at its own frequency, records the mean of the phase vector
$e^{i\theta}$ of the members, and the order parameter, its modulus, is an expression that reads the earlier observable
by its label as `s.z`. An order parameter near 1 means the phases sit together, and near 0 that they spread around the
circle.

```python
import numpy as np
from sage.all__sagemath_symbolics import I, exp

from skcomplex.types import Observable
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def turn(s):
    return [DynamicLaw(target=s.get_value('phases.theta').diff(s.get_value('time')), rate=s.get_value('phases.omega'))]


def phase_vector(member):
    return exp(I * member.theta)


def order_parameter(s):
    return abs(s.z)


values = {'theta': np.linspace(0, 1, 100), 'omega': np.linspace(0.9, 1.1, 100)}
oscillators = System(
    components=[
        Element('phases', states=values, constants={'n_members': 100}),
        Interaction('turn', laws=turn),
    ],
).prepare()
observables = [Observable('z', phase_vector, group='phases'), Observable('order', order_parameter)]
order = oscillators.set_params(observables=observables).prepare().simulate(horizon=np.arange(51.0)).get_values('order')
round(float(order[0]), 3), round(float(order[-1]), 3)
```

The oscillators start within one radian of each other and drift apart at their own frequencies, so the order falls
from 0.958 to 0.12.

The expression of one member reads the namespace of its system beside the values of the member, so it reads a
constant of an interaction as `member.<interaction>.<name>`, as an observable of the system does. Here the turn holds
a speed that scales every frequency, and the mean angular velocity of the oscillators follows it.

```python continuation
def spin(s):
    return [
        DynamicLaw(
            target=s.get_value('phases.theta').diff(s.get_value('time')),
            rate=s.get_value('speed') * s.get_value('phases.omega'),
        )
    ]


def angular_velocity(member):
    return member.spin.speed * member.omega


spun = System(
    components=[
        Element('phases', states=values, constants={'n_members': 100}),
        Interaction('spin', constants={'speed': 2.0}, laws=spin),
    ],
    observables=[Observable('velocity', angular_velocity, group='phases')],
)
slow = spun.prepare().simulate(horizon=1).get_values('velocity')
fast = spun.set_params(spin__speed=3.0).prepare().simulate(horizon=1).get_values('velocity')
round(float(slow[0]), 2), round(float(fast[0]), 2)
```

The mean angular velocity is 2.0 at a speed of 2, and 3.0 once `set_params` sets the speed to 3. A value of the member
hides a component of the system of the same name.

### Laws that read observables

A law may react to a quantity of the whole system, such as the mean field of all oscillators. It reads an observable
by the path of the observable, as `s.get_value('<label>.value')`. The interaction below pulls every oscillator towards
the mean phase, with the labels of the means `X` of $\cos\theta$ and `Y` of $\sin\theta$ as its roles. The laws need the
observables when they are compiled, so `prepare(observables)` takes them before `simulate` records them.

```python continuation
from sage.all__sagemath_symbolics import cos, sin

from skcomplex.types import Role


class MeanField(Interaction):
    def __init__(self, label, *, target: Role, X: Role, Y: Role, K=1.0):
        super().__init__(label)
        self.target = target
        self.X = X
        self.Y = Y
        self.K = K

    def _prepare(self, s):
        super()._prepare(s)
        theta = s.get_value(f'{self.target}.theta')
        self.laws_ = [
            DynamicLaw(
                target=theta.diff(s.get_value('time')),
                rate=s.get_value('K')
                * (s.get_value(f'{self.Y}.value') * cos(theta) - s.get_value(f'{self.X}.value') * sin(theta)),
            )
        ]


def cosine(member):
    return cos(member.theta)


def sine(member):
    return sin(member.theta)


values = {'theta': np.linspace(0, 6, 100), 'omega': np.linspace(0.9, 1.1, 100)}
coupled = System(
    components=[
        Element('phases', states=values, constants={'n_members': 100}),
        Interaction('turn', laws=turn),
        MeanField('coupling', target='phases', X='X', Y='Y', K=2.0),
    ],
)
observables = [Observable('X', cosine, group='phases'), Observable('Y', sine, group='phases')]
synchronised = coupled.set_params(observables=observables).prepare().simulate(horizon=np.arange(21.0))
X, Y = synchronised.get_values('X'), synchronised.get_values('Y')
round(float(np.hypot(X[0], Y[0])), 2), round(float(np.hypot(X[-1], Y[-1])), 2)
```

The phases start spread over the whole circle, with an order parameter of 0.04, and the coupling gathers them, so the
order parameter, the modulus of $(X, Y)$, ends at 1.0.

The moment a law reads the observable depends on whether both run in the same [partition](glossary.md#partition), the
group of components that one solver advances. A law of the same partition reads a symbolic observable, an expression
or a reduction over a group whose `kind` is a string, at the current state. The compiled problem evaluates the
observable before the law, so the value the law reads equals the recorded value at every frame. A law of another
partition reads the observable as it was at the last synchronisation point, which is how agents and equations exchange
macroscopic quantities in a [co-simulation](simulate.md#co-simulation). An observable whose `kind` is a Python
function, or one over agents, can only be read from another partition, and a law of its own partition that reads it
raises an error.

## Watching a run with Rerun

Rerun is a viewer for data that change in time. [`RerunObserver`][skcomplex.engine.viz.RerunObserver] logs the
frames of a run to it, and `simulate` takes it in `observers`. It sends the frames to a viewer it spawns with
`spawn=True`, to a running viewer with `connect=True`, or to a `.rrd` file with `save_path`. The examples below
save to a temporary file, so they run without a viewer.

```python
import tempfile
from pathlib import Path

import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=s.get_value('r') * prey - s.get_value('a') * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=s.get_value('b') * prey * predators - s.get_value('d') * predators),
    ]


predation = Interaction(
    'predation',
    constants={'r': 0.55, 'a': 0.028, 'b': 0.024, 'd': 0.80},
    laws=hunt,
)
system = System(
    components=[Element('prey', states={'x': 30.0}), Element('predators', states={'x': 4.0}), predation],
)
folder = Path(tempfile.mkdtemp())
observer = RerunObserver('pelts', save_path=folder / 'pelts.rrd', interval=5)
system.prepare().simulate(np.arange(201) * 0.1, observers=[observer])
(folder / 'pelts.rrd').exists(), observer.logged_frames_
```

The recording exists, and with `interval=5` the observer logged every fifth of the 201 frames, 41 in all. Open it with
`rerun pelts.rrd`. The entity paths follow the system tree, so the hares appear under `prey` and the lynx under
`predators`, and the constants under `constants/`. Each frame sets the timelines `sim_time`, the simulated time, and
`step`, the index of the frame.

### Visuals

A visual draws one element or group of a system in Rerun, and each type of element declares its default visual. The
populations of the example are scalar elements, so their visual is a
[`ScalarsVisual`][skcomplex.engine.viz.ScalarsVisual] that logs every state as a time series. The prepared observer
holds the visual of every element in `visuals_`.

```python continuation
[(type(visual).__name__, visual.path) for visual in observer.visuals_]
```

Both populations are drawn by a `ScalarsVisual`, one at the path `prey` and one at `predators`. The visuals of
[`skcomplex.engine.viz`][skcomplex.engine.viz] are named by a kind, the first item of the tuple
`(kind, options)` that draws an element:

| Kind | Visual | What it draws |
| --- | --- | --- |
| `'scalars'` | `ScalarsVisual` | Every state of an element as time series, one series per entry |
| `'points'` | `PointsVisual` | A vector state as points, and other states as time series |
| `'agents'` | `AgentsVisual` | The agents of a group as one batch per frame |
| `'histograms'` | `HistogramVisual` | Histograms of agents or of groups without a space |
| `'image'` | `ImageVisual` | Every state of a lattice group as an image coloured by value |
| `'sites'` | `SiteVisual` | Every state of a non-square lattice group as coloured sites |
| `'mesh'` | `MeshVisual` | Every state of a finite element field as a triangle mesh |
| `'cell'` | `CellVisual` | A state on the edges or faces of a complex |
| `'phase_ring'` | `PhaseRingVisual` | The wrapped phases of oscillators against their position |
| `'axes'` | `AxisVisual` | The axes of a tensor state or the arrows of a vector state |
| `'bodies'` | `BodiesVisual` | Bodies at positions computed from the states of an element |
| `'matrix'` | `MatrixVisual` | A matrix-valued state or constant as an image |
| `'expectations'` | `ExpectationVisual` | The local expectations of operator elements and groups |
| `'linear_program'` | `LinearProgramVisual` | The linear program of an element |

A visual of your own has no kind and is named by its class, as `(CayleyVisual, {})` does. The
[`CayleyVisual`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/computer_science/automata/_cayley.py)
of the gallery draws every state of a lattice group on the Cayley graph of a group, and a group on such a space takes it
by default.

The default visuals follow the kind of element. Particles appear as 3D points and populations as time series. Agents
on grids and in continuous spaces appear as points coloured by a state or a constant, and agents on networks as graph
nodes. Reporters appear under `reporters/`, and a group is logged as one batch per state. Points and agents in a
continuous space without a given `radius` take a share of the extent of the view, and a group of at most ten points
draws the trail of its recent positions, which `trail=0` turns off. A one-dimensional lattice also logs a space-time
image, one row per logged frame with the oldest at the top, holding at most `ImageVisual(history=...)` rows.

A complex state of a lattice or a mesh appears as two images. Its modulus goes under `<path>/<state>/modulus`, coloured
over its range, and its phase under `<path>/<state>/phase`, coloured by a cyclic palette over $(-\pi, \pi]$. A complex
scalar appears as the series `<path>/<state>/real` and `<path>/<state>/imag`.

An element class gives its default drawing in its private class attribute `_visual`, such as
`_visual = ('points', {'position': 'x'})`. The observer draws chosen elements otherwise with `visuals`, a
mapping from the path of an element to its drawing. Below, two atoms joined by a spring move in three dimensions, and
the observer draws the second atom as points coloured by its velocity `x'` with
`visuals={'b': ('points', {'position': 'x', 'color_by': "x'"})}`.

```python continuation
from skcomplex.components.spaces import ContinuousSpace


def spring(s):
    pull = 4.0 * (s.get_value('b.x') - s.get_value('a.x'))
    return [
        DynamicLaw(target=s.get_value('a.x').diff(s.get_value('time'), 2), rate=pull),
        DynamicLaw(target=s.get_value('b.x').diff(s.get_value('time'), 2), rate=-pull),
    ]


speed = ('points', {'position': 'x', 'color_by': "x'"})
molecule = System(
    components=[
        Element('a', states={'x': [0.0, 0.0, 0.0]}),
        Element('b', states={'x': [1.5, 0.0, 0.0], "x'": [0.0, 0.5, 0.0]}),
        Interaction('spring', laws=spring),
    ],
    space=ContinuousSpace(n_dim=3),
)
atoms = RerunObserver('molecule', save_path=folder / 'molecule.rrd', visuals={'b': speed})
molecule.prepare().simulate(np.arange(251) * 0.02, observers=[atoms])
[type(visual).__name__ for visual in atoms.visuals_], type(atoms.views_[0]).__name__
```

The first atom keeps the default visual of a new type of element, a `ScalarsVisual` of time series. The second is drawn
by a `PointsVisual` with the colours of its speed, and its 3D spatial view comes first. Every visual subclasses
[`BaseVisual`][skcomplex.engine.viz.BaseVisual]. `prepare(problem)` finds the element at the entity path `path` in
a compiled problem and sets its views in `views_`, and `apply(frame)` logs the element at one frame to the recording
`recording`. A new visual implements the hook `_log` for elements or `_log_agents` for agents, declares its views with
`_views`, and is given as the first item of the tuple of a visual, in place of a kind.

A visual reads the constants of the interactions that bind its element beside the values of the element, by their
names, and lists the dotted name of each in `value_names_`. So the positions that a `BodiesVisual` computes can read the
length of a pendulum from the interaction that holds it, and an option written as an expression of constants, such as
the radius `'R_0 / 2'` of a points visual, can read the radius of a disc. A value of the element hides a constant of the
same name. A name that two interactions of the element give to different constants is ambiguous, and the visual reads
neither.

The value that colours agents is an argument of the visual, not of the element class. `AgentsVisual(color_by=...)`
takes a state of the agents or the dotted name of a constant of an interaction. The residents of the [Schelling
model](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/segregation/plot_schelling.py)
of the gallery are coloured by the kind that their relocation holds, with
`visuals={'residents': ('agents', {'color_by': 'relocation.kind'})}`. When the constant holds one entry per member,
every agent takes the entry at its place among the members its group starts with, the place a snapshot holds in
`members`.

### Layouts and blueprints

A Rerun blueprint arranges the views of the viewer. Every visual declares the views that show what it logs, and
`RerunObserver(blueprint='default')` arranges them into a blueprint. A blueprint of your own may replace it. Preparing
an observer on a compiled problem builds the blueprint without sending it anywhere, so it can be inspected first.

```python continuation
problem = system.prepare().simulate(horizon=0.0).problem
layout = RerunObserver(blueprint='default').prepare(problem)
[type(view).__name__ for view in layout.views_], [str(view.origin) for view in layout.views_]
```

The populations are scalars of one type, so they share one time series view, a `TimeSeriesView` with the origin `/`.
The views follow what is logged. Scalars go in time series views, and points in 2D or 3D spatial views by their
dimension. Lattices and fields go in one 2D view per state, after the 2D views of their space-time images in one
dimension. Meshes go in 3D views. Agents go in a 2D view, or a graph view on a network, and agents without a space get
no spatial view.

The default blueprint puts the spatial views first and side by side, with the time series views below them. Scalar
elements of one type share a time series view with at most six series. Constants are left out unless `constants=True`.
The side panels are collapsed, the top panel is hidden, and the time panel follows the latest frame.

`primary` names the view to put first, so the first view shows the behaviour that defines the system. The observer
sends the blueprint, kept as `blueprint_`, with the recording, and writes it next to a saved recording as a `.rbl` file
with the same stem. Below, a blueprint of your own shows the hares alone, with the side panels collapsed.

```python continuation
import rerun.blueprint as rrb

hares_only = rrb.Blueprint(rrb.TimeSeriesView(origin='/prey', name='hares'), collapse_panels=True)
custom = RerunObserver('pelts', save_path=folder / 'hares.rrd', blueprint=hares_only)
system.prepare().simulate(np.arange(201) * 0.1, observers=[custom])
sorted(file.name for file in folder.glob('hares.*'))
```

The folder holds the recording `hares.rrd` and its blueprint `hares.rbl`. Open both with
`rerun hares.rrd hares.rbl` to see the layout.

## Plots with matplotlib

A figure for a paper or a report is drawn from the arrays of a trajectory or an experiment result. The data are the
pelt records of 1900 to 1920, in thousands, from the source that [Simulate](simulate.md#the-first-run) gives.

```python
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=s.get_value('r') * prey - s.get_value('a') * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=s.get_value('b') * prey * predators - s.get_value('d') * predators),
    ]


years = np.arange(1900, 1921)
hares = np.array(
    [30.0, 47.2, 70.2, 77.4, 36.3, 20.6, 18.1, 21.4, 22.0, 25.4, 27.1]
    + [40.3, 57.0, 76.6, 52.3, 19.5, 11.2, 7.6, 14.6, 16.2, 24.7]
)
lynx = np.array(
    [4.0, 6.1, 9.8, 35.2, 59.4, 41.7, 19.0, 13.0, 8.3, 9.1, 7.4]
    + [8.0, 12.3, 19.5, 45.7, 51.1, 29.7, 15.8, 9.7, 10.1, 8.6]
)
predation = Interaction(
    'predation',
    constants={'r': 0.55, 'a': 0.028, 'b': 0.024, 'd': 0.80},
    laws=hunt,
)
system = System(
    components=[Element('prey', states={'x': 30.0}), Element('predators', states={'x': 4.0}), predation],
)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.1)
times = 1900 + np.asarray(trajectory.times)

figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(times, trajectory.get_values('prey.x'), label='hares, model')
left.plot(times, trajectory.get_values('predators.x'), label='lynx, model')
left.plot(years, hares, 'o', label='hares, pelts')
left.plot(years, lynx, 's', label='lynx, pelts')
left.set(xlabel='year', ylabel='thousands', title='Populations')
left.legend()
right.plot(trajectory.get_values('prey.x'), trajectory.get_values('predators.x'))
right.plot(hares, lynx, 'o')
right.set(xlabel='hares (thousands)', ylabel='lynx (thousands)', title='Phase plane')
path = Path(tempfile.mkdtemp()) / 'pelts.png'
figure.savefig(path)
plt.close(figure)
path.exists(), len(left.lines), len(right.lines)
```

The left panel draws the model against the records over time, four lines with the two series of points. The right
panel draws the phase plane, the lynx against the hares, where the model runs on a closed cycle and the records circle
around it. `get_values` returns the series of a state path and `times` the times of the frames, which the code shifts
to calendar years.

An experiment result gives its arrays in the same way. Below, a sweep of the growth rate of the hares is drawn with the
peak of the hares on one axis and the rate on the other, from the entries `param_predation__r` and `score_peak` of the
result, a dict of arrays with one entry per run.

```python continuation
from skcomplex.experiments import sweep


def hare_peak(trajectory):
    return float(trajectory.get_values('prey.x').max())


rates = np.linspace(0.4, 0.7, 7)
swept = sweep(system, {'predation__r': rates}, scoring={'peak': hare_peak}, horizon=np.arange(41) * 0.5)
figure, axes = plt.subplots(figsize=(5, 4))
axes.plot(swept['param_predation__r'], swept['score_peak'], 'o-')
axes.set(xlabel='growth rate of the hares (per year)', ylabel='highest count of hares (thousands)')
figure.savefig(path.with_name('sweep.png'))
plt.close(figure)
swept['score_peak'].round(1).tolist()
```

The highest count of hares rises with their growth rate, from 65.0 thousand at $r = 0.4$ to 98.6 thousand at
$r = 0.7$. The page [Run experiments](run_experiments.md) runs the other experiments, whose results hold arrays to plot
in the same way.
