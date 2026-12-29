# Simulate a system

A run of a [system](glossary.md#system) takes its [params](glossary.md#param) and its [data](glossary.md#data), and
it uses a [solver](glossary.md#solver) and a [backend](glossary.md#backend) chosen from the [tags](glossary.md#tag) of
the system. The predator and prey model of [Build a custom system](build_a_custom_system/index.md) shows each of them,
then random runs and their recorded draws, large systems, external simulators, and systems whose components need
different solvers.

## The first run

The model runs from 1900 to 1920, and its [trajectory](glossary.md#trajectory) of the hares and the lynx is compared
with the pelt records. The Hudson's Bay Company bought the pelts of hares and lynx from trappers for two centuries, and
the counts rise and fall in cycles of about ten years. The counts below are the pelts of 1900 to 1920, in thousands, as
distributed with the case study of Carpenter (2018, *Predator-Prey Population Dynamics: the Lotka-Volterra model in
Stan*) in the file `knitr/lotka-volterra/hudson-bay-lynx-hare.csv` of the Stan example models. That file cites the
lecture notes of Howard (2009) at Texas A&M University, which trace the numbers through the notes of Mahaffy (Math 636,
San Diego State University) to Purves, Sadava, Orians, and Heller, *Life: The Science of Biology*.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Predation(Interaction):
    def __init__(self, label, *, prey: Role, predators: Role, r=0.55, a=0.028, b=0.024, d=0.80):
        super().__init__(label)
        self.prey = prey
        self.predators = predators
        self.r = r
        self.a = a
        self.b = b
        self.d = d

    def _prepare(self, s):
        super()._prepare(s)
        x, y = s.get_value(f'{self.prey}.x'), s.get_value(f'{self.predators}.x')
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('r') * x - s.get_value('a') * x * y),
            DynamicLaw(target=y.diff(s.get_value('time')), rate=s.get_value('b') * x * y - s.get_value('d') * y),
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
system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Predation('predation', prey='prey', predators='predators'),
    ],
)
trajectory = system.prepare().simulate(horizon=np.arange(21.0))
trajectory.get_values('prey.x').round(1)[:6].tolist()
```

The `prepare` method of [System][skcomplex.systems.System] checks the system, compiles its [laws](glossary.md#law) into
one problem, and picks a solver. [simulate][skcomplex.systems.System.simulate] advances the problem from time 0 through
the [frames](glossary.md#frame) of its [horizon](glossary.md#horizon), here the times 0, 1, and so on to 20, one frame a
year. The simulated hares rise from 30.0 to 81.2 thousand in 1903 and fall to 18.6 thousand in 1905, as the records do.

```python continuation
fit = np.sqrt(np.mean((trajectory.get_values('prey.x') - hares) ** 2))
round(float(fit), 1), int(years[trajectory.get_values('prey.x').argmax()])
```

The root mean square difference to the records is 7.8 thousand pelts, and the simulated hares peak in 1903, the year
of the highest count. The system itself does not change in a run, so the same instance runs again with other params.

## The trajectory

A [TrajectoryResult][skcomplex.engine.runtime.TrajectoryResult] holds the frames of a run. Every
[state](glossary.md#state) and constant has a [dotted name](glossary.md#dotted-name), the [label](glossary.md#label)
of its component and the name of the value, such as `prey.x` or `predation.a`.

```python continuation
trajectory.names, trajectory.times[:3].tolist(), trajectory.states.shape, trajectory.constants.shape
```

- `names` lists the states `prey.x` and `predators.x`, then the constants `predation.r`, `predation.a`, `predation.b`,
  and `predation.d` of the interaction.
- `times` holds the time of every frame, 0, 1, 2, and so on.
- `states` holds one row per frame and one column per state, here 21 frames of 2 states.
- `constants` holds one row per frame and one column per constant, 21 by 4.

`get_values(name)` returns the column of one name, a state or a constant. A constant is recorded at every frame,
because [drive data](glossary.md#role-of-data) may change it during the run, as the next section shows.
`to_dataset()` returns the whole run as an `xarray.Dataset`, the structure that data take, so one run can be the data
of another.

A state of a group of [agents](glossary.md#agent), such as `herd.age`, is one row per frame while the group keeps its
members. When agents are born or die, `get_values` returns a list of one array per frame instead, in the order of the
agents at that frame, the values that `get_agents(group, frame)` gives.

## Params of a run

A system splits what a run needs into three places, as an estimator of scikit-learn does.

- The constructor takes the params, which `set_params` changes: the start values of the states, the constants, and
  arguments such as `random_state`, `observables`, `invariants`, `bindings`, `learning`, `solver`, and `backend`.
- `prepare(data)` takes the history, the data of the run up to now, as `fit` takes the training data.
- `simulate(horizon, data)` takes the query, the frame times to compute and the drivers over them, as `predict` takes
  new rows. Its `observers` stream the run to a viewer, as [Visualise](observe.md) shows.

The horizon of `simulate` is a number or an array. A number is the end time, with frames 1 apart for discrete maps and
[agents](glossary.md#agent). For other forms the frames lie 0.01 apart, raised to the smallest of 0.02, 0.05, 0.1, and
so on, in steps of 1, 2, and 5 times a power of ten, that keeps the run at most 1000 steps after the start frame. An
array gives the frame times themselves, such as `np.arange(201) * 0.5`. Every system that is not static needs a horizon,
as `predict` needs the rows, and no system keeps one of its own.

```python continuation
model = system.prepare()
len(model.simulate(horizon=np.arange(501) * 0.1).times), len(model.simulate(horizon=20).times)
```

Fifty years in frames of 0.1 give 501 frames. Twenty years at the default spacing take frames of 0.02, 1001 of them.
A call without a horizon raises an error that asks for one. Only a static system, one that solves objectives or
constraints, runs without a horizon, to its one frame at the start time.

`random_state` makes a [stochastic](glossary.md#stochastic) run reproducible, `observables` adds quantities computed at
every frame, and `invariants` names those that must stay constant. `solver` and `backend` choose how the run steps and
evaluates its laws, as the section on solvers shows.

### Data and its roles

Data are named variables over named dimensions, the model of xarray. A dict of `name: (times, values)` or
`name: value`, a pandas DataFrame indexed by time, an `xarray.Dataset`, and a trajectory are all data, and
`as_dataset` of `skcomplex.systems` turns each of them into an `xarray.Dataset`. A data variable names a system
variable by its dotted name and has one of three roles.

- **Start** sets a state before the run. A state given with no time or at one time starts.
- **Drive** sets a variable to the data values as the run goes. The value at a frame is the one at the last data time
  at or before it, so drive data act as steps. Data for a constant drive it by default.
- **Compare** holds observations, which leave a plain run as it is. A state or an observable given over time compares,
  and calibration and the learning option read it.

The param `bindings` maps a data variable to a system variable and a role when the names or the defaults do not
fit, such as `bindings={'temperature': ('forcing.F', 'drive')}`. After `prepare`, `bindings_` holds the system variable
and the role of every data variable. Start and compare data go to `prepare`, and drive data go to either. Drive data of
`simulate` take over from those of `prepare` from their first time on.

The first run covers 1900 to 1910, and the second starts from its last frame with predation switched off.

```python continuation
first = system.prepare().simulate(horizon=np.arange(11.0))
last = {name: first.get_values(name)[-1] for name in ('prey.x', 'predators.x')}
second = system.prepare(last).simulate(np.arange(11.0), data={'predation.a': ([0.0], [0.0])})
second.get_values('prey.x')[0] == first.get_values('prey.x')[-1], second.get_values('prey.x').round(1)[-1]
```

The values of `last` have no time, so they start the second run, and its times start again from 0. The predation rate
is driven to 0 from time 0. The second run starts at the 23.4 thousand hares where the first stopped. Without predation
the hares grow at the rate 0.55 a year and reach 5735.6 thousand in ten years, the exponential growth the lynx hold
back. Preparing again with other data does not compile the system again.

A forecast with forcing drives a constant over the horizon. The birth rate of the hares rises by 0.01 a year.

```python continuation
rates = 0.55 + 0.01 * np.arange(21.0)
forecast = system.prepare().simulate(np.arange(21.0), data={'predation.r': (np.arange(21.0), rates)})
forecast.get_values('predation.r')[[0, -1]].round(2).tolist()
```

The trajectory records the driven rate, 0.55 in the first year and 0.75 in the last. A DataFrame indexed by year, with
one column per driven variable, gives the same data.

The states of agents start the same way, one value per agent or one shared value. The hub and five leaves of a
star of eleven voters start with opinion 1. At every step each voter copies the opinion of a random neighbour.

```python continuation
import networkx as nx

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace


def copy_neighbor(agent, system):
    around = agent.get_neighbors()
    agent.opinion = around[int(system.random_state.integers(len(around)))].opinion


election = System(
    components=[Element('voters', states={'opinion': 0.0}, constants={'n_members': 11}), Interaction(
            'voting', laws=lambda s: [DynamicLaw(target=s.get_value('voters'), update=copy_neighbor)]
        )],
    space=NetworkSpace(nx.star_graph(10)),
    random_state=0,
)
opinions = [1.0] * 6 + [0.0] * 5
voters = election.prepare({'voters.opinion': opinions}).simulate(horizon=1)
voters.get_agents('voters', 0).values['opinion'].tolist()
```

The first frame holds the given opinions. The node of an agent on a network, such as `walkers.node`, and the
coordinates of an agent on a lattice are states too, so the same data choose where the agents start.

`predation__r` is a [param](glossary.md#param) of the constructor of its component, so
`set_params(predation__r=0.65)` changes the model, and the next `prepare` checks it again. Drive data change a value
during a run and leave the model as it is, so they name the value by its path, such as `predation.r`.

### Learning from the history

The param `learning` makes `prepare` run the system over the history and keep where it ends. `learning='run'`
runs it with its drive data, and `learning='nudging'`, for ordinary and stochastic differential equations, also pulls
every compared state toward its data at the rate `strength` of `learning_params`. Both leave the end state of the
history in `initial_state_` and its time in `start_time_`, so the next `simulate` continues from there, as a weather
forecast starts from the observed present.

A Lorenz system starts far from the truth and sees only the observed `x` of a true run over twenty time units. It
is written as a [system class](glossary.md#system-class), a [BaseSystem](core_components/systems.md#basesystem) that
builds its components from its params, so that two starts share one model.

```python continuation
from skcomplex.systems import BaseSystem


def get_flow(s):
    x, y, z = s.get_value('lorenz.x'), s.get_value('lorenz.y'), s.get_value('lorenz.z')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('sigma') * (y - x)),
        DynamicLaw(target=y.diff(s.get_value('time')), rate=x * (s.get_value('rho') - z) - y),
        DynamicLaw(target=z.diff(s.get_value('time')), rate=x * y - s.get_value('beta') * z),
    ]


class Lorenz(BaseSystem):
    def __init__(self, *, x=1.0, y=1.0, z=1.0, learning=None, learning_params=None):
        super().__init__('lorenz', learning=learning, learning_params=learning_params)
        self.x = x
        self.y = y
        self.z = z

    def _build_system(self):
        start = {'x': self.x, 'y': self.y, 'z': self.z}
        constants = {'sigma': 10.0, 'rho': 28.0, 'beta': 8 / 3}
        flow = Interaction('flow', constants=constants, laws=get_flow)
        return System(self.label, components=[Element('lorenz', states=start), flow])


truth = Lorenz().prepare().simulate(horizon=np.arange(2001) * 0.01)
observed = {'lorenz.x': (truth.times, truth.get_values('lorenz.x'))}
nudged = Lorenz(x=-5.0, y=10.0, z=40.0, learning='nudging', learning_params={'strength': 10.0})
nudged.prepare(observed)
end = [truth.get_values(name)[-1] for name in ('lorenz.x', 'lorenz.y', 'lorenz.z')]
learned = [nudged.initial_state_[name] for name in ('lorenz.x', 'lorenz.y', 'lorenz.z')]
nudged.bindings_, nudged.start_time_, np.round(learned, 1).tolist(), np.round(end, 1).tolist()
```

`bindings_` gives `lorenz.x` the role compare. The nudged system ends the history at time 20 near the true state,
the unobserved `y` and `z` included, which the coupling of the equations carries from `x`. A call of `simulate` then
forecasts from time 20.

### Training data

A system that trains, whose solver is `GradientDescentSolver`, takes its training data in `prepare` too. They are
arrays over the dimensions `sample` (or `episode`) and `step`, and `member` for a group, bound to the constants of
the nested system it trains by the name `<nested system>.<path>`. A nested system `decay` learns the rate of the map
$x \mapsto a x$ from the series $0.8^k$.

```python continuation fixture:extra_learning
import xarray as xr

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GradientDescentSolver
from skcomplex.systems import System
from skcomplex.types import Observable

unit = Element('unit', states={'a': 0.5, 'x': 1.0}, constants={'observed': 0.0})
decay = Interaction(
    'decay',
    laws=lambda s: [DynamicLaw(target=s.get_value('unit.x'), update=s.get_value('unit.a') * s.get_value('unit.x'))],
)
error = Observable('error', lambda s: (s.unit.x - s.unit.observed) ** 2)
solver = GradientDescentSolver(
    system='decay', trained=['unit.a'], loss=error, optimizer_params={'learning_rate': 0.05}, batch_size=1
)
fitting = System('fitting', components=[System('decay', components=[unit, decay])], solver=solver)
series = xr.Dataset({'decay.unit.observed': (('sample', 'step'), 0.8 ** np.arange(1, 11)[np.newaxis])})
trained = fitting.set_params(random_state=0).prepare(series).simulate(horizon=300)
round(float(trained.get_values('decay/unit.a')[-1]), 3)
```

The trained rate is 0.8, the rate of the series. Each epoch is one frame, so the horizon of 300 runs 300 epochs. The
page [Learning by gradient steps](build_a_custom_system/learning_by_gradient_steps.md) describes the training.

### Observables and invariants

An [observable](glossary.md#observable) is a value computed from the states at every frame. The Lotka and Volterra
model keeps the quantity

$$V = b H - d \ln H + a L - r \ln L$$

constant along every orbit, so it serves as a check of the numerical integration.

```python continuation fixture:extra_learning
from skcomplex.types import Observable


def get_conserved(t, values):
    prey, predators = values['prey.x'], values['predators.x']
    return 0.024 * prey - 0.80 * np.log(prey) + 0.028 * predators - 0.55 * np.log(predators)


conserved = Observable('conserved', function=get_conserved)
observed = (
    system.set_params(observables=[conserved], invariants={'conserved': 1e-3})
    .prepare()
    .simulate(horizon=np.arange(21.0))
)
observed.get_values('conserved').round(4)[[0, -1]].tolist()
```

The [Observable][skcomplex.types.Observable] reads the dotted names of the states and returns a number, which the
trajectory records under its label. The conserved quantity is -2.6514 at the start and at the end, and the run raises
no error, because it stays within the tolerance of 0.001 that `invariants` gives it. The section on solvers below shows
a run that leaves it.

## Solver and backend

The tags of a system choose its default solver before anything compiles. A solver advances the compiled problem in
time, and a backend turns its laws into numeric functions. The trajectory says which ones a run used, and the params
`solver` and `backend` replace them.

```python continuation fixture:extra_learning
tags = system.prepare().get_tags().system_tags
sorted(tags.time), sorted(tags.laws), trajectory.problem.form.value, trajectory.problem.backend
```

The model runs in continuous time with rate laws, so it compiles to
[ordinary differential equations](glossary.md#ordinary-differential-equation), which run on the NumPy backend. The
default solver of this form is `ScipyODESolver` with the method `LSODA` of SciPy. It starts with Adams methods and
switches to BDF methods while the system is [stiff](glossary.md#stiff), that is, while it mixes fast and slow time
scales, so stiff systems also run with the default solver.

A solver passed by hand must support the tags of the system, and a solver that lacks one raises a `TagError` that names
it, as [Check a system](check.md#the-solver) shows. A fixed-step solver suits a check of accuracy. Forward
Euler with a step of 0.1 drifts off the orbit, and the [invariant](glossary.md#invariant) catches it.

```python continuation fixture:extra_learning
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import ConservationError

rk4 = (
    system.set_params(solver=RungeKuttaSolver())
    .prepare()
    .simulate(horizon=np.arange(21.0))
    .get_values('prey.x')
    .round(1)[:6]
    .tolist()
)
euler = RungeKuttaSolver(method='euler', dt=0.1)
try:
    system.set_params(solver=euler, observables=[conserved], invariants={'conserved': 1e-3}).prepare().simulate(
        horizon=np.arange(21.0)
    )
except ConservationError as error:
    message = str(error)
rk4, message
```

`RungeKuttaSolver`, the classical Runge-Kutta method of order four, gives the same hares as the default solver. The
message says that the invariant changed from -2.65142 to -2.64349 at frame 1, time 1, beyond its tolerance. Forward
Euler gains a little on every turn of the cycle, so a smaller step or a solver of higher order fixes it.

### One model, two solvers

The solver is a param of the system, not of its components, so the same laws can run in two ways. In the reaction
$A + B \to C$ of the [running examples](index.md#the-running-examples), a jump fires at the rate $0.01 a b$ and
turns one molecule of `A` and one of `B` into one of `C`. By default the system is a jump process, run molecule by
molecule by `GillespieSolver`. Given `ScipyODESolver()`, the same system runs the rate equations of the mean, which
chemists write for large amounts.

```python continuation fixture:extra_learning
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import ScipyODESolver
from skcomplex.systems import System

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
molecules = [Element('A', states={'n': 100}), Element('B', states={'n': 80}), Element('C', states={'n': 0})]
network = System(components=[*molecules, bind], random_state=0).prepare()
counted = network.simulate(horizon=np.arange(6.0)).get_values('C.n').tolist()
averaged = network.set_params(solver=ScipyODESolver()).prepare().simulate(horizon=np.arange(6.0)).get_values('C.n')
counted, averaged.round(1).tolist()
```

The jumps make 43, 58, 65, 68, and 69 molecules of `C` after one to five time units, and the rate equations make 42.0,
56.9, 64.3, 68.8, and 71.7. With a hundred molecules the two agree within a few, and the fewer the molecules, the more
chance decides what happens.

### Exact samples of linear noise

`SDESolver` steps a system with noise by Euler-Maruyama, Heun, or Milstein steps, so a sample at a coarse time step
carries the error of the scheme. A linear system, whose drift is $A x + c$ with constant coefficients and whose noise
amplitudes are constant, has an exact Gaussian transition over any step. `ExactLinearSDESolver` draws every frame
interval from it in one step, so the recorded states carry no discretisation error whatever the time between frames.
It is chosen explicitly, by `solver=ExactLinearSDESolver()` or `solver='exact_linear_sde'`, and it refuses a system that
is not linear with a `SolverError` that names the state and suggests `SDESolver`. Its draws differ from those of
`SDESolver` for the same seed. The Ornstein-Uhlenbeck process, a particle pulled back to a mean with noise, is such a
system. With a step of one time unit and a return rate of 1, the exact samples keep the autocorrelation $e^{-1}$ of
the process from one frame to the next, while Euler-Maruyama at the same step forgets the past entirely.

```python continuation fixture:extra_learning
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import ExactLinearSDESolver, SDESolver


def lag_one(series):
    centred = series - series.mean()
    return float((centred[:-1] * centred[1:]).sum() / (centred * centred).sum())


relaxation = Interaction(
    'relaxation',
    constants={'k': 1.0, 'D': 0.25},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('particles.x').diff(s.get_value('time')),
            rate=-s.get_value('k') * s.get_value('particles.x'),
        ),
        DynamicLaw(target=s.get_value('particles.x'), noise=(2 * s.get_value('D')) ** 0.5),
    ],
)
particles = Element('particles', states={'x': 0.0}, constants={'n_members': 1})
process = System(components=[particles, relaxation], solver=ExactLinearSDESolver(), random_state=0)
frames = np.arange(5001.0)
exact = process.prepare().simulate(frames).get_values('particles.x')[:, 0]
stepped = process.set_params(solver=SDESolver(dt=1.0)).prepare().simulate(frames).get_values('particles.x')[:, 0]
round(lag_one(exact), 2), round(lag_one(stepped), 2)
```

The exact samples give a lag-one autocorrelation near $e^{-1} = 0.37$, and the Euler-Maruyama steps of the same
length give one near 0, since a step of $x' = -x$ of length 1 sets the state to its noise alone.

### Backends

The library has three backends.

-  `NumpyBackend` evaluates every law with NumPy arrays.
-  `NumbaBackend` generates one compiled function per form. It adds compiled cell lists for pair
  [interactions](glossary.md#interaction) and compiled loops for `RungeKuttaSolver`, `SDESolver`, `GillespieSolver`, and
  `IterationSolver`.
-  `JaxBackend` writes discrete maps and ordinary differential equations as pure JAX functions, which JAX traces,
  compiles, and differentiates. It is the backend of the inner system of a system that trains, and a forward backend
  that agrees with NumPy within 1e-10 in double precision.

Without a backend, `simulate` picks Numba when the [groups](glossary.md#group) of a system hold at least 1000
[members](glossary.md#member) in total. Compiling takes a second or two, which small systems such as the two populations
above do not win back. Compiled kernels are cached on disk, under `~/.cache/skcomplex` or the `cache_dir` of
`NumbaBackend(cache_dir=...)`, so running the same system again skips compilation.

## Random runs

The equations follow the mean of many animals. A small population also feels chance: a lynx may die before it finds a
hare, and the last predators may vanish. The model runs as random events, and `random_state` makes the runs
reproducible.

The pelt model is a set of four reactions, and a jump of a [`DynamicLaw`](core_components/laws.md#dynamiclaw) for each
runs them as random events. Each reaction fires one at a time, at random times whose rate is its
[propensity](glossary.md#propensity), the rate constant times the product of the reactant amounts. The gallery builds
larger networks from a table of reactions with a [class of its
own](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#reactionnetworksystem).
The amounts become counts of animals, as if the records described a small local population.

```python continuation fixture:extra_learning
def get_reactions(s):
    x, y = s.get_value('hares.x'), s.get_value('lynx.x')
    births = DynamicLaw(jumps={'jump': {'frequency': s.get_value('r') * x, 'change': {x: +1}}})
    hunting = DynamicLaw(jumps={'jump': {'frequency': s.get_value('a') * x * y, 'change': {x: -1}}})
    feeding = DynamicLaw(jumps={'jump': {'frequency': s.get_value('b') * x * y, 'change': {y: +1}}})
    deaths = DynamicLaw(jumps={'jump': {'frequency': s.get_value('d') * y, 'change': {y: -1}}})
    return [births, hunting, feeding, deaths]


reactions = Interaction(
    'reactions',
    constants={'r': 0.55, 'a': 0.028, 'b': 0.024, 'd': 0.80},
    laws=get_reactions,
)
jumps = System(
    components=[Element('hares', states={'x': 30}), Element('lynx', states={'x': 4}), reactions]
)
runs = [
    jumps.set_params(random_state=seed).prepare().simulate(horizon=np.arange(21.0)).get_values('hares.x')[:6].tolist()
    for seed in (0, 0, 1)
]
jumps.get_tags().system_tags.randomness, runs
```

The tags call the system `stochastic`, so the default solver is `GillespieSolver`, the exact [algorithm of
Gillespie](glossary.md#gillespie-algorithm) for random events in continuous time. The `random_state` fixes its random
numbers. Two runs with the seed 0 give the same hares, 30, 41, 58, 78, 44, and 9, and the seed 1 gives another path, 30,
49, 64, 48, 35, and 43. A run without a `random_state` draws a fresh path each time.

Values drawn while a system is written, such as the initial headings of a flock or a random network, come from a
generator of your own, such as `np.random.default_rng(4)`. A run repeats exactly when that generator is seeded and
`random_state` is fixed.

A random run answers a question the equations cannot, such as how often the lynx die out within ten years.

```python continuation fixture:extra_learning
ends = [
    jumps.set_params(random_state=seed).prepare().simulate(horizon=np.arange(11.0)).get_values('lynx.x')[-1]
    for seed in range(20)
]
sum(end == 0 for end in ends)
```

The lynx die out in 2 of 20 runs. `ensemble` of [Run experiments](run_experiments.md) runs many seeds at once.

The same `random_state` gives the same path on every backend. A fixed-step solver splits every frame into the same
number of equal steps on NumPy and Numba, and the Gillespie solver draws its events in the same order.

```python continuation fixture:extra_learning
from skcomplex.engine.backends import NumbaBackend, NumpyBackend

paths = [
    jumps.set_params(backend=backend, random_state=0).prepare().simulate(horizon=np.arange(21.0)).get_values('hares.x')
    for backend in (NumpyBackend(), NumbaBackend())
]
bool((paths[0] == paths[1]).all())
```

The two paths are equal.

### Recording and replaying draws

A recorded run keeps every random draw, so the same path can be scored under other params. This is the
[likelihood](glossary.md#likelihood) of a path, which [calibration](glossary.md#calibration) uses as its event
[loss](glossary.md#loss).

`record_draws=True` stores in `trajectory.draws` every named draw by its owner and name, with the step it fell in and
the arguments of its distribution, and every firing of a [jump](glossary.md#jump) law under Gillespie with its time
and law.
`replay=trajectory` runs a system with those draws forced to their recorded values. It computes the arguments of each
distribution from its own constants and states, and its trajectory holds the total log-probability of the forced
draws as `log_probability`.

```python continuation fixture:extra_learning
recorded = jumps.set_params(random_state=0).prepare().simulate(horizon=np.arange(21.0), record_draws=True)
scores = {}
for birth_rate in (0.45, 0.55, 0.65):
    candidate = jumps.set_params(reactions__r=birth_rate, random_state=0)
    replayed = candidate.prepare().simulate(horizon=np.arange(21.0), replay=recorded)
    scores[birth_rate] = round(float(replayed.log_probability), 1)
len(recorded.draws.firing_times), bool((replayed.states == recorded.states).all()), scores
```

The recorded run fires 614 reactions in twenty years. Every replay follows the same path, and its log-probability is
1537.1 for a birth rate of 0.45, 1538.8 for 0.55, and 1535.9 for 0.65. The rate that drew the path scores highest.

The draws of the laws of stochastic maps, such as `draw('kick', 'norm', loc=0, scale=s)`, are recorded, and so are the
named draws that the update functions of agents make through `system.draw(name, distribution, **arguments)`. A draw
from `system.random_state` is not, so an update function draws by name every random outcome that matters to a
likelihood.

A replayed Gillespie run fires the recorded laws at the recorded times and adds the log propensity of every firing
minus the integral of the total propensity, the exact log-likelihood of the path. A replay takes the same random
numbers as the recorded run, so replay with its random state, and the draws that are not named, such as the order of
agents, stay the same. A run that records or replays uses the NumPy backend unless one is given. A system whose draws
differ from those of the trajectory raises an error that names the draw and the step.

## Large systems

The two populations run in a fraction of a second. A system of many members needs a compiled backend, and the next
example, a gas of 50,000 molecules, shows one. The molecules feel no force and bounce off the walls of a box.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import NumbaBackend
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import System

rng = np.random.default_rng(0)
box = ContinuousSpace(extent=[1.0, 1.0], boundary='reflecting')
start = {'x': rng.uniform(0.0, 1.0, (50_000, 2)), "x'": rng.normal(0.0, 1.0, (50_000, 2))}
gas = System(
    components=[
        Element('gas', states=start, constants={'n_members': 50_000}, space=box),
        Interaction(
            'flight',
            laws=lambda s: [
                DynamicLaw(target=s.get_value('gas.x').diff(s.get_value('time'), 2), rate=0 * s.get_value('gas.x'))
            ],
        ),
    ],
    space=box,
    solver=RungeKuttaSolver(dt=0.01),
    backend=NumbaBackend(),
)
trajectory = gas.prepare().simulate(horizon=np.arange(51) * 0.01)
trajectory.get_values('gas.x').shape
```

The positions of the molecules form an array of 51 frames, 50,000 molecules, and 2 coordinates.

### Compiled functions in laws

A law can call a fast function of its own, once per member, with `Call(function, arguments)`. Each of 2000 herds grows
at a rate that saturates with its size.

```python
import numba
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.types import Call
from skcomplex.systems import System
from skcomplex.types import Role


@numba.njit
def saturating(t, n, r):
    return r * n / (1 + n)


class Saturation(Interaction):
    def __init__(self, label, *, target: Role, r=1.0):
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.n').diff(s.get_value('time')),
                rate=Call(saturating, (s.get_value(f'{self.target}.n'), s.get_value('r'))),
            )
        ]


herds = Element('herds', states={'n': 1.0}, constants={'n_members': 2000})
system = System(components=[herds, Saturation('growth', target='herds')])
round(float(system.prepare().simulate(horizon=np.arange(11) * 0.1).get_values('herds.n')[-1, 0]), 4)
```

Each herd grows from 1 to 1.5571 in one time unit. A function compiled with Numba runs inside the compiled kernels,
and the NumPy backend calls it from Python. The group holds 2000 members, so the run picks Numba by itself.

A plain Python function of the values, as in `DynamicLaw(target=s.get_value('rabbits.n', order=1), rate=lambda t,
values: ...)`, also works with the Numba backend. It runs in Python, though, and turns off the compiled stepper loops
for that kind of law.

## External simulators

A whole system can run in a third-party simulator while the library keeps its frames, trajectories, drive data, and
Rerun visualization. `LammpsSolver` runs particle systems in LAMMPS, which integrates them with velocity Verlet. The
100 atoms under the Lennard-Jones potential and a drag start on a square grid.

```python fixture:extra_physics_particles
import numpy as np
from sage.all__sagemath_symbolics import sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.solvers import LammpsSolver
from skcomplex.systems import System
from skcomplex.types import Role


class LennardJones(Interaction):
    def __init__(self, label, *, target: Role, cutoff=2.5, epsilon=1.0, sigma=1.0):
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.epsilon = epsilon
        self.sigma = sigma

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        force = (
            24
            * s.get_value('epsilon')
            * (2 * (s.get_value('sigma') / r) ** 12 - (s.get_value('sigma') / r) ** 6)
            / r**2
            * separation
        )
        within = Neighborhood('radius', {'radius': self.cutoff})
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=neighbors(force, neighborhood=within))]


class Drag(Interaction):
    def __init__(self, label, *, target: Role, gamma=1.0):
        super().__init__(label)
        self.target = target
        self.gamma = gamma

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=-s.get_value('gamma') * x.diff(s.get_value('time')))
        ]


def get_pair_coefficients(value):
    return f'{float(value("epsilon")[0])} {float(value("sigma")[0])}'


def get_drag_fix(name, group, value, **kwargs):
    return f'fix {name} {group} viscous {float(value("gamma")[0])}'


side = np.arange(10) * 1.2
grid = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
pairs = {LennardJones: ('lj/cut', get_pair_coefficients)}
fixes = {Drag: get_drag_fix}
atoms = System(
    components=[
        Element('atoms', states={'x': grid}, constants={'n_members': 100}),
        LennardJones('lj', target='atoms'),
        Drag('air', target='atoms', gamma=1.0),
    ],
    space=ContinuousSpace(n_dim=2),
    solver=LammpsSolver(dt=0.005, pairs=pairs, fixes=fixes),
    random_state=0,
)
trajectory = atoms.prepare().simulate(horizon=np.arange(21) * 0.05)
trajectory.get_values('atoms.x').shape
```

The positions come back from LAMMPS as 21 frames of 100 atoms in 2 dimensions. Two maps tell the solver how to write
the interactions in LAMMPS.

- `pairs` maps pair potential classes to native LAMMPS pair styles, with a function that writes their coefficients.
- `fixes` maps interaction classes to native fixes, with a function that writes the fix. It is called with the keyword
  arguments `name`, `group`, `value`, `mass`, and `seed`, and takes `**kwargs` for those it ignores.

You write both maps for each class of your own, as above, and the gallery holds those of its [particle
interactions](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/particles/_lammps.py).
A function in `fixes` reads a seed from the random state of the run with `seed()`, for a stochastic fix such as
`fix langevin`.

Before the first frame the solver checks the system. It raises one error that lists every element, interaction, and
law it cannot run. The library translates a system to LAMMPS as follows.

- Elements and groups with a vector position whose laws set its second derivative, such as `atoms`, become one atom
  type per element or group. The velocities of the atoms are the first derivatives of the positions. Their mass is
  the constant `mass` of the interaction that binds them, or 1 without one.
- Two or three dimensions become `dimension 2` with `fix enforce2d`, or `dimension 3`.
- `ContinuousSpace(extent, boundary='reflecting')` becomes `fix wall/reflect` at `0` and the extent.
- `ContinuousSpace(extent, boundary='periodic')` becomes periodic boundaries of the extent, shared by every group.
- A class in `pairs`, such as `LennardJones` above, becomes its native pair style, such as `pair_style lj/cut`.
- A class in `fixes` becomes its native fix, such as `fix addforce`, `fix viscous`, or `fix langevin`.
- Any other interaction that only changes the derivatives of the positions becomes `fix external`, which the library
  evaluates at every step.

## Co-simulation

Some systems hold components that need different solvers, such as farming agents next to the differential equation of
the land they harvest. Such a system is split into [partitions](glossary.md#partition) at the boundaries of its [nested
systems](glossary.md#nested-system), and each partition runs with its own solver.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System


def collect(agent, system):
    agent.wealth += 0.05 * float(system.inputs['land/stock.n'])


growth = Interaction(
    'growth',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('stock.n').diff(s.get_value('time')),
            rate=s.get_value('stock.n') * (1 - s.get_value('stock.n') / 1000),
        )
    ],
)
income = Interaction('income', laws=lambda s: [DynamicLaw(target=s.get_value('farmers'), update=collect)])
harvest = Interaction(
    'harvest',
    constants={'effort': 0.05},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('land/stock.n').diff(s.get_value('time')),
            rate=-s.get_value('effort')
            * reduction(1, kind='count', over=s.get_value('village/farmers'))
            * s.get_value('land/stock.n'),
        )
    ],
)
land = System('land', components=[Element('stock', states={'n': 1000.0}), growth])
village = System('village', components=[Element('farmers', states={'wealth': 0.0}, constants={'n_members': 10}), income])
trajectory = System(components=[harvest, land, village]).prepare().simulate(horizon=50)
round(trajectory.get_values('land/stock.n')[-1]), trajectory.get_agents('village/farmers', 50).values['wealth'].size
trajectory.get_values('village/farmers_count.value')[-1]
```

The land is a differential equation and the village holds agents, so each runs as its own partition. After fifty years
the village still counts 10 farmers.

Each nested system keeps the time its own laws imply, and no time is given to any of them. A nested system whose laws
are updates steps once per unit of time, and one whose laws are rates runs in continuous time between those steps. A
heater that a thermostat switches once a minute is a discrete controller next to a continuous room.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Heating(Interaction):
    def __init__(self, label, *, room: Role, heater: Role, k=0.1):
        super().__init__(label)
        self.room = room
        self.heater = heater
        self.k = k

    def _prepare(self, s):
        super()._prepare(s)
        room = s.get_value(self.room)
        self.laws_ = [
            DynamicLaw(
                target=room.T.diff(s.get_value('time')),
                rate=-s.get_value('k') * room.T + s.get_value(f'{self.heater}.power'),
            )
        ]


class Thermostat(Interaction):
    def __init__(self, label, *, heater: Role, room: Role):
        super().__init__(label)
        self.heater = heater
        self.room = room

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.heater}.power'), update=(s.get_value(f'{self.room}.T') < 5) * 1.0)
        ]


house = System(
    components=[
        Thermostat('thermostat', heater='control/heater', room='house/room'),
        Heating('heating', room='house/room', heater='control/heater'),
        System('control', components=[Element('heater', states={'power': 0.0})]),
        System('house', components=[Element('room', states={'T': 0.0})]),
    ],
).prepare()
trajectory = house.simulate(horizon=np.arange(61.0))
house.form_, set(trajectory.get_values('control/heater.power').tolist())
```

The thermostat changes the heater once a minute, and the room warms or cools in continuous time in between.

Every nested system whose laws fit one form becomes a partition. A law joins the partition that owns its target, so
an interaction of the parent system may contribute to several partitions. A nested system whose own elements mix law
kinds raises `IncompatibleLawsError`, with its path and the suggestion to split it.

Every partition holds the states of the other partitions as inputs, which keep their values from the last
synchronisation point while it advances. A law of one partition reads a reduction of a group of another through a path
of the group, such as `reduction(1, kind='count', over=s.get_value('village/farmers'))` or
`reduction(s.get_value('village/farmers.wealth'))`. The [co-simulation](glossary.md#co-simulation) computes every
reduction of agents at each synchronisation point and holds it until the next, in the state `value` of an element next
to the group, such as `village/farmers_count.value`. A reduction of an element group reads the states of the other
partition, which keep their values from the last synchronisation point too. The update functions of agents read the
states of other partitions through `system.inputs[name]`, such as `system.inputs['land/stock.n']`.

`CoSimulationSolver` advances every partition with its own solver, chosen per partition through
`solvers={'land': ScipyODESolver()}`, and exchanges inputs every `sync_dt`. This interval defaults to the frame
duration and must divide it, and it must be a whole number of steps for discrete and agent partitions. The default
Gauss-Seidel scheme advances partitions in system order, each reading the values already advanced by those before it.
`scheme='jacobi'` advances all of them from the values at the start of the interval.

Splitting adds an error of first order in `sync_dt`. Halving `sync_dt` roughly halves it, at the cost of more
exchanges. `CoSimulationSolver(split=True)` splits a system that fits one form, which shows the error against the
joint solution.
