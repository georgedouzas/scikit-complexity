# Run experiments

This tutorial runs the hare and lynx model many times and reads what the runs say together. It [sweeps](glossary.md#sweep) the rates,
repeats a [stochastic](glossary.md#stochastic) version, compares an intervention with the baseline, ranks the rates by their effect, measures how
often the lynx fall to a dangerous level, and finds where the cycles settle. Every experiment is a function of
[`skcomplex.experiments`][skcomplex.experiments] that takes a [system](glossary.md#system) and returns a dict of arrays, as
`cross_validate` of scikit-learn does, or a frozen result, as the model selection functions of scikit-learn take an
estimator. As `cross_val_score` fits clones of an estimator, an experiment
clones the system, sets the values of a run with `set_params`, prepares the clone, and simulates it, so the system you
pass in never changes. As `cross_validate` routes the arguments of `fit`, an experiment routes its `data` to `prepare`
and its `horizon` to `simulate`, the end time or the frame times of every run.

## The running example

The model is the predator and prey cycle of the snowshoe hare and the Canada lynx, built in the tutorial
[Build a custom system](build_a_custom_system/index.md). The interaction `Predation` holds it with the rates of
Carpenter (2018): the growth rate `r` of the hares, the rate `a` at which the lynx remove hares, the rate `b` at which
eating hares feeds the lynx, and the death rate `d` of the lynx, all per year. The runs start from the pelt records of
1900, 30.0 thousand hares and 4.0 thousand lynx.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        x, y = s.prey.x, s.predators.x
        self.laws_ = [
            DynamicLaw(target=x.diff(s.t), rate=s.r * x - s.a * x * y),
            DynamicLaw(target=y.diff(s.t), rate=s.b * x * y - s.d * y),
        ]


system = System(
    elements=[Element('prey', values={'x': 30.0}), Element('predators', values={'x': 4.0})],
    interactions=[Predation('predation', prey='prey', predators='predators')],
)
system.prepare().parameters_
```

The system has the populations `prey` and `predators`, each with the [state](glossary.md#state) `x`, and the
[interaction](glossary.md#interaction) `predation`, which holds the four rates. An experiment names a value in two ways.
A name without a dot is a name that `set_params` takes, such as `predation__r`, the label of a component and the name of
its parameter joined by two underscores. It is set on a clone, which is prepared again. A dotted path, such as
`predation.r` or `prey.x`, is a parameter or an initial state of a component, which keeps its value for the whole run of
a clone prepared once.

## Sweeps

A sweep runs the system once per row of a design and scores every run, as `scoring` of scikit-learn scores every fold.
Here [`sweep`][skcomplex.experiments.sweep] runs three growth rates of the hares. The argument `scoring` names
every scorer. A scorer is a state path, which gives the last value of the state, or a function of a
[trajectory](glossary.md#trajectory), which gives what it returns, a number or a whole series.

```python continuation
from skcomplex.experiments import sweep


def hare_peak(trajectory):
    return float(trajectory.get_values('prey.x').max())


def lynx(trajectory):
    return trajectory.get_values('predators.x')


scoring = {'peak': hare_peak, 'lynx': lynx, 'last_lynx': 'predators.x'}
swept = sweep(system, {'predation__r': [0.45, 0.55, 0.65]}, scoring=scoring, horizon=np.arange(21.0))
swept['param_predation__r'].tolist(), swept['score_peak'].round(1).tolist()
```

The highest count of hares over twenty years rises with their growth rate, from 69.8 thousand at `r = 0.45` through
81.2 thousand at the estimate of Carpenter to 85.8 thousand at `r = 0.65`. The result is a dict with one entry per run
in every value, as `cross_validate` returns. `params` holds the row of every run, `param_<name>` the value of every
name of the rows, `scenario`, `replicate`, and `random_state` the [scenario](glossary.md#scenario), the replicate, and
the seed of every run, and `score_<name>` the score of every scorer. Series of one length are stacked with one row per
run.

```python continuation
swept['score_lynx'].shape, swept['score_last_lynx'].round(1).tolist()
```

`score_lynx` holds the lynx of the three runs at the 21 [frames](glossary.md#frame) of the years 1900 to 1920, and
`score_last_lynx` their last values. Without `scoring`, a sweep scores the last value of every observable, or of every
state when the system declares none.

### Designs

A grid runs every combination of the values it is given. For several inputs a sampled design covers the space with
fewer runs. The rates below are dotted paths, and `design='latin_hypercube'` draws 8 rows, one in every eighth of the
range of each rate. A pandas data frame reads the result as a table, one row per run, when every score is a number.

```python continuation
import pandas as pd

bounds = {'predation.r': (0.4, 0.7), 'predation.d': (0.6, 1.0)}
sampled = sweep(
    system, bounds, design='latin_hypercube', n=8, horizon=np.arange(21.0), scoring={'peak': hare_peak}, random_state=0
)
frame = pd.DataFrame({name: values for name, values in sampled.items() if name != 'params'})
frame[['param_predation.r', 'param_predation.d', 'score_peak']].round(2).head(3).values.tolist()
```

The first three rows pair a growth rate and a death rate with the peak of the hares they produce, such as 0.53 and 0.79
with a peak of 77.85 thousand. The designs are these:

- `'grid'`, the default, runs every combination of a sequence of values per name, the last name varying fastest.
- `'random'` draws `n` rows uniformly within a pair `(low, high)`, or from a SciPy distribution given per name.
- `'latin_hypercube'` draws `n` rows with one in every stratum of every name.
- `'sobol'` takes `n` points of a scrambled Sobol sequence, best with `n` a power of 2.

The sweep prepared the model once for all eight rows. Runs that change only dotted paths or initial states simulate one
prepared clone, while each new value of a [model parameter](glossary.md#model-parameter) such as `predation__r` clones
and prepares the system again. A study of thousands of rows should therefore sweep dotted paths.

A sequence of mappings is a design of given rows, which run as they are. The first argument may also be a factory of
systems, a function that takes the values of a row as keyword arguments and returns the system of that row.

```python continuation
def get_pelts(hares, lynx, **rates):
    elements = [Element('prey', values={'x': hares}), Element('predators', values={'x': lynx})]
    return System(elements=elements, interactions=[Predation('predation', prey='prey', predators='predators', **rates)])


records = {'hares': 30.0, 'lynx': 4.0, 'r': 0.55, 'a': 0.028, 'b': 0.024, 'd': 0.80}
rows = [records, {**records, 'lynx': 8.0}]
given = sweep(get_pelts, rows, scoring={'peak': hare_peak}, horizon=np.arange(21.0))
given['score_peak'].round(1).tolist()
```

Twice as many lynx in 1900 hold the highest count of the hares down from 81.2 to 59.9 thousand.

### Systems of components

A [`System`][skcomplex.systems.System] reaches the parameters of its components by nested names,
`<label>__<parameter>`, as a scikit-learn `Pipeline` reaches the parameters of its steps. A
[nested system](glossary.md#nested-system) adds its own label. Here the model is the component `pelts` of a larger
system, so its growth rate is `pelts__predation__r` and its hares are `pelts/prey.x`.

```python continuation
pelts = System('pelts', elements=system.elements, interactions=system.interactions)
records = System(systems=[pelts])
before = records.get_params()


def nested_peak(trajectory):
    return float(trajectory.get_values('pelts/prey.x').max())


nested = sweep(records, {'pelts__predation__r': [0.45, 0.65]}, scoring={'peak': nested_peak}, horizon=np.arange(21.0))
nested['score_peak'].round(1).tolist(), records.get_params() == before
```

The peaks are those of the sweep of `predation__r` above, 69.8 and 85.8 thousand, and the system keeps its parameters,
since every run sets `pelts__predation__r` on a clone.

### Analyses of every run

An analysis function runs on every trajectory of an experiment inside a scorer, which keeps only what the study needs.
Here [`spectrum`][skcomplex.analysis.spectrum] computes the power spectrum of the hares, and the frequency of the
highest power gives the period of the cycle. The setting `dt` gives the spectrum the time between frames, so its
frequencies are per year.

```python continuation
from skcomplex.analysis import spectrum


def period(trajectory):
    power = spectrum(trajectory, variables=['prey.x'], kind_params={'dt': 0.5})
    return float(1 / power.frequencies[power.power[0].argmax()])


rates = {'predation__r': [0.45, 0.65]}
cycles = sweep(system, rates, scoring={'period': period}, horizon=np.arange(121) * 0.5)
cycles['score_period'].round(1).tolist()
```

The cycle lasts about 12.1 years at `r = 0.45` and 10.1 years at `r = 0.65`, so faster growth of the hares shortens
it, towards the cycle of about ten years in the records. Sixty years give a coarse spectrum. The times between the
peaks of the same runs are 11.4 and 10.0 years, and a study of the period would run longer or measure those times.

## Ensembles

An [ensemble](glossary.md#ensemble) repeats the runs of a stochastic system with independent seeds, to show the spread of its
outcomes. Every run gets its own seed, which becomes the parameter `random_state` of a clone of the system. [`ensemble`][skcomplex.experiments.ensemble] refuses the [deterministic](glossary.md#deterministic) model, because its runs repeat one
another.

```python continuation
from skcomplex.errors import TagError
from skcomplex.experiments import ensemble

try:
    ensemble(system, replicates=5, horizon=10)
except TagError as error:
    message = str(error)
message
```

The message says that `ensemble` needs the randomness `stochastic` while the system is deterministic. The fix is to run
it once with `simulate`, or to give it a component or a [solver](glossary.md#solver) that draws. The
randomness is one of the capability [tags](glossary.md#tag) of a system, which the page [Check a system](check.md)
describes.

On a small island the populations are counted one animal at a time, and chance decides each birth and death. A jump of a
[`DynamicLaw`](core_components/laws.md#dynamiclaw) for each of the four terms of the model makes it a random event that
changes a count by one animal, drawn by the algorithm of Gillespie. Each law holds the rate of its event and the change
of the count.

```python continuation
from skcomplex.components.laws import DynamicLaw


def get_events(s):
    x, y = s.prey.x, s.predators.x
    return [
        DynamicLaw(jumps={'jump': {'frequency': s.r * x, 'change': {x: +1}}}),
        DynamicLaw(jumps={'jump': {'frequency': s.a * x * y, 'change': {x: -1}}}),
        DynamicLaw(jumps={'jump': {'frequency': s.b * x * y, 'change': {y: +1}}}),
        DynamicLaw(jumps={'jump': {'frequency': s.d * y, 'change': {y: -1}}}),
    ]


events = Interaction(
    'events',
    roles={'prey': 'prey', 'predators': 'predators'},
    params={'r': 0.55, 'a': 0.028, 'b': 0.024, 'd': 0.80},
    laws=get_events,
)
island = System(
    elements=[Element('prey', values={'x': 30}), Element('predators', values={'x': 4})], interactions=[events]
)
runs = ensemble(island, replicates=20, scoring={'lynx': lynx}, random_state=0, horizon=np.arange(11.0))
values = runs['score_lynx']
values.shape, int((values[:, -1] == 0).sum())
```

`score_lynx` holds one row of values per run, and `random_state` the seed of every run. The 20 runs of ten years
hold 11 values each, and in 7 of them the lynx have died out by the tenth year. The deterministic model never
reaches zero, so the extinctions come from chance alone. NumPy gives the mean and the quantiles of the last values
across the replicates.

```python continuation
import numpy as np

last = values[:, -1]
round(float(last.mean()), 1), round(float(np.quantile(last, 0.05)), 1), round(float(np.quantile(last, 0.95)), 1)
```

After ten years the island holds 3.9 lynx on average, with 0.0 at the 5% quantile and 10.2 at the 95%
quantile. A study of the risk of extinction would run hundreds or thousands of replicates.

Every replicate gets its own seed, spawned from `random_state` in a fixed order, and every row and scenario of a
replicate shares it, so they differ only through their values. The seed becomes the parameter `random_state` of a
system that takes one, which seeds what it draws when it is built and its run. The results are therefore the same
whether the runs go one after another, on threads, or on processes, which the argument `executor` chooses with
`'serial'`, `'thread'`, or `'process'`, in the role of `n_jobs` of scikit-learn. A sweep with `replicates` greater than
one repeats every row in the same way.

Every experiment takes `verbose`, as the experiments of scikit-learn do. It sets the level of the logger `skcomplex`
for the call and restores it afterwards: 0, the default, keeps warnings only, 1 logs progress, such as the runs done
out of the total, and 2 logs details too. When the logger has no handler, the call adds one that writes to standard
error, so `ensemble(system, horizon=20, replicates=50, verbose=1)` prints `1 of 50 calls done.` and so on as the runs
finish.

## Scenarios

A scenario is a named variant of a system, such as an intervention, compared with the baseline under the same random
draws. The settings of a scenario, a dict in the dict `scenarios` keyed by its name, change values before the
run with `overrides`, drive parameters during the run with `data`, or replace the system with `system` for a change
of structure. Here trappers raise the death rate of the lynx from 0.80 to 1.0 from year 10 on, and
[`compare_scenarios`][skcomplex.experiments.compare_scenarios] runs both scenarios.

```python continuation
from skcomplex.experiments import compare_scenarios

scenarios = {'baseline': {}, 'trapping': {'data': {'predation.d': ([10.0], [1.0])}}}


def hares_after_trapping(trajectory):
    return float(trajectory.get_values('prey.x')[trajectory.times >= 10].mean())


compared = compare_scenarios(system, scenarios, scoring={'hares': hares_after_trapping}, horizon=60)
compared['scenario'].tolist(), compared['score_hares'].round(1).tolist()
```

The scorer averages the hares over the frames from year 10 on, so the means cover the years after the trapping starts.
The hares average 34.4 thousand without trapping and 41.6 thousand with it. This is the principle of Volterra: the
average of the prey over a cycle is `d / b`, which is 33.3 at `d = 0.80` and 41.7 at `d = 1.0`, so killing the
predators raises the average of their prey. A scenario with `overrides={'predators.x': 8.0}` would start from more lynx
instead. Every scenario of a replicate shares one seed, so the scenarios of a stochastic system differ only
through what they change.

## Sensitivity

[Sensitivity analysis](glossary.md#sensitivity-analysis) ranks the inputs of a model by their effect on one output. Here the output is the count of hares
in 1903, the year of the first peak, and each of the four rates varies by a tenth to a fifth around its estimate.
[`sensitivity`][skcomplex.experiments.sensitivity] reads one score per run, here the last value of the state
path given as `scoring`, so the runs stop at year 3.

```python continuation
from skcomplex.experiments import sensitivity

rates = {
    'predation.r': (0.45, 0.65),
    'predation.a': (0.023, 0.033),
    'predation.b': (0.019, 0.029),
    'predation.d': (0.7, 0.9),
}
one_at_a_time = sensitivity(system, rates, scoring='prey.x', method='oat', horizon=np.arange(4.0))
one_at_a_time.ranking, {name: round(effect, 1) for name, effect in one_at_a_time.effects.items()}
```

The method `'oat'` moves one input at a time from its lower to its upper bound, with the others at their midpoints, and
gives the change of the output. The feeding rate `b` matters most: raising it lowers the peak by 41.0 thousand hares,
because fed lynx multiply faster and eat the hares sooner. The growth rate `r` raises the peak by 16.1 thousand, the
death rate `d` by 15.9 thousand, and the hunting rate `a` lowers it by 11.4 thousand.

One move per input misses interactions between inputs. The method `'morris'` takes random paths through a grid of
four levels per input and averages the absolute effects of the steps, and `'sobol'` splits the variance of the output
into shares, with SALib. A method takes its settings in `method_params`, as a solver does: the number of paths
`n_trajectories` for Morris and the number of base points `n_samples` for Sobol.

```python continuation fixture:extra_inference
settings = {'scoring': 'prey.x', 'horizon': np.arange(4.0), 'random_state': 0}
screening = sensitivity(system, rates, method='morris', method_params={'n_trajectories': 10}, **settings)
variance = sensitivity(system, rates, method='sobol', method_params={'n_samples': 64}, **settings)
screening.ranking, {name: round(index, 2) for name, index in variance.total_order.items()}
```

Both methods agree on the ranking `b`, `r`, `d`, `a`. The total Sobol index of `b` is 0.95, so the feeding rate alone
drives most of the variance of the peak, and the index of `r` is 0.2. The Morris screening ran 50 runs, 10 paths of 5
steps each. The Sobol analysis ran 384 runs, six for each of the 64 base points, and its indices carry confidence
intervals in `first_order_conf` and `total_order_conf`. A study would run at least 1024 base points, the default.

## Basin stability

[Basin stability](glossary.md#basin-stability) draws many initial states and asks which final behaviour each one ends in. The share of initial states
that reach a behaviour measures how stable it is against large disturbances. The cycles of Lotka and Volterra are
neutral: every initial state runs on a cycle of its own and no cycle attracts the others. So the classifier below
labels an outcome rather than an [attractor](glossary.md#attractor), whether the lynx fall below one thousand animals during twenty years, a
level at which a real population risks dying out.
[`basin_stability`][skcomplex.experiments.basin_stability] draws the initial states uniformly within the bounds.

```python continuation fixture:extra_inference
from skcomplex.experiments import basin_stability


def lynx_fate(trajectory):
    lowest = trajectory.get_values('predators.x').min()
    return 'below one thousand' if lowest < 1.0 else 'above one thousand'


starts = {'prey.x': (5.0, 100.0), 'predators.x': (1.0, 40.0)}
basins = basin_stability(system, starts, lynx_fate, n=100, random_state=0, horizon=np.arange(41) * 0.5)
{label: round(share, 2) for label, share in basins.fractions.items()}, round(basins.errors['below one thousand'], 2)
```

Of 100 initial states, 96 keep the lynx above one thousand and 4 drive them below, with a standard error of 0.02 on
each share. The initial states sit in `rows` and their labels in `labels`. With `vectorized=True` all initial states run
as the [members](glossary.md#member) of one simulation, which is faster for many small runs. A study would draw thousands of initial states.

A state that is not a scalar, such as a vector or the states of the nodes of a network, is drawn one component at a
time, so the initial states fill the whole box and not only its diagonal. Every row records one entry per component,
named by an indexed path such as `elements.x[0]`. An indexed path also gives one component bounds of its own, and a
component that no path names keeps the initial value of the system. Every experiment that takes dotted paths, a sweep
included, takes indexed paths. Below, two tipping elements in a chain start with the first anywhere in its range and
the second already tipped. Each element has a lower and an upper stable state and is pushed up by its tipped neighbours,
as in the gallery script of the
[tipping cascade](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/climate/plot_tipping_cascade_network.py).

```python continuation fixture:extra_inference
import networkx as nx

from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace


def get_folds(s):
    x = s.target.x
    return [DynamicLaw(target=x, rate=x - x**3 + neighbors(0.2 * (s.target.other.x + 1)))]


tipping = Element('elements', values={'x': -1.0}, space=NetworkSpace(nx.path_graph(2)))
chain = System(elements=[tipping], interactions=[Interaction('cascade', roles={'target': 'elements'}, laws=get_folds)])
bounds = {'elements.x': (-2.0, 2.0), 'elements.x[1]': (0.5, 1.5)}
first = basin_stability(chain, bounds, lambda run: 'any', n=3, horizon=1, random_state=0).rows[0]
sorted(first), bool(0.5 <= first['elements.x[1]'] <= 1.5)
```

A range on the vector `elements.x` of two nodes gives the two entries `elements.x[0]` and `elements.x[1]`, and the
indexed path keeps the second node within its own range. With `executor='process'`, the classifier must be defined at
module level, since a lambda or a local function cannot be sent to another process, and `basin_stability` says so
before any run. A classifier may return any hashable label, a string, a number, or a tuple.

## Orbit diagrams

An [orbit diagram](glossary.md#orbit-diagram) shows the values a state visits after a transient, for every value of a parameter. A single value
means the run settles at a [steady state](glossary.md#steady-state), a few values a periodic cycle, and many values a cycle that does not repeat
at the sampled times. With a carrying capacity `K` the hares grow logistically, and the cycles of the model damp
towards a steady state. The interaction `crowding` below adds the missing term of the logistic growth, `-r x^2 / K`.
[`orbit_diagram`][skcomplex.experiments.orbit_diagram] runs three capacities for 200 years
and keeps the next 20 yearly values of the lynx.

```python continuation fixture:extra_inference
from skcomplex.experiments import orbit_diagram

crowding = Interaction(
    'crowding',
    roles={'target': 'prey'},
    params={'r': 0.55, 'K': 200.0},
    laws=lambda s: [DynamicLaw(target=s.target.x, rate=-s.r * s.target.x**2 / s.K)],
)
crowded = System(elements=system.elements, interactions=[*system.interactions, crowding])
diagram = orbit_diagram(
    crowded,
    'crowding.K',
    [40.0, 200.0, 2000.0],
    'predators.x',
    transient=200,
    keep=20,
    horizon=np.arange(220.0),
    decimals=1,
)
diagram.periods.tolist(), [round(float(points.max() - points.min()), 1) for points in diagram.points]
```

`periods` holds the period of every orbit, the smallest shift after which the kept values, rounded to `decimals`,
here one decimal, repeat in full, or 0 when they never do, and `points` holds the kept values. A capacity of 40 or 200
thousand hares settles the lynx at one value, a period of 1, while at 2000 thousand the lynx do not repeat within the
20 kept years, a period of 0, and still swing over a range of 19.3 thousand after 200 years. A richer habitat damps the cycles more slowly. The same
function shows the period doubling of a map, such as the logistic map in the page [Analyse](analyse.md).

## Calibration and evaluation

Fitting the rates to the pelt records is the subject of the page [Calibrate](calibrate.md), which runs every method of
`calibrate`, from a local least squares fit to [Markov chain Monte Carlo](glossary.md#markov-chain-monte-carlo). The same page samples
[virtual populations and fits every individual](calibrate.md#virtual-populations) of a data set on its
own, with `virtual_population` and `calibrate_individuals`.

Whether a fit can be trusted is the subject of the page [Evaluate](evaluate.md). It compares the fit with the records,
checks the [credible intervals](glossary.md#credible-interval) of a [posterior](glossary.md#posterior) method with `posterior_coverage`, and asks with `identifiability` which
rates the records determine.
