# Learning by gradient steps

A system can learn its constants from data by gradient descent, as a neural network is trained. Such a system runs in
two times. The inner time steps a system through its inputs. The outer time steps through training, one epoch at a
time, and its states are the trained constants of the inner system. Its law is a gradient step on a loss of the runs of
the inner system.

## Training a system

A subscription service keeps the same share $a$ of its customers every month, so the share $x$ still subscribed
follows $x_{n+1} = a x_n$. Ten months of data show the shares $0.8^n$, and training finds $a$ from a first guess of
$0.5$. The element `cohort` holds the share `x`, the monthly retention `a`, and the observed share, and the system
`retention` lets `x` shrink by `a` every month. The outer system `fitting` holds `retention` as a nested system and
runs it with a `GradientDescentSolver`, whose params name the nested system, the trained constant `cohort.a`, and a
squared error to minimise. `prepare` takes the observed series as training data, and `simulate` runs 300 epochs.

```python fixture:extra_learning
import numpy as np
import xarray as xr

from skcomplex.types import Observable
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import GradientDescentSolver
from skcomplex.systems import System


def squared_error(s):
    return (s.cohort.x - s.cohort.observed) ** 2


kept = 0.8 ** np.arange(1, 11)
cohort = Element('cohort', states={'a': 0.5, 'x': 1.0}, constants={'observed': 0.0})
churn = Interaction(
    'churn',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('cohort.x'), update=s.get_value('cohort.a') * s.get_value('cohort.x'))
    ],
)
retention = System('retention', components=[cohort, churn])
solver = GradientDescentSolver(
    system='retention',
    trained=['cohort.a'],
    loss=Observable('error', squared_error),
    optimizer_params={'learning_rate': 0.05},
    batch_size=1,
)
fitting = System('fitting', components=[retention], solver=solver, random_state=0)
data = xr.Dataset({'retention.cohort.observed': (('sample', 'step'), kept[np.newaxis])})
trajectory = fitting.prepare(data).simulate(horizon=300)
round(float(trajectory.get_values('retention/cohort.a')[-1]), 3), bool(trajectory.get_values('solver/loss')[-1] < 1e-6)
```

The trained retention is 0.8, the retention of the data, and the loss of the last epoch is below `1e-6`. Training is
the solver of the outer system, not a component of its own. The solver names the inner system by its label in
`system` and the trained constants by their paths in `trained`, so nothing marks the value `a` itself. Each system keeps
its own time. The inner map steps once per month, and the outer system steps once per epoch, so the horizon of
`simulate` counts epochs.

The [gradient interaction][gradientinteraction] of the gallery is something else. It moves the states of its target
down the gradient of a potential in the time of the system itself, through rate laws. `GradientDescentSolver` instead
follows the gradient of a loss over whole runs of the inner system, which JAX computes by automatic differentiation.

## The inner system

The inner system is an ordinary system, a discrete map or ordinary differential equations written as symbolic laws. It
runs and is analysed alone, before or after training, and the trained system of a frame is the nested system with the
recorded values set through `set_params`, such as `retention.set_params(cohort__a=0.8)`. A system with noise, jumps,
or laws given as Python callables cannot be differentiated, and `prepare` reports it with the code
`learning-not-differentiable`. The inner system always compiles with `JaxBackend`, so `simulate` ignores a backend
passed to it.

Local learning rules, such as those of Hebb and Oja, change a weight from its own activity. They are update or rate
laws on weight states, as in the [Hopfield network][hopfield], and need no training.

## Training data

The training data are variables over the dimensions `sample`, or `episode`, and `step`, and also `member` for a group.
A variable named `<nested system>.<path>`, such as `retention.cohort.observed`, gives the constant at that path its
value at every step, before the laws of the step run, as drive data set a constant. The loss reads the states that the
step gives, and every sequence starts from the start values of the inner system. The coordinate `step` gives the inner
times of an ODE system, `1, 2, ...` by default. A system class that trains can supply its own data when `prepare` gets
none, as the [Elman network][elman-network] of the gallery does.

A variable named `solver/loss` weights the steps of the loss, and a weight of 0 masks a step out. Here the records of
the last five months are lost and read 0, and the weights leave those months out of the loss.

```python continuation fixture:extra_learning
gaps = kept.copy()
gaps[5:] = 0.0
weights = np.ones((1, 10))
weights[0, 5:] = 0.0
fits = []
for masked in (False, True):
    variables = {'retention.cohort.observed': (('sample', 'step'), gaps[np.newaxis])}
    if masked:
        variables['solver/loss'] = (('sample', 'step'), weights)
    run = fitting.prepare(xr.Dataset(variables)).simulate(horizon=300)
    fits.append(round(float(run.get_values('retention/cohort.a')[-1]), 3))
fits
```

Without the weights the zeros pull the retention down to 0.749. With them the five good months alone give 0.8 again. A
variable named `solver/<metric label>` weights the steps of a metric in the same way.

## Loss and metrics

`loss` and `metrics` are `Observable`s over the symbols of the inner system. The loss of a batch is the weighted mean
of the observable over its sequences and steps. The trajectory records the trained constants under their inner paths,
such as `retention/cohort.a`, the mean batch loss of every epoch as `solver/loss`, and every metric over the whole
dataset as `solver/<metric label>`. Here a metric tracks the absolute error alongside the squared error that training
minimises.

```python continuation fixture:extra_learning
def absolute_error(s):
    return abs(s.cohort.x - s.cohort.observed)


fitting.set_params(solver=solver.set_params(metrics=[Observable('absolute', absolute_error)]))
run = fitting.prepare(data).simulate(horizon=300)
absolute = run.get_values('solver/absolute')
round(float(absolute[0]), 3), bool(absolute[-1] < 1e-7)
```

The mean absolute error falls from 0.257 in the first epoch to below `1e-7` in the last. The same observables given to
`simulate` of the trained system record the loss in a forward run.

## The optimizer

`optimizer` is one of `'sgd'`, `'momentum'`, `'rmsprop'`, and `'adam'`, the default, which Optax runs. Its own params go
in `optimizer_params`, such as `learning_rate`, `momentum`, `beta1`, `beta2`, and the decay of `'rmsprop'`. They are
constants of the learning problem under the name `solver`, such as `solver.learning_rate`, so drive data of `simulate`
change them at the next frame. Here the learning rate drops to 0 at epoch 20, which freezes the retention.

```python continuation fixture:extra_learning
frozen = fitting.prepare(data).simulate(horizon=300, data={'solver.learning_rate': ([20.0], [0.0])})
retention_rate = frozen.get_values('retention/cohort.a')
round(float(retention_rate[20]), 3), round(float(retention_rate[-1]), 3)
```

The retention stops at 0.76 from epoch 20 to the end, short of the 0.8 that full training reaches.

`batch_size` sets the number of sequences in a batch. The batches are shuffled by the random stream of the run, so
`random_state` repeats a run. `truncation` cuts backpropagation through time after that many inner steps, and `None`,
the default, follows the gradient through the whole run. A truncation of 1 holds the previous inner states as constant
inputs, as the original training of Elman does. `precision` is `'float64'` by default, so the gradients agree with the
runs of the inner system.

The functions `heaviside`, `sign`, `floor`, and `ceil` have a zero gradient almost everywhere. A loss that reads a
constant only through them does not train it, and no error says so.

The [Elman network][elman-network] of the gallery trains a simple recurrent network on the temporal XOR stream. Its
visual draws the loss and the metrics as the first view, and the trained matrices as heat maps through `MatrixVisual`,
chosen by `('matrix', {})`.

Constants shaped as matrices or tensors train like any other constant, as
[Shaped constants](groups_of_many_elements.md#shaped-constants) shows.

## Errors

The solver checks its params when the system is prepared. An optimizer other than the four above raises a
`ValidationError`.

```python continuation fixture:extra_learning
from skcomplex.errors import ValidationError

try:
    System('fitting', components=[retention], solver=solver.set_params(optimizer='lbfgs')).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the optimizer `'lbfgs'` is not supported and lists the four that are. The fix is one of them,
such as `optimizer='adam'`, the default.

[elman-network]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/neural_networks/plot_elman_network.py
[gradientinteraction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#gradientinteraction
[hopfield]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/neural_networks/plot_hopfield.py
