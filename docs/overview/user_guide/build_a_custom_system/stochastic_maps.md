# Stochastic maps

This page writes discrete-time stochastic processes, such as a random walk or a Markov chain, with update laws that
draw random numbers. An update law gives the next value of a state from the values of the current step. The draws come
from the random generator of the run, so two runs with the same `random_state` give the same
[trajectory](../glossary.md#trajectory).

## Random draws

This section puts random draws inside update laws and runs a group of random walkers. A draw is a symbolic random
value that enters a law like any other expression. `draw(name, distribution, **parameters)` builds one from a
distribution of `scipy.stats` by its name and its parameters, such as `draw('step', 'norm', loc=0, scale=1)`,
`draw('u', 'uniform', loc=0, scale=2)`, or `draw('flip', 'bernoulli', p=0.3)`, or from `'categorical'` with
`weights`.

Here each walker of a persistent random walk keeps its direction with probability `q` and turns back otherwise, with a
small normal jitter on every step. The interaction `Persistence` sets two
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) instances with an `update`, one for the direction `d` and one for the position `x`,
and an [`Element`](../core_components/elements.md#element) with `n_members=500` holds 500 walkers.

```python
import numpy as np
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, where
from skcomplex.systems import System
from skcomplex.types import Role


class Persistence(Interaction):
    def __init__(self, label, *, target: Role, q=0.8):
        super().__init__(label)
        self.target = target
        self.q = q

    def _prepare(self, s):
        super()._prepare(s)
        d, x = s.target.d, s.target.x
        turn = where(draw('turn', 'bernoulli', p=1 - s.q) > 0, -d, d)
        self.laws_ = [
            DynamicLaw(target=d, update=turn),
            DynamicLaw(target=x, update=x + turn + draw('jitter', 'norm', loc=0, scale=0.1)),
        ]


walkers = Element('walkers', values={'d': 1.0, 'x': 0.0}, n_members=500)
system = System(elements=[walkers], interactions=[Persistence('persistence', target='walkers')], random_state=0)
final = system.prepare().simulate(horizon=np.arange(201.0)).get_values('walkers.x')[-1]
round(float(final.var() / 200), 1)
```

After 200 steps the variance of the positions grows by 3.9 per step. A persistent walk whose steps keep their sign
with correlation `r = 2q - 1 = 0.6` spreads at `(1 + r) / (1 - r) = 4` per step for long times, and the sample of 500
walkers comes close to it.

The draws follow these rules.

- A draw takes a fresh value at every step, and every member of a group draws its own value.
- The arguments of a draw can be expressions of states and parameters, and they take the values from before the step.
- Every draw carries a name. Every use of the same name in one interaction reads the same value within a step, and
  draws with different names are independent.
- Two uses of one name with different distributions or arguments fail to compile.
- Within a step, the draws are taken by element path, then draw name, then member index. So the trajectory does not
  depend on the order of the laws.
- The NumPy and Numba [backends](../glossary.md#backend) give equal trajectories for uniform, Bernoulli, and
  categorical draws.

Only update laws and renewal laws take draws. A draw in a rate, noise, jump, constraint, or event law raises
`IncompatibleLawsError`, because noise laws and jump laws give randomness in continuous time. Draws are not states, so
the trajectory does not record them. A system that wants to keep a draw assigns it to a state.

## Markov chains and hidden Markov sources

This section steps a state over a finite alphabet with a transition matrix, and emits an observed symbol from a hidden
state. A Markov chain draws its next value from a row of probabilities that its current value selects. In a hidden
Markov source, the observer sees only a symbol drawn from a row that the hidden value selects. Both are update laws
of a categorical draw, whose weights `where` picks from the row of the current value.

Here the weather, `0` for calm and `1` for a storm, stays calm with probability 0.9 and turns calm again from a storm
with probability 0.4. Calm weather emits the symbol `0` more often, and a storm emits `1` more often.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, where
from skcomplex.systems import System
from skcomplex.types import Role


def draw_row(name, matrix, value):
    rows = range(len(matrix))
    weights = [sum(where(value == row, matrix[row][column], 0) for row in rows) for column in range(len(matrix[0]))]
    return draw(name, 'categorical', weights=weights)


class Weather(Interaction):
    _draws = True

    def __init__(self, label, *, target: Role, stay=0.9):
        super().__init__(label)
        self.target = target
        self.stay = stay

    def _prepare(self, s):
        super()._prepare(s)
        hidden = draw_row('hidden', [[s.stay, 1 - s.stay], [0.4, 0.6]], s.target.hidden)
        symbol = draw_row('symbol', [[0.7, 0.3], [0.2, 0.8]], hidden)
        self.laws_ = [
            DynamicLaw(target=s.target.hidden, update=hidden),
            DynamicLaw(target=s.target.symbol, update=symbol),
        ]


source = Element('source', values={'hidden': 0, 'symbol': 0})
system = System(elements=[source], interactions=[Weather('weather', target='source')], random_state=0).prepare()
trajectory = system.simulate(horizon=np.arange(10001.0))
round(float((trajectory.get_values('source.hidden') == 0).mean()), 1)
```

The weather is calm in a share of 0.8 of the 10000 steps. This is the stationary share of the chain,
`0.4 / (0.1 + 0.4)`.

The two laws follow these rules.

- The target of the chain is a state over the integers from 0 to `n - 1`. Its current value selects the row of the
  transition matrix that the next value is drawn from.
- The symbol is drawn from the row of the emission matrix that the new hidden value selects, so the two sequences
  align frame by frame.
- Both are update laws, so they combine with other update laws.
- Matrix entries are numbers or expressions of parameters, such as `s.stay`.

## Stochastic maps of the gallery

This section points to the scripts of the gallery that are stochastic maps, so you can start from one of them. The
tags of a system say whether it draws random numbers. An interaction class declares its draws with the class attribute
`_draws = True`, as `Weather` above does.

```python continuation
system.get_tags().system_tags.randomness
```

The tag `randomness` reads `'stochastic'`. These scripts build systems with the same tag.

- Processes: the [persistent random walk][persistent-random-walk], the [Markov source][markov-source], the [hidden
  Markov source][hidden-markov-source], and the [random walk with memory][random-walk-with-memory].
- Fractals: the [chaos game][chaos-game].
- Biology: the [probabilistic Boolean network][probabilistic-boolean-network] of genes and the [intrinsic
  instability][intrinsic-instability] of a population.
- Neural networks: the [diluted Hopfield network][diluted-hopfield].

[chaos-game]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/fractals/plot_chaos_game.py
[diluted-hopfield]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/neural_networks/plot_diluted_hopfield.py
[hidden-markov-source]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/stochastic_processes/plot_hidden_markov_source.py
[intrinsic-instability]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_intrinsic_instability.py
[markov-source]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/stochastic_processes/plot_markov_source.py
[persistent-random-walk]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/stochastic_processes/plot_persistent_random_walk.py
[probabilistic-boolean-network]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_probabilistic_boolean_network.py
[random-walk-with-memory]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/stochastic_processes/plot_random_walk_with_memory.py
