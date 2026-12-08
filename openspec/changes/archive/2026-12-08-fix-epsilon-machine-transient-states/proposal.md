## Why

Issue #119: `epsilon_machine` over-splits the even process, and its number of states grows with `max_length`. The even
process has 2 causal states and `C_mu = H(1/3) ≈ 0.918` bits. The issue's reproduction (0.9.0):

```python
import numpy as np
from skcomplex.core.analysis import epsilon_machine
from skcomplex.core.engine.runtime import simulate
from skcomplex.systems.mathematics.stochastic_processes import HiddenMarkovSourceSystem
even = HiddenMarkovSourceSystem(((0.5,0.5,0.0),(0.0,0.0,1.0),(0.5,0.5,0.0)), ((0.0,1.0),(1.0,0.0),(1.0,0.0)))
y = np.ravel(simulate(even, until=50000, dt=1, random_state=1894).get_values('source.symbol')).astype(int)
[(L, len(epsilon_machine(y, max_length=L).histories), round(epsilon_machine(y, max_length=L).statistical_complexity, 3))
 for L in (2,3,4,5,6)]
# [(2,3,1.458),(3,4,1.918),(4,5,2.188),(5,6,2.418),(6,7,2.555)]
```

The all-zeros history, which never fixes the parity, is kept as its own state, and determinisation multiplies the
splits. Expected: 2 states and `C_mu ≈ 0.918` once `max_length >= 2`. The issue suggests merging transient or
synchronising histories, or a CSSR-style test.

It still reproduces on the current code. `simulate` moved to the method of a prepared system with the refactor
`simplify-user-specs`, and the matrices are keywords, so the same run is the following, which gives the table below.

```python
even = HiddenMarkovSourceSystem(transition=..., emission=..., random_state=1894)
y = np.ravel(even.prepare().simulate(until=50000).get_values('source.symbol')).astype(int)
```


| `max_length` | states | `C_mu` (bits) | entropy rate (bits) |
|---|---|---|---|
| 2 | 3 | 1.458 | 0.792 |
| 3 | 4 | 1.917 | 0.768 |
| 4 | 5 | 2.187 | 0.729 |
| 5 | 6 | 2.418 | 0.718 |
| 6 | 7 | 2.554 | 0.698 |

At `max_length=3` the states are `{000}`, `{100}`, `{001, 011, 111}`, and `{010, 110}`. The history `000` mixes both
parities, so its law of the next symbol is its own, and since `100` reaches `000` on a 0 while `001` reaches the odd
state `010`, determinisation splits `100` from the other even histories. Each longer history adds one more such split.
The entropy rate, 2/3 bit for the even process, is off too.

A prototype of the fix below gives 2 states, `C_mu` 0.918 (0.919 at length 2), and entropy rate 0.667 for every length
from 2 to 6, and keeps the golden mean process (2 states, 0.918), the fair coin (1 state), and the period-three
sequence (3 states, 1.585) unchanged.

## What Changes

- `epsilon_machine` tests every history of the longest length for synchronization: the history fixes its causal state
  when every one-symbol-older extension of it shares the law of the next symbol of its state. A state made only of
  histories that do not synchronize, such as `0^L` of the even process, is transient and is dropped.
- A transition from a history that leads to a non-synchronizing history follows the longer word, the history with the
  new symbol appended, whose law is tested against the kept states, so `100` on a 0 reaches the odd state.
- The visits of the states, `stationary`, become the stationary law of the reconstructed machine instead of the
  pooled counts of the histories, which drop the mass of the dropped histories. `statistical_complexity` and
  `entropy_rate` follow from it.
- A series in which no history synchronizes keeps the machine of the current method.
- Results change for non-synchronizing processes such as the even process, which is the fix. Synchronizing processes
  keep their states, and their `stationary` agrees with the counts within sampling error.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `complexity-measures`: the ε-machine requirement drops non-synchronizing histories and adds the even process.

## Impact

- Code: `src/skcomplex/core/analysis/_computational_mechanics.py` (`epsilon_machine`, `_determinize`, `_successors`,
  `_transitions`, a new synchronization test, the stationary law). The histories are counted up to `max_length + 1`, so
  the check of the longest history becomes `max_length + 1 < len(series)`.
- Tests: `tests/core/analysis/test_computational_mechanics.py`.
- Docs: the epsilon-machine paragraph of `docs/overview/user_guide/analyse.md` and the docstring of `epsilon_machine`.
  The gallery example `docs/examples/mathematics/stochastic_processes/plot_markov_source.py` keeps its two states.
- No new dependencies.
