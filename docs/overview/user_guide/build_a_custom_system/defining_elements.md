# Defining elements

A deer population is a subclass of [`Element`](../core_components/elements.md#element) with one nonnegative value
`n`. Births are a subclass of [`Interaction`](../core_components/interactions.md#interaction) that makes the deer grow
at the rate $r n$ through a [`DynamicLaw`](../core_components/laws.md#dynamiclaw).

```python
import numpy as np

from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.all__sagemath_symbolics import RealSet
from sklearn.base import clone

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Species(Element):
    def __init__(self, label, *, n: Annotated[float, RealSet.closed_open(0, oo)] = 10.0):
        super().__init__(label)
        self.n = n


class Birth(Interaction):
    def __init__(self, label, *, target: Role, rate: Annotated[float, RealSet.closed_open(0, oo)] = 0.5):
        super().__init__(label)
        self.target = target
        self.rate = rate

    def _prepare(self, s):
        super()._prepare(s)
        n = s.get_value(f'{self.target}.n')
        self.laws_ = [DynamicLaw(target=n.diff(s.get_value('time')), rate=s.get_value('rate') * n)]


deer = Species('deer', n=40.0)
birth = Birth('birth', target='deer', rate=0.2)
deer.n, clone(birth).rate
```

The deer start at 40.0, and the clone of the births keeps the rate 0.2. Elements, interactions, and systems all derive
from `BaseComponent`, which is a scikit-learn estimator, so `get_params`, `set_params`, `clone`, and `repr` work on
each of them. The constructor takes the label first and every other argument by keyword, and it stores each argument
unchanged under its own name. An argument typed `Role` is a role, and it has no default unless the element it names is
fixed. `_prepare(s)` calls the method of its parent first and then sets `laws_`.

The type hint or the start value gives the kind of a value. A `float` is real, an `int` an integer, a `bool` a boolean,
and a `str` a category. `Annotated` adds the allowed values where they matter, as a Sage set such as
`RealSet.closed_open(0, oo)` or a Python set of labels. Preparing a system with a value outside its allowed values
raises an error that names it.

```python continuation
from skcomplex.errors import ValidationError

herd = System(components=[deer, birth]).prepare()
try:
    System(components=[deer, Birth('birth', target='deer', rate=-1.0)]).prepare()
except ValidationError as error:
    message = str(error)
herd.states_, herd.constants_, message
```

The count `deer.n` is the state, since the births change it, and the rate `birth.rate` is a constant. A negative rate
raises "birth.rate = -1.0 is not in its domain [0, +oo)." Constants stay symbols, so data passed to `simulate` can
change them during a run without compiling again.

## Other constructor arguments

A class can take arguments that are neither values nor roles, such as a switch between two sets of laws, a radius, or
a layer. Each is a keyword-only argument with a default, stored unchanged like every other argument. Here a switch
turns the births into random events, the jumps of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw).

```python continuation
from skcomplex.components.laws import DynamicLaw


class SwitchedBirth(Birth):
    def __init__(self, label, *, target, rate=0.5, stochastic=False):
        super().__init__(label, target=target, rate=rate)
        self.stochastic = stochastic

    def _prepare(self, s):
        super()._prepare(s)
        if self.stochastic:
            n = s.get_value(f'{self.target}.n')
            self.laws_ = [DynamicLaw(jumps={'jump': {'frequency': s.get_value('rate') * n, 'change': {n: 1}}})]


clone(SwitchedBirth('birth', target='deer', stochastic=True))
```

The clone shows `SwitchedBirth(label='birth', stochastic=True, target='deer')`, so `get_params` sees the switch beside
the role. A subclass repeats the arguments of its base in its own `__init__`, so that `get_params` sees them all, and an
argument repeated without its annotation keeps the annotation of the base. With `stochastic=True` the laws change, and
so does the problem: the system becomes a jump process, which Gillespie's method solves.

## Values from data

Some elements cannot name their values in a signature, because the values come from data, such as the accounts of a
bank or the metabolites of a network. A plain `Element` takes them in one argument, `values`, which keeps them in the
order given. Here a savings account and a pension fund earn interest at the rate `rate` of an interaction that reads
them by name, such as `s.get_value('bank.pension')`.

```python continuation
class Interest(Interaction):
    def __init__(self, label, *, target: Role, names=('savings', 'pension'), rate=0.05):
        super().__init__(label)
        self.target = target
        self.names = names
        self.rate = rate

    def _prepare(self, s):
        super()._prepare(s)
        balances = [getattr(s.get_value(self.target), name) for name in self.names]
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('rate') * x) for x in balances]


data = {'savings': 1000.0, 'pension': 2000.0}
bank = System(
    components=[Element('accounts', states=data), Interest('interest', target='accounts')],
)
lower = clone(bank).set_params(interest__rate=0.03)
bank.get_params()['interest__rate'], lower.get_params()['interest__rate']
```

The system keeps the rate 0.05, and its clone takes the rate 0.03 under the nested name `interest__rate`.
`set_params(accounts__values=...)` changes the values in the same way. The system runs like any other.

```python continuation
round(float(bank.prepare().simulate(horizon=np.arange(11) * 0.1).get_values('accounts.pension')[-1]), 2)
```

The pension fund grows from 2000.0 to 2102.55 after one year, which is $2000 e^{0.05}$. An element given
`constants={'n_members': N}` holds one value per member as an array, and one given a `space` holds one per site of the space, as
[groups of many elements](groups_of_many_elements.md) and [fields](fields.md) show.

## Writing laws

After `prepare`, `equations_` gives one readable equation per state, summed over the laws that change it.

```python continuation
bank.equations_
```

The balances `accounts.savings` and `accounts.pension` each grow at `interest.rate` times themselves. A law takes the
values it changes and the expressions it reads, and an optional `label` by keyword. It has no constants of its own,
since it is the mathematics that an interaction states.

Each kind of law implies a kind of time. The rates of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) flow in
continuous time, its updates step in discrete time, and the objectives and constraints of a
[`StaticLaw`](../core_components/laws.md#staticlaw) alone are static. `prepare` infers the time from the kinds present
and raises an error that lists the kinds that do not combine.

A law of one value takes the value as its `target`. A law that updates several values together takes a tuple of them,
and a law that names its values elsewhere, such as the changes of a jump, changes the values it names.

An expression that only combines values, such as `leverage = s.get_value('bank.debt') / s.get_value('bank.equity')`, is
a Python variable inside the laws, not a value, and a function of the namespace shares it between laws. What a run
records or checks is a param of the system. `System(observables=[...])` records named quantities, and
`System(invariants={name: tolerance})` checks that the observables it names stay constant.

## Functions as laws

A law can be a Python function of the time and the current values, for laws that have no symbolic form. The values are
keyed by their dotted names. Here a cull removes one deer a year while the herd holds more than 50.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Cull(Interaction):
    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        name = f'{self.target}.n'
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.n').diff(s.get_value('time')),
                rate=lambda t, values: -1.0 if values[name] > 50 else 0.0,
            )
        ]


culled = System(components=[Element('deer', states={'n': 60.0}), Cull('cull', target='deer')])
round(float(culled.prepare().simulate(horizon=np.arange(21.0)).get_values('deer.n')[-1]))
```

The herd falls from 60 to 50 and stays there, since the cull stops at 50.

`Call` sets how a function is called. Here a cattle herd grows at a rate proportional to its size, and an event of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) sells half of it when it crosses 200 head upward. One herd
grazes at the top of the system and one inside a nested system `ranch`.

```python
import numpy as np

from skcomplex.types import Observable
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.types import Call
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System
from skcomplex.types import Role


class Ranching(Interaction):
    def __init__(self, label, *, target: Role, rate=0.5):
        super().__init__(label)
        self.target = target
        self.rate = rate

    def _prepare(self, s):
        super()._prepare(s)
        grow = Call(lambda t, values: values['rate'] * values['target.n'], relative=True)
        full = Call(lambda t, values: values['target.n'] - 200.0, relative=True)
        n = s.get_value(f'{self.target}.n')
        self.laws_ = [
            DynamicLaw(target=n.diff(s.get_value('time')), rate=grow),
            DynamicLaw(events={'sale': {'when': full, 'reset': {n: lambda t, values: 100.0}, 'direction': 1}}),
        ]


ranch = System(
    'ranch',
    components=[Element('south', states={'n': 100.0}), Ranching('ranching', target='south')],
)
farm = System(
    components=[Element('north', states={'n': 100.0}), Ranching('ranching', target='north'), ranch],
)
trajectory = farm.prepare().simulate(horizon=2)
north, south = trajectory.get_values('north.n'), trajectory.get_values('ranch/south.n')
len(trajectory.events), north[-1].round(1), south[-1].round(1)
```

Each herd reaches 200 head after $\ln 2 / 0.5 \approx 1.39$ years and is sold down to 100, so the run records two
sales. Both herds end at 135.9 head, so one class works at either place. A function runs in Python, so on the Numba
[backend](../glossary.md#backend) the laws of its kind fall back to Python with a `BackendWarning`. The table lists the
laws that take a function, and the form the function takes.

| Law | Argument | Function |
| --- | --- | --- |
| `DynamicLaw` | `rate`, `noise`, `update`, and `increment` | `f(t, values)` or `Call` |
| A jump of a `DynamicLaw` | `frequency`, and each value of `change` | `f(t, values)` or `Call` |
| A jump on a clock of waiting times | `waiting` | `f(random_state, size=, t=, **values)` |
| An event of a `DynamicLaw` | `when`, and each value of `reset` | `f(t, values)` or `Call(f, relative=True)` |
| `LatticeSpace` | `scheme_params['speed']` | `f(t, values)`, which gives the wave speed of the Rusanov flux |
| `reduction(expression, kind=function)` | `function` | `f(array)` of the values of the members |
| `Observable` | `function` | `f(t, values)` |

`Call(f, (s.get_value('cells.x'), s.get_value('k')))` calls `f(t, x, k)` once per member of a group. Its options change
that.

| Option | Effect |
| --- | --- |
| `relative=True` | Calls `f(t, values)` with names relative to the interaction, such as `rate` and `target.n` |
| `random=True` | Passes the random stream of the run as the keyword `random_state` |
| `vectorized=True` | Calls the function once per evaluation with one array per argument |
| `arguments=None` | Calls `f(t, values)` with the dotted names, and still takes `random` and `vectorized` |

With `relative=True` one interaction class works under any label and inside any system, as the herds `north` and
`ranch/south` show. A random function draws from `random_state`, so two runs with the same seed agree. Here a walker
adds a normal step to its position on every step of discrete time, which its `update` implies.

```python continuation
class Walk(Interaction):
    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x,
                update=Call(lambda t, x, random_state: x + random_state.normal(), (x,), random=True),
            )
        ]


def walk(seed):
    system = System(
        components=[Element('walker', states={'x': 0.0}), Walk('walk', target='walker')],
        random_state=seed,
    )
    return system.prepare().simulate(horizon=5).get_values('walker.x')


np.array_equal(walk(1), walk(1))
```

The two runs with the seed 1 are equal. A vectorized function takes the arrays of a whole group at once, and
`reduction` applies a function of an array to the values of the members. Here three herds of 100, 200, and 400 head,
given with `n_members=3`, either grow on their own or trade cattle until each holds the median size.

```python continuation
class Trading(Interaction):
    def __init__(self, label, *, target: Role, rate=0.5, even_out=False):
        super().__init__(label)
        self.target = target
        self.rate = rate
        self.even_out = even_out

    def _prepare(self, s):
        super()._prepare(s)
        n = s.get_value(f'{self.target}.n')
        if self.even_out:
            change = reduction(n, kind=np.median) - n
        else:
            change = Call(lambda t, n, rate: rate * n, (n, s.get_value('rate')), vectorized=True)
        self.laws_ = [DynamicLaw(target=n.diff(s.get_value('time')), rate=change)]


sizes = []
for even_out in (False, True):
    herds = Element('herds', states={'n': [100.0, 200.0, 400.0]}, constants={'n_members': 3})
    system = System(components=[herds, Trading('trading', target='herds', even_out=even_out)])
    sizes.append(system.prepare().simulate(horizon=1).get_values('herds.n')[-1].round(1).tolist())
sizes
```

Growing on their own, the herds hold 164.9, 329.7, and 659.5 head after a year, each $e^{0.5}$ times its start. Trading
toward the median of 200, they hold 163.2, 200.0, and 273.6. The change of a jump can be a function too. Here every
division doubles a colony of cells.

```python continuation
class Division(Interaction):
    def __init__(self, label, *, target: Role, rate=0.5):
        super().__init__(label)
        self.target = target
        self.rate = rate

    def _prepare(self, s):
        super()._prepare(s)
        doubled = Call(lambda t, values: values['target.n'], relative=True)
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'division': {'frequency': s.get_value('rate'), 'change': {s.get_value(f'{self.target}.n'): doubled}}
                }
            )
        ]


colony = System(
    components=[Element('colony', states={'n': 1.0}), Division('division', target='colony')],
    random_state=0,
)
cells = colony.prepare().simulate(horizon=10).get_values('colony.n')[-1]
float(np.log2(cells)).is_integer()
```

The final count is a power of 2, so every change was a doubling. An observable can be a function of the time and the
values too, and the run records it at every frame. The function lives at module level, because the run pickles it.
Here it gives the births per year of the herd `north`.

```python continuation
def births(t, values):
    return values['ranching.rate'] * values['north.n']


observables = [Observable('births', function=births)]
pasture = System(components=[Element('north', states={'n': 100.0}), Ranching('ranching', target='north')])
observed = pasture.set_params(observables=observables).prepare().simulate(horizon=np.arange(3) * 0.5)
observed.get_values('births').round(1).tolist()
```

The herd has 50.0, 64.2, and 82.4 births a year at the times 0, 0.5, and 1, half its size at each time.

Some laws need symbols by nature, and each says so when given a function. The `constraint` of a
[`StaticLaw`](../core_components/laws.md#staticlaw) is solved symbolically, so a function goes in the `rate` of the
highest derivative instead. The Hamiltonian and the collapse operators of a [quantum system](quantum_systems.md) are
built from symbols. A conservation law `DynamicLaw(target=s.get_value('gas.u', order=1), rate=-divergence(flux))` on a
finite-volume field differentiates its flux for the wave speeds and the Godunov flux, so a function goes in the `speed`
of the `scheme_params` of the lattice instead. Crossings and the changes of jumps read no delays. The reset of a
renewal, a jump on a clock of waiting times, stays symbolic, because it shares its draws with the waiting time.

## Symbolic expressions

A law written as a Sage expression can be inspected, differentiated, and solved. Here crowding slows the growth of a
herd below a capacity and shrinks it above, with a condition that picks the branch.

```python
from typing import Annotated

from sage.all__sagemath_symbolics import exp, oo, sqrt
from sage.all__sagemath_symbolics import RealSet

from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.types import Role


class Crowding(Interaction):
    def __init__(self, label, *, target: Role, capacity: Annotated[float, RealSet.open(0, oo)] = 100.0):
        super().__init__(label)
        self.target = target
        self.capacity = capacity

    def _prepare(self, s):
        super()._prepare(s)
        n = s.get_value(f'{self.target}.n')
        crowded = where(
            n > s.get_value('capacity'), -sqrt(n - s.get_value('capacity')), 0.1 * n * exp(-n / s.get_value('capacity'))
        )
        self.laws_ = [DynamicLaw(target=n.diff(s.get_value('time')), rate=crowded)]


Crowding('crowding', target='deer')
```

The interaction builds with the default capacity 100.0, and its representation lists only the label and the role.
The symbols in `s` are Sage symbols that carry the allowed values of what they stand for, vector values are Sage
vectors, and mathematical functions come from Sage. Sage has no piecewise expression on conditions and no symbolic
remainder, so `skcomplex.components.laws.utils` adds `where`, `either`, `both`, and `mod`, which every backend
compiles, LAMMPS included.

Systems written with SymPy move to Sage as the table shows. A SymPy expression in a law raises a `ValidationError`,
and `expression._sage_()` converts one that is already built.

| SymPy | Sage and `skcomplex` |
| --- | --- |
| `sympy.sqrt`, `sympy.exp`, `sympy.sin`, and other functions | `sqrt`, `exp`, `sin`, and others from `sage.all__sagemath_symbolics` |
| `sympy.Symbol('x', positive=True)` | `var('x', domain='positive')` from `sage.all__sagemath_symbolics` |
| `sympy.Matrix([...])` and `a.dot(b)` | `vector([...])` from `sage.all__sagemath_symbolics` and `a.dot_product(b)` |
| `sympy.Piecewise((a, condition), (b, True))` | `where(condition, a, b)` |
| `condition1 \| condition2` and `condition1 & condition2` | `either(condition1, condition2)` and `both(condition1, condition2)` |
| `sympy.Mod(x, m)` | `mod(x, m)` |
| `sympy.diff(f, x)` and `f.subs(x, y)` | `f.diff(x)` and `f.subs({x: y})` |
| `sympy.Eq(a, b)`, `.lhs`, and `.rhs` | `a == b`, `.lhs()`, and `.rhs()` |

## Value domains

Besides real, nonnegative, and integer numbers, a value can take the labels of a finite set, written as its allowed
values in `Annotated`, or angles, written with [`Period`](../core_components/elements.md#period).

```python
from typing import Annotated

from sage.all__sagemath_symbolics import pi

from skcomplex.systems import Element
from skcomplex.types import Period

HEALTH = {'susceptible', 'infected', 'recovered'}


class Person(Element):
    def __init__(self, label, *, health: Annotated[str, HEALTH] = 'susceptible'):
        super().__init__(label)
        self.health = health


class Rotor(Element):
    def __init__(self, label, *, theta: Annotated[float, Period(2 * pi)] = 0.0):
        super().__init__(label)
        self.theta = theta


Person('ada').health, Rotor('rotor').theta
```

The person starts as `'susceptible'` and the rotor at the angle 0.0. Numbers are stored as floats, labels as their
index, and angles are wrapped into one turn after every step. Trajectories return labels, so
`trajectory.get_values('ada.health')` gives the names of the health states over time.

## Complex values

A value given as a complex number is complex, such as the amplitude of an oscillation. Here the amplitude $z$ turns
around the unit circle at the angular frequency 2, as $z' = 2 i z$ says.

```python
import numpy as np
from sage.all__sagemath_symbolics import I

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Rotation(Interaction):
    def __init__(self, label, *, target: Role, omega=2.0):
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, s):
        super()._prepare(s)
        z = s.get_value(f'{self.target}.z')
        self.laws_ = [DynamicLaw(target=z.diff(s.get_value('time')), rate=I * s.get_value('omega') * z)]


phase = System(
    components=[Element('osc', states={'z': 1.0 + 0j}), Rotation('rotation', target='osc')],
)
z = phase.prepare().simulate(horizon=np.arange(21) * 0.5).get_values('osc.z')
z.dtype == np.complex128, bool(np.allclose(np.abs(z), 1.0, atol=1e-4))
```

The trajectory is a complex array, and the modulus stays 1 to within `1e-4` over the run. The laws of a complex value
use the imaginary unit `I`, arithmetic, the elementary functions over the complex plane, and `real_part`,
`imag_part`, `conjugate`, `abs`, and `arg`.

The compiler writes every complex law as the laws of its real and imaginary parts, so every solver and backend runs it
as a real system. A real value takes only real numbers, so `abs(z)` or `real_part(z)` turns a complex value into one,
and a condition compares the modulus or the real part, since complex numbers have no order. Trajectories return
complex arrays, whose `.real`, `.imag`, `np.abs`, and `np.angle` are the real arrays that the analyses take. Agent
values stay real, and the LAMMPS solver raises an error that names a complex value.

## Equations of any order

An equation of motion can be written as it reads, with second or higher derivatives. A cart of mass $m$ on a spring
that stiffens as it stretches follows $m x'' = -k x - b x^3$. The equation is the `constraint` of a
[`StaticLaw`](../core_components/laws.md#staticlaw) on the second derivative `s.get_value('ball.x', order=2)`.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Spring(Interaction):
    def __init__(self, label, *, target: Role, k=4.0, b=1.0):
        super().__init__(label)
        self.target = target
        self.k = k
        self.b = b

    def _prepare(self, s):
        super()._prepare(s)
        x, m = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.m')
        self.laws_ = [
            StaticLaw(constraint=m * x.diff(s.get_value('time'), 2) == -s.get_value('k') * x - s.get_value('b') * x**3)
        ]


cart = Element('cart', states={'x': 0.5, "x'": 0.5}, constants={'m': 2.0})
spring = System(components=[cart, Spring('spring', target='cart')]).prepare()
spring.states_, spring.constants_
```

The states are the position `cart.x` and the velocity `cart.x'`, and the constants are `cart.m`, `spring.k`, and
`spring.b`. A derivative is named with primes, such as `"x'"` and `"x''"`, in the values, in start data, and in
trajectories. Its start value defaults to zero, so `"x'": 0.5` starts the cart moving. The compiler reads the order of
every state from the laws and reduces the equation to first order for the solvers.

```python continuation
spring.equations_
```

The position changes at the velocity `cart.x'`, and the velocity at `-(spring.b*cart.x^3 + spring.k*cart.x)/cart.m`.

Rates and noises on the same derivative add up, so separate interactions supply separate forces, voltages, or growth
terms. A spring `DynamicLaw(target=s.get_value('ball.x', order=2), rate=-k * x / m)` and a damper
`DynamicLaw(target=s.get_value('ball.x', order=2), rate=-c * s.get_value('ball.x', order=1) / m)` superpose. A law reads
a lower derivative as `s.get_value('ball.x', order=1)`. The `constraint` of a `StaticLaw` may contain the highest
derivative linearly, and the compiler solves all equations of a system jointly for those derivatives, which couples, for
example, the two angles of a double pendulum. Any order works the same way, such as the chaotic jerk equation of Sprott,
$x''' = -A x'' - x' + |x| - 1$, with the third derivative `s.get_value('ball.x', order=3)`.

Difference equations read past values as `s.get_value('ball.x', lag=j)`, the value `j` steps before the current one, and
an `update` gives the next value. Past values are named with an index, such as `'x[-1]'`. So the Fibonacci recurrence
$x_{n+1} = x_n + x_{n-1}$ starts from `states={'x': 1, 'x[-1]': 0}`.

```python continuation
from skcomplex.components.laws import DynamicLaw

fibonacci = Interaction(
    'fibonacci',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('fib.x'), update=s.get_value('fib.x') + s.get_value('fib.x')(t=s.get_value('time') - 1)
        )
    ],
)
numbers = System(components=[Element('fib', states={'x': 1}, constants={'x[-1]': 0}), fibonacci]).prepare()
numbers.simulate(horizon=6).get_values('fib.x').tolist()
```

The recurrence gives 1, 1, 2, 3, 5, 8, and 13.

`symbolic(system)` of `skcomplex.analysis` returns these equations in the order they were written.
`symbolic(system, kind='solve', kind_params={'use_initial_state': True})` takes the start values of every derivative
and returns a solution only when one exists in closed form.
