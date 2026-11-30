"""Define the declared states and parameters of a component."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from dataclasses import dataclass

from sage.all__sagemath_symbolics import RR

from ._entry import Entry
from ._matrix_group import MatrixGroup
from ._power_series import PowerSeries
from ._role_binding import RoleBinding

type _Declaration = _State | _Parameter | RoleBinding


@dataclass(frozen=True)
class _Parameter:
    """A parameter of an element or an interaction.

    It is given in the annotation of an argument of the constructor, and the default of the argument is the default of
    the parameter. A parameter per entry of a variadic role holds one value per entry of the role. An adaptive parameter
    is a state that laws may change, such as a policy rate set by a central bank.

    It appears in every model with parameters, such as the rate of infection of an epidemic, the rate constant of a
    reaction, and the coupling strength of oscillators, which calibration and sweeps change.

    Args:
        domain:
            The Sage set of the values of the parameter, such as `RR` or `RealSet.open(0, oo)`.

        vector:
            Whether the parameter has one component per dimension of the enclosing space.

        per:
            The name of a variadic role whose entries the parameter holds one value for, or `None`.

        adaptive:
            Whether laws may change the parameter.

        bounds:
            The lower and upper bound of an adaptive parameter that is a control input, or `None` for none.

        shape:
            The names of the roles whose group sizes give the shape of the parameter, such as `('target', 'source')`
            for a matrix with one row per member of the target and one column per member of the source, or `None` for
            a scalar. A role repeated k times gives a tensor of order k.

        n_dim:
            The number of components of a vector parameter, or of rows of a tensor parameter, such as `2` for the value
            `[1.0, 2.0]`, or `None` for the number of dimensions of the enclosing space.

        tensor:
            The symmetry of a rank-2 tensor parameter, `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`, or
            `None` for a parameter that is no tensor. Laws read it as a Sage matrix.
    """

    domain: object = RR
    vector: bool = False
    per: str | None = None
    adaptive: bool = False
    bounds: tuple[float, float] | None = None
    shape: tuple[str, ...] | None = None
    n_dim: int | None = None
    tensor: str | None = None


@dataclass(frozen=True)
class _State:
    """A state of an element, its domain, order, and lags.

    It is given in the annotation of an argument of the constructor of an element, and the default of the argument is
    the initial value of the state. A state of order `k` has its `k`th time derivative given by its rate laws, such as a
    position of order 2 moved by a force. A state with `m` lags keeps its past values for difference equations.

    It appears in every model with states, such as the number of infected people, which lies in `[0, oo)`, the phase of
    an oscillator, which wraps around a circle, and the position of a planet, a state of order 2.

    Args:
        domain:
            The Sage set of the values of the state, such as `RR`, `ZZ`, `RealSet.closed_open(0, oo)`, or
            `FiniteEnumeratedSet(['S', 'I', 'R'])`, a `Subshift` for the configurations a state of a lattice may
            take, or `None` for a structure rewritten as a whole, such as a word,
            whose element checks it. A state of an agent with the domain `None` or `object` holds any hashable value,
            such as a tuple, a string, or a frozen set.

        vector:
            Whether the state has one component per dimension of the enclosing space.

        order:
            The order of the highest time derivative that laws give, an integer of at least 1, or a real number in
            `(0, 1)` for the Caputo derivative of a fractional order.

        lags:
            The number of past values the state keeps for difference equations, 0 for none.

        initial:
            The initial values of the derivatives of orders 1 to `order - 1`, or of the past values at steps -1 to
            `-lags`.

        period:
            The period that values of the state wrap around, such as `2 * pi` for an angle, or `None` for none.

        quantity:
            The conserved quantity the state holds, such as `'money'`, or `None`. Only transfers change a tagged state.

        history:
            The values of the state before the start, which delayed laws read, a number or a function of time, or
            `None` to keep the initial value before the start.

        reference:
            The path of the agent group, relative to the element's system, a member of which the state names by its
            id, or `None`. A negative value names no member, nor does any value in a system without that group. The
            initial values of the group give the position of the member among the initial members of the referenced
            group, which the agent stepper turns into its id, and rules read the member with
            `agent.get_referenced(state)`.

        role:
            What the state means in space or in a snapshot of agents or particles, `'position'` for a coordinate or a
            vector of coordinates in space, `'site'` for a vector of coordinates that places a member without making it
            a particle, `'direction'` for the angle a member points along, `'phase'` for the angle of a
            cycle a member goes through, `'velocity'` for one component of a velocity or a vector of them, or `None` for
            any other state. A group is a particle group when a state has the role `'position'`, and the first
            derivative of that state is its velocity. Analyses read positions, directions, phases, and velocities from
            these roles alone, so a state named `phase` is no phase unless it says so. A vector state with the role
            `'position'` or `'site'` is the place of its element in a continuous space, on which the boundary of the
            space acts and from which neighbourhoods measure distances, and only `'position'` makes a particle group.

        tensor:
            The symmetry of a rank-2 tensor state, `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`, which
            means symmetric and traceless, or `None` for a state that is no tensor. The state stores its independent
            components, and laws read it as a Sage matrix whose dependent entries are written in terms of them.

        algebraic:
            Whether no law integrates the state and the equations of the system determine its value at every time. The
            initial value of an algebraic state is the starting guess of a nonlinear solve.

        group:
            The matrix group whose elements the state takes, which it stores as the `2 n^2` real components of every
            matrix, or `None` for a state that is no matrix. Laws read it as a vector of the components, and only a
            drive changes it on a lattice or a network.

        n_dim:
            The number of components of a vector state, or of rows of a tensor state, such as `3` for the value
            `[1.0, 0.0, 0.0]`, or `None` for the number of dimensions of the enclosing space.
    """

    domain: object = RR
    vector: bool = False
    order: float = 1
    lags: int = 0
    initial: Sequence[object] = ()
    period: float | None = None
    quantity: str | None = None
    history: object = None
    reference: str | None = None
    role: str | None = None
    tensor: str | None = None
    algebraic: bool = False
    group: MatrixGroup | None = None
    n_dim: int | None = None

    def _get_domain_tag(self) -> str | None:
        """Return the domain tag of the state.

        It returns `None` for a structure rewritten as a whole, such as a word.
        """
        if self.group is not None:
            return 'matrix group'
        if self.vector or self.tensor is not None:
            return 'vector'
        if isinstance(self.domain, PowerSeries):
            return 'power series'
        if self.domain is None or self.domain is object:
            return None
        return str(Entry._get_domain_kind(self.domain))


@dataclass(frozen=True)
class _DeclaredVariable:
    """A state, parameter, or role that a component takes as data.

    It holds the initial value of the variable, or the label a role binds.

    Args:
        value:
            The initial value of the variable, as the default of an annotated argument gives it.

        spec:
            The spec of the variable, as the annotation of an annotated argument gives it.
    """

    value: object
    spec: _State | _Parameter | RoleBinding
