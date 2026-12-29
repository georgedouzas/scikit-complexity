"""The Einstein field equations that the metric cosmologies share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression, matrix
from sage.structure.element import Matrix
from sage.symbolic.function import BuiltinFunction, SymbolicFunction
from sage.symbolic.operators import FDerivativeOperator
from sklearn.base import clone

from shared.physics.relativity import SpacetimeSpace
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import partial
from skcomplex.engine.solvers import ScipyODESolver
from skcomplex.errors import SpaceError, ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Role

COUPLING = 8 * math.pi


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


COORDINATES = ('t', 'r', 'theta', 'phi')


MAX_ORDER = 2


class EinsteinFieldEquationsInteraction(Interaction):
    """Einstein equations `G^mu_nu + Λ δ^mu_nu = κ T^mu_nu` of a metric ansatz.

    The equations are reduced to rate laws of the unknowns of the ansatz. The metric of the space is an ansatz: a
    symmetric matrix whose unknowns are symbolic functions of the coordinates, each named after a state of the target
    or a constant of the interaction, such as the scale factor `a(t)` of a homogeneous universe or the areal radius
    `R(t, r)` of the shells of a spherical dust ball. The interaction takes the mixed Einstein tensor
    `G^mu_nu = g^(mu lambda) G_(lambda nu)` the space derives, keeps one component `(mu, nu)` per state, and solves
    these equations, linear in the second time derivatives, for them, which gives one rate law per state of order 2.

    The time coordinate becomes the time of the system, a derivative of an unknown along it the time derivative of its
    state, and a derivative along a coordinate that `axes` maps to an axis of the lattice of a field the derivative
    `partial` of the field along that axis, so a spherical ansatz reduces to a field in `1 + 1` dimensions. An equation
    that keeps another coordinate, a mixed derivative in time and space, or a derivative above the second does not
    reduce to such laws and raises an error, as does a set of components that does not fix the second derivatives: the
    remaining components are constraints, such as the Friedmann equation, which the initial values satisfy and the laws
    keep.

    The source function takes the namespace of the interaction, with the namespace `target`, and returns the mixed
    energy-momentum tensor `T^mu_nu`, such as `diag(-rho, p, p, p)` of a perfect fluid at rest, in terms of the states
    and constants of the target.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or field whose states and constants are the unknowns of the ansatz.

        unknowns:
            The name of the state of order 2 that an equation determines, or the names of several states.

        space:
            The pseudo-Riemannian space of the ansatz, with the curvature.

        index_pairs:
            The index pair `(mu, nu)` of the mixed equation of every state, in the order of the states.

        source:
            A function of the namespace that returns the mixed energy-momentum tensor, or `None` for vacuum.

        coupling:
            The coupling `κ = 8 π G / c⁴` of the source.

        cosmological_constant:
            The cosmological constant `Λ`.

        time:
            The index of the time coordinate.

        axes:
            The axis of the lattice of the target along every spatial coordinate the unknowns depend on, by the index
            of the coordinate.

        constants:
            The model constants the source reads as `s.<name>`, such as `{'H0': 1.0}`, or `None` for none.

    Attributes:
        space_:
            The prepared clone of the space. The space given stays as it is.

        equations_:
            The mixed Einstein tensor `G^mu_nu` of the space, whose kept components the laws simplify.

    Raises:
        ValidationError:
            A state is not a name, the components do not give one index pair per state, the source is not callable, or
            an equation does not reduce to rate laws of the states.

        SpaceError:
            The space is not a pseudo-Riemannian space with curvature, raised by `prepare`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        unknowns: str | Sequence[str] = 'x',
        space: SpacetimeSpace | None = None,
        index_pairs: Sequence[tuple[int, int]] = (),
        source: Callable[[SimpleNamespace], object] | None = None,
        coupling: float = 8 * math.pi,
        cosmological_constant: float = 0.0,
        time: int = 0,
        axes: Mapping[int, int] | None = None,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.unknowns = unknowns
        self.space = space
        self.index_pairs = index_pairs
        self.source = source
        self.coupling = coupling
        self.cosmological_constant = cosmological_constant
        self.time = time
        self.axes = axes

    def _get_names(self) -> tuple[str, ...]:
        """Return the names of the states the equations determine."""
        return (self.unknowns,) if isinstance(self.unknowns, str) else tuple(self.unknowns)

    def _check(self) -> None:
        """Raise an error for states not names, mismatched components, a source, or a space.

        Raises:
            SpaceError:
                The space is not a pseudo-Riemannian space with curvature.
            ValidationError:
                A state is not a name, the components do not give one index pair per state, or the source is not
                callable.
        """
        super()._check()
        names = self._get_names()
        if not names or not all(isinstance(name, str) and name.isidentifier() for name in names):
            error_msg = f'{type(self).__name__} {self.label!r} solves for the states {self.unknowns!r}. Give names.'
            raise ValidationError(error_msg)
        pairs = [tuple(pair) for pair in self.index_pairs]
        if len(pairs) != len(names) or not all(len(pair) == MAX_ORDER for pair in pairs):
            error_msg = (
                f'{type(self).__name__} {self.label!r} has the components {self.index_pairs!r} for the states '
                f'{names!r}. Give one index pair (mu, nu) per state.'
            )
            raise ValidationError(error_msg)
        if self.source is not None and not callable(self.source):
            error_msg = f'The source of {self.label!r} is {self.source!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)
        if not isinstance(self.space, SpacetimeSpace) or not self.space.curvature:
            error_msg = (
                f'{type(self).__name__} {self.label!r} reads the curvature of {self.space!r}. Give a '
                '`SpacetimeSpace` with `curvature=True`.'
            )
            raise SpaceError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a prepared clone of the space, the mixed Einstein tensor of its metric, and the laws of a binding.

        Args:
            context:
                The view of the interaction, which reads the target, the time, and the constants by path.

        Raises:
            ValidationError:
                An equation does not reduce to rate laws of the states.
        """
        super()._prepare(context)
        if not isinstance(self.space, SpacetimeSpace):
            return
        self.space_ = clone(self.space).prepare()
        self.equations_: Matrix = self.space_.inverse_metric_ * self.space_.einstein_
        self.laws_ = self._get_rate_laws(context)

    def _walk(self, expression: Expression) -> Iterator[Expression]:
        """Yield an expression and every subexpression of it."""
        yield expression
        for operand in expression.operands():
            yield from self._walk(operand)

    def _get_unknown(self, context: SimpleNamespace, name: str) -> Expression:
        """Return the state of the target or the constant of the interaction that a function of the ansatz names."""
        path = f'{self.target}.{name}' if hasattr(context.get_value(self.target), name) else name
        try:
            return SR(context.get_value(path))
        except AttributeError as error:
            error_msg = (
                f'The metric of {self.label!r} has the function {name!r}, which is no state of the target or '
                'constant of the interaction. Name every function of the ansatz after a state or a constant.'
            )
            raise ValidationError(error_msg) from error

    def _get_functions(self) -> set[str]:
        """Return the names of the unknown functions of the ansatz."""
        return {
            item.operator().name()
            for entry in self.space_.metric_.list()
            for item in self._walk(SR(entry))
            if isinstance(item.operator(), SymbolicFunction) and not isinstance(item.operator(), BuiltinFunction)
        }

    def _get_derivative(
        self,
        item: Expression,
        context: SimpleNamespace,
        accelerations: Mapping[int, Mapping[str, Expression]],
    ) -> Expression:
        """Return the state derivative a derivative of a function of the ansatz stands for.

        Args:
            item:
                The derivative of a function of the coordinates.

            context:
                The view of the interaction, which reads the target by path.


            accelerations:
                The symbols of the first and the second time derivatives of every state, by the order and the name.

        Returns:
            value:
                A symbol of a time derivative of a state, or derivatives of the state along lattice axes.

        Raises:
            ValidationError:
                The derivative mixes coordinates, has an order above the second, or is along a coordinate without an
                axis.
        """
        kind = item.operator()
        name = kind.function().name()
        coordinates = self.space_.coordinates_
        along = [coordinates.index(item.operands()[index]) for index in kind.parameter_set()]
        order = len(along)
        axes = dict(self.axes or {})
        if len(set(along)) > 1 or order > MAX_ORDER:
            error_msg = (
                f'The equations of {self.label!r} hold the derivative {item}, which mixes coordinates or has an order '
                'above 2, so they do not reduce to rate laws. Choose other components or another ansatz.'
            )
            raise ValidationError(error_msg)
        if along[0] == self.time:
            if name not in accelerations[order]:
                error_msg = (
                    f'The equations of {self.label!r} hold the time derivative of {name!r}, which is not one of the '
                    f'states {self._get_names()!r}. Add it to the states.'
                )
                raise ValidationError(error_msg)
            return accelerations[order][name]
        if along[0] not in axes:
            error_msg = (
                f'The equations of {self.label!r} hold the derivative {item} along the coordinate '
                f'{coordinates[along[0]]}, which has no lattice axis. Map it to an axis in `axes`.'
            )
            raise ValidationError(error_msg)
        value = self._get_unknown(context, name)
        for _ in range(order):
            value = partial(value, SR(axes[along[0]]))
        return value

    def _translate(
        self,
        expression: Expression,
        context: SimpleNamespace,
        accelerations: Mapping[int, Mapping[str, Expression]],
    ) -> Expression:
        """Return an entry of the Einstein tensor in the values of the target.

        It checks that the entry reduces.

        Args:
            expression:
                The entry of the mixed Einstein tensor.

            context:
                The view of the interaction, which reads the target, the time, and the constants by path.

            accelerations:
                The symbols of the first and the second time derivatives of every state, by the order and the name.

        Returns:
            entry:
                The entry in the values of the target.

        Raises:
            ValidationError:
                The entry keeps a coordinate other than time, or a derivative does not reduce.
        """
        derivatives = {
            item: self._get_derivative(item, context, accelerations)
            for item in self._walk(expression)
            if isinstance(item.operator(), FDerivativeOperator)
        }
        names = self._get_functions()
        functions = {
            item: self._get_unknown(context, item.operator().name())
            for item in self._walk(expression)
            if isinstance(item.operator(), SymbolicFunction) and item.operator().name() in names
        }
        expression = expression.subs(derivatives).subs(functions)
        coordinates = self.space_.coordinates_
        expression = expression.subs({coordinates[self.time]: SR(context.get_value('time'))})
        kept = [item for index, item in enumerate(coordinates) if index != self.time and expression.has(item)]
        if kept:
            error_msg = (
                f'The equations of {self.label!r} keep the coordinates {kept}, so the ansatz does not reduce them. '
                'Choose components that are free of them, such as mixed diagonal components of a symmetric ansatz.'
            )
            raise ValidationError(error_msg)
        return expression

    def _get_source(self, context: SimpleNamespace) -> Matrix:
        """Return the mixed energy-momentum tensor, zero without a source."""
        n_dim = len(self.space_.coordinates_)
        if self.source is None:
            return matrix(SR, n_dim, n_dim)
        return matrix(SR, self.source(context))

    def _get_rate_laws(self, context: SimpleNamespace) -> list[DynamicLaw]:
        """Return the rate law of the second derivative of every state.

        It is solved from the chosen equations.

        Args:
            context:
                The view of the interaction, which reads the target, the time, and the constants by path.

        Returns:
            laws:
                The rate laws of the states.

        Raises:
            ValidationError:
                An equation does not reduce, is not linear in the second derivatives, or the equations do not fix them.
        """
        names = self._get_names()
        accelerations = {
            order: {name: SR.var(f'_derivative_{order}_{index}') for index, name in enumerate(names)}
            for order in (1, MAX_ORDER)
        }
        unknowns = list(accelerations[MAX_ORDER].values())
        velocities = {accelerations[1][name]: SR(context.get_value(f'{self.target}.{name}', order=1)) for name in names}
        source = self._get_source(context)
        rows, rest = [], []
        for mu, nu in (tuple(pair) for pair in self.index_pairs):
            curvature = self._translate(SR(self.equations_[mu, nu]).simplify_full(), context, accelerations)
            vacuum = self.cosmological_constant if mu == nu else 0
            equation = curvature + vacuum - self.coupling * SR(source[mu, nu])
            coefficients = [equation.diff(unknown) for unknown in unknowns]
            if any(coefficient.has(unknown) for coefficient in coefficients for unknown in unknowns):
                error_msg = f'The equation {(mu, nu)} of {self.label!r} is not linear in the second derivatives.'
                raise ValidationError(error_msg)
            rows.append(coefficients)
            rest.append(-equation.subs(dict.fromkeys(unknowns, 0)))
        system = matrix(SR, rows)
        if SR(system.det()).simplify_full().is_zero():
            error_msg = (
                f'The components {self.index_pairs!r} of {self.label!r} do not fix the second derivatives of '
                f'{names!r}. Choose components that hold them, such as spatial diagonal ones.'
            )
            raise ValidationError(error_msg)
        rates = system.solve_right(matrix(SR, len(rest), 1, rest), check=False).column(0)
        return [
            DynamicLaw(
                target=SR(context.get_value(f'{self.target}.{name}', order=2)),
                rate=SR(rate).simplify_full().subs(velocities),
            )
            for name, rate in zip(names, rates, strict=True)
        ]
