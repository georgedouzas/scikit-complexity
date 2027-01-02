"""Define the gradient flows that the systems of several fields share.

A state moves down the gradient of a potential, as a particle in a force field, a field that orders, or a crowd that
avoids crowding.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Iterator, Mapping
from math import prod
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression, matrix, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.structure.element import Matrix
from sage.symbolic.operators import add_vararg, mul_vararg

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import distribute_operators, laplacian, partial
from skcomplex.components.types import Target
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction


class GradientInteraction(Interaction):
    """An interaction that moves states down the gradient of a potential.

    Every state `x` that the interaction moves follows the gradient flow `x' = -dU/dx`, where `U` is the potential. A
    vector state gets the gradient of every component. With `inertia` the force moves the second derivative instead,
    Newton's law `DynamicLaw(target=x.diff(t, 2), rate=-dU/dx / m)`, divided by the mass of the interaction `inertia`
    names or by the mass `m` of the member when it has one.

    On a field, the potential is the density `f` of a functional `F`, the integral of `f` over space, and may read the
    field, its derivatives, and its Laplacian. With `variational` the field moves by the functional derivative of `F`,
    as in the Allen-Cahn equation. With `conserved` the rate is the Laplacian of that derivative, as in the
    Cahn-Hilliard equation, so the total of the field stays constant. The potential is a function of the view of the
    interaction, which reads the states of the target and of the `sources` by path, such as
    `s.get_value('particle.x')`, the time as `'time'`, and the constants a subclass declares by name.

    Unlike a `DynamicLaw` with a `rate`, which takes the rate itself, it takes a potential and derives the rates from
    it. Choose it when the dynamics descend an energy or a cost, so that one scalar function gives every rate.

    It appears in many fields. Particles move in a potential well, phases separate in an alloy, a neural network
    descends its loss, and cells sort by their adhesion energy.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'descent'`.

        target:
            The path of the element or group whose states move.

        coordinates:
            The name of the state that moves, or the names of several states.

        potential:
            A function of the namespace that returns the potential, or the density of the functional of a field.

        sources:
            The paths of the elements or groups the potential reads but does not move.

        variational:
            Whether the potential is the density of a functional of a field, moved by its functional derivative.

        conserved:
            Whether the rate is the Laplacian of the derivative of the potential, which conserves the total of a field.

        inertia:
            Whether the force moves the second derivative of every state. With `True` the force is divided by the mass
            `m` of the member when it has one. A label, such as `'inertia'`, names the interaction that holds the masses
            of the members, such as an `InertiaInteraction`, and a pair of labels names one for every other label
            argument and one for the label argument `second`.

        constants:
            The model constants its functions read as `s.get_value('<name>')`, by name, such as `{'k': 0.5}`, or
            `None`. A system lists them as `<label>__<name>`.

    Raises:
        ValidationError:
            A state is not a name, or the potential is not callable.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        coordinates: str | tuple[str, ...] = 'x',
        potential: Callable[[SimpleNamespace], object] | None = None,
        sources: tuple[str, ...] = (),
        variational: bool = False,
        conserved: bool = False,
        inertia: bool | str | tuple[str, str] = False,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.coordinates = coordinates
        self.potential = potential
        self.sources = sources
        self.variational = variational
        self.conserved = conserved
        self.inertia = inertia

    def _get_names(self) -> tuple[str, ...]:
        """Return the names of the states the interaction moves."""
        return (self.coordinates,) if isinstance(self.coordinates, str) else tuple(self.coordinates)

    def _check(self) -> None:
        """Raise an error for a state that is not a name, or a bad potential.

        Raises:
            ValidationError:
                A state is not a name, or the potential is not callable.
        """
        super()._check()
        names = self._get_names()
        if not names or not all(isinstance(name, str) and name.isidentifier() for name in names):
            error_msg = (
                f'{type(self).__name__} {self.label!r} moves the coordinates {self.coordinates!r}. '
                'Give names of states.'
            )
            raise ValidationError(error_msg)
        if self.potential is not None and not callable(self.potential):
            error_msg = f'The potential of {self.label!r} is {self.potential!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = self._get_gradient_laws(context, context.get_value('time'))

    def _get_potential(self, namespace: SimpleNamespace) -> object:
        """Return the potential.

        This is the hook a subclass overrides to derive it from its constants.
        """
        if self.potential is None:
            error_msg = f'{type(self).__name__} {self.label!r} has no potential. Give a function of the namespace.'
            raise ValidationError(error_msg)
        return self.potential(namespace)

    def _walk(self, expression: Expression) -> Iterator[Expression]:
        """Yield an expression and every subexpression of it."""
        yield expression
        for operand in expression.operands():
            yield from self._walk(operand)

    def _get_flux_divergence(
        self,
        fluxes: dict[int, Expression],
        derivatives: dict[int, Expression],
        field: Expression,
    ) -> Expression:
        """Return `sum_k partial(flux_k, k)`, or `c laplacian(x)` for fluxes `c x_k`.

        The Laplacian applies when every flux is `c x_k` along every axis read. The Laplacian keeps the compact stencil
        of the field, which nested first derivatives would widen.
        """
        coefficients = [SR(fluxes[axis] / derivatives[axis]) for axis in sorted(fluxes)]
        coefficient = coefficients[0]
        uniform = sorted(fluxes) == list(range(len(fluxes))) and all(
            item.is_trivially_equal(coefficient) for item in coefficients
        )
        constant = not coefficient.has(field) and not any(coefficient.has(item) for item in derivatives.values())
        if uniform and constant:
            return coefficient * laplacian(field)
        return sum((partial(flux, SR(axis)) for axis, flux in fluxes.items()), SR(0))

    def _get_variation(self, density: Expression, field: Expression) -> Expression:
        """Return the functional derivative of the integral of a density by a field.

        The derivative is with respect to the field.
        """
        derivatives: dict[int, Expression] = {}
        curvature = None
        for item in self._walk(density):
            kind = item.operator()
            if kind == partial and item.operands()[0].is_trivially_equal(field):
                derivatives[int(item.operands()[1])] = item
            elif kind == laplacian and item.operands()[0].is_trivially_equal(field):
                curvature = item
        slots = {item: SR.var(f'_slot_{axis}') for axis, item in derivatives.items()}
        if curvature is not None:
            slots[curvature] = SR.var('_slot_laplacian')
        flat = density.subs(slots)
        back = {symbol: item for item, symbol in slots.items()}
        variation = flat.diff(field).subs(back)
        fluxes = {axis: flat.diff(slots[item]).subs(back) for axis, item in derivatives.items()}
        if fluxes:
            variation -= self._get_flux_divergence(fluxes, derivatives, field)
        if curvature is not None:
            variation += self._get_laplacian(flat.diff(slots[curvature]).subs(back), field)
        return variation

    def _get_laplacian(self, expression: Expression, field: Expression) -> Expression:
        """Return the Laplacian of an expression of a field, term by term.

        The factors free of the field stay outside. The linear terms of the field, such as `laplacian(x)`, stay apart,
        so a spectral discretization finds them.
        """
        expanded = SR(expression).expand()
        terms = expanded.operands() if expanded.operator() is add_vararg else [expanded]
        total = SR(0)
        for term in terms:
            factors = term.operands() if term.operator() is mul_vararg else [term]
            constant = prod((factor for factor in factors if not factor.has(field)), start=SR(1))
            varying = prod((factor for factor in factors if factor.has(field)), start=SR(1))
            if varying.has(field):
                total += constant * laplacian(varying)
        return total

    def _get_matrix_derivative(self, potential: Expression, state: Matrix) -> Matrix:
        """Return the matrix gradient of a potential at a tensor state.

        It is written in the matrices of the symmetry of the state. The derivative with respect to the independent
        components is the product of the matrices of the components, the metric of the state, and the coefficients of
        the gradient, so the metric gives the coefficients.
        """
        if self.conserved:
            error_msg = f'{self.label!r} conserves the tensor state {state}. Give a scalar state.'
            raise ValidationError(error_msg)
        components = sorted(state.variables(), key=str)
        units = [state.derivative(component) for component in components]
        metric = matrix(SR, [[(first.transpose() * second).trace() for second in units] for first in units])
        density = distribute_operators(potential)
        derivatives = [
            self._get_variation(density, component) if self.variational else density.diff(component)
            for component in components
        ]
        coefficients = metric.inverse() * vector(SR, derivatives)
        total = matrix(SR, state.nrows(), state.ncols())
        for coefficient, unit in zip(coefficients, units, strict=True):
            total += coefficient * unit
        return total

    def _get_derivative(self, potential: Expression, state: Target | Matrix) -> Target | Matrix:
        """Return the derivative of the potential with respect to a state.

        For a vector state, it returns that of every component.
        """
        if isinstance(state, Matrix):
            return self._get_matrix_derivative(potential, state)
        if isinstance(state, FreeModuleElement):
            if self.variational or self.conserved:
                error_msg = f'{self.label!r} moves the vector state {state} of a field. Give a scalar state.'
                raise ValidationError(error_msg)
            return vector(SR, [potential.diff(component) for component in state])
        if self.variational:
            return self._get_variation(potential, state)
        return potential.diff(state)

    def _get_members(self) -> list[tuple[str, str]]:
        """Return the label argument and the path of every member whose states move.

        These are the members of every label argument that names one path.
        """
        return [(name, getattr(self, name)) for name in self._get_roles(single=True)]

    def _get_gradient_laws(self, context: SimpleNamespace, time: Expression) -> list[DynamicLaw]:
        """Return the rate of every moving state, down the potential.

        The potential is differentiated in the symbols of the states, and the laws target the states as functions of
        the time.
        """
        potential = SR(self._get_symbolic(self._get_potential(context), time))
        laws: list[DynamicLaw] = []
        for role, path in self._get_members():
            for name in self._get_names():
                target = context.get_value(f'{path}.{name}')
                state = self._get_symbolic(target, time)
                derivative = self._get_derivative(potential, state)
                rate = self._get_laplacian(derivative, state) if self.conserved else -derivative
                if not self.inertia:
                    laws.append(DynamicLaw(target=target, rate=rate))
                    continue
                mass = self._get_mass(context, role, path)
                acceleration = context.get_value(f'{path}.{name}', order=2)
                laws.append(DynamicLaw(target=acceleration, rate=rate if mass is None else rate / mass))
        return laws

    def _get_mass(self, context: SimpleNamespace, role: str, path: str) -> Expression | None:
        """Return the mass of the member a label argument names, or `None` for a unit mass.

        It is the mass of the interaction `inertia` names, or else the value `m` of the member when it has one.
        """
        time = context.get_value('time')
        if isinstance(self.inertia, str):
            return self._get_symbolic(context.get_value(f'{self.inertia}.mass'), time)
        if isinstance(self.inertia, tuple):
            holder = self.inertia[1] if role == 'second' else self.inertia[0]
            return self._get_symbolic(context.get_value(f'{holder}.mass'), time)
        return self._get_symbolic(getattr(context.get_value(path), 'm', None), time)


__all__: list[str] = [
    'GradientInteraction',
]
