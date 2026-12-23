"""Define the abstract bases of every engine class and of every component."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy
import functools
from abc import ABC, abstractmethod
from dataclasses import is_dataclass
from typing import Self, cast

from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement
from sage.structure.element import Matrix
from sage.structure.parent import Parent
from sage.symbolic.function import Function
from sklearn.base import BaseEstimator, clone

from ._tags import Tags
from .errors import NotPreparedError

__all__: list[str] = [
    'BaseConfig',
]


class _BaseParameters(BaseEstimator):
    """An object whose parameters are the arguments of its constructor.

    The constructor stores every setting unchanged under its own name, as a scikit-learn estimator does, so
    `get_params`, `set_params`, and `clone` work on every class, and a clone shares the symbolic values of Sage. The
    hook `_check()` checks the settings alone, and the owner of the object or its `prepare` calls it.
    """

    @classmethod
    def _get_param_names(cls) -> list[str]:
        """Return the sorted names of the arguments of the constructor.

        They are those scikit-learn reads, read once per class, since `get_params` runs at every read of a parameter
        during a run.
        """
        return list(cls._get_constructor_names())

    @classmethod
    @functools.cache
    def _get_constructor_names(cls) -> tuple[str, ...]:
        """Return the sorted names of the constructor arguments, read once per class."""
        return tuple(super()._get_param_names())

    def _check(self) -> None:
        """Raise an error for a setting the object cannot take.

        It reads the settings alone, never what the object serves, so `prepare` calls it before anything else and a bad
        setting fails at once. The error names the class and the parameter. A child chains with `super()._check()` and
        then checks its own settings. By default, it checks nothing.
        """

    def __sklearn_clone__(self) -> Self:
        """Return a new object of the same class with copies of the settings.

        It is what `sklearn.base.clone` returns. Symbolic values of Sage, such as the expression of a law, a symbolic
        function, or a set of allowed values, are immutable, so the copy shares them. Copying them deeply would rebuild
        them through Sage's pickling, which changes the numbers in conditions and makes new symbolic functions.

        Returns:
            clone:
                The new object, not prepared.
        """
        params = {name: self._get_cloned(value) for name, value in self.get_params(deep=False).items()}
        return type(self)(**params)

    @staticmethod
    def _get_cloned(value: object) -> object:
        """Return a copy of a setting that shares the values that never change.

        They are the symbolic values of Sage and frozen dataclasses, such as the terms of laws and roles.
        """
        if isinstance(value, Expression | Function | Parent):
            return value
        params = getattr(type(value), '__dataclass_params__', None)
        if is_dataclass(value) and params is not None and params.frozen:
            return value
        if isinstance(value, FreeModuleElement | Matrix):
            return value if value.is_immutable() else copy.copy(value)
        if type(value) is dict:
            return {key: _BaseParameters._get_cloned(item) for key, item in value.items()}
        if isinstance(value, list | tuple | set | frozenset) and type(value) in {list, tuple, set, frozenset}:
            return type(value)([_BaseParameters._get_cloned(item) for item in value])
        return clone(value, safe=False)


class _BaseEstimator[ContextT](_BaseParameters, ABC):
    """An abstract estimator, the root of the engine classes and of the components.

    It has the parameters of `_BaseParameters`, and its main public method `prepare(context)` first calls the hook
    `_check()`, which checks the settings alone, and then the abstract hook `_prepare(context)`, which sets the
    attributes that end in `_`.
    """

    _prepared: bool = False

    @abstractmethod
    def _prepare(self, context: ContextT) -> None:
        """Prepare the object against what it serves.

        `_check` has already checked the settings, so it raises an error only for a setting that does not fit the
        context, such as a solver given a problem of a form it does not solve. A child chains with
        `super()._prepare(context)` when its base prepares something. A child that `prepare` calls without a context
        declares `None` among the types of `context`.

        Args:
            context:
                What the object serves, such as the system of a compiler or the problem of a solver.
        """

    def _get_tags(self) -> Tags:
        """Return the tags of the object, empty by default.

        A base fills the field of its kind and a child changes it through `super()._get_tags()`, as the mixins of
        scikit-learn do.
        """
        return Tags()

    def get_tags(self) -> Tags:
        """Return the tags of the object: what it is, holds, runs, or needs.

        Returns:
            tags:
                The tags, known before the object is prepared.

        Examples:
            >>> from skcomplex.engine.solvers import RungeKuttaSolver
            >>> RungeKuttaSolver().get_tags().solver_tags.form
            'ordinary differential equations'
        """
        return self._get_tags()

    def prepare(self, context: ContextT | None = None) -> Self:
        """Check the object and prepare it against the one thing it serves.

        It checks its settings and sets its attributes that end in `_`.

        Args:
            context:
                What the object serves, such as the system of a compiler, the problem of a solver, or the source of an
                analysis.

        Returns:
            self:
                The prepared object.

        Raises:
            ValidationError:
                A setting is invalid, named in the message.
        """
        self._check()
        self._prepare(cast('ContextT', context))
        self._prepared = True
        return self


class BaseConfig[ContextT, InputT](_BaseEstimator[ContextT]):
    """An abstract engine class, such as a solver, a backend, or an observer.

    It stores every argument unchanged under its own name, as a scikit-learn estimator does, so `get_params`,
    `set_params`, and `clone` work on it, such as `RungeKuttaSolver(dt=0.01).set_params(dt=0.1)`. Its method
    `prepare(context)` checks the arguments, raising a named error for one it cannot take, and sets the attributes that
    end in `_`. Its method `apply(inputs, final=False)` does the one job of the prepared object, such as a step of a
    solver, and keeps what it produces in attributes that end in `_`. A last call with `final=True` also frees what
    `prepare` took, such as an open file. A subclass writes the private methods `_check`, `_prepare`, and `_apply`. It
    is the base of the solvers that step a chemical reactor, the backends that run a forest fire, and the observers that
    record an epidemic.

    Read more in the user guide, under Extend the library.

    See Also:
        BaseComponent: The base of the components of a system, which have no `apply`.

    Examples:
        >>> from skcomplex.base import BaseConfig
        >>> from skcomplex.engine.solvers import RungeKuttaSolver
        >>> solver = RungeKuttaSolver(dt=0.01).set_params(dt=0.1)
        >>> isinstance(solver, BaseConfig), solver.dt
        (True, 0.1)
    """

    @abstractmethod
    def _apply(self, inputs: InputT | None) -> None:
        """Perform the action of the object on its input.

        It sets what it produces as attributes that end in `_`.

        Args:
            inputs:
                The input of the action, such as the state a solver advances or the values a law reads.
        """

    def _release(self) -> None:
        """Release what preparing acquired.

        Examples are a viewer or a process. By default, it releases nothing.
        """

    def _is_prepared(self) -> None:
        """Raise an error for an object that was not prepared.

        Raises:
            NotPreparedError:
                The object was not prepared with `prepare`.
        """
        if not self._prepared:
            error_msg = f'{type(self).__name__} must be prepared before it runs. Call `prepare(...)` first.'
            raise NotPreparedError(error_msg)

    def apply(self, inputs: InputT | None = None, final: bool = False) -> Self:
        """Perform the one action of the prepared object on its one input.

        It keeps its results in attributes.

        Args:
            inputs:
                The input of the action, such as the state a solver advances or the values a law reads.

            final:
                Whether this is the last call, after which the object releases what preparing acquired.

        Returns:
            self:
                The object, with the results of the action in its attributes that end in `_`.

        Raises:
            NotPreparedError:
                The object was not prepared with `prepare`.
        """
        self._is_prepared()
        self._apply(inputs)
        if final:
            self._release()
        return self
