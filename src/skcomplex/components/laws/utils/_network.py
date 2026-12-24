"""Define the requests of the engine that the jumps changing a network fire."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from sage.all__sagemath_symbolics import SR, Expression

from ....errors import ValidationError
from ._counts import COUNT_REQUESTS, _Count, _Created, _Drawn, _Links
from ._reductions import neighbors

FORMS = (
    'A jump removes a node with `{node(s.target): -1}` and an edge with `{edge(s.source, s.target): -1}`, adds m edges '
    'from `s.i` along pairs with `{edge(s.i, s.j): m}`, adds a node with `{edge(s.created, s.j): m}` or '
    '`{node(s.created): 1}`, contracts `s.j` into `s.i` with `{**move_links(s.j, s.i), node(s.j): -1}`, and duplicates '
    '`s.i` with `copy_links(s.i, s.created)`'
)


class _NetworkJump:
    """The request of the engine that a jump changing a network fires."""

    @staticmethod
    def _get_values(created: _Created, reset: object) -> dict[str, object]:
        """Return the start values of a created member from the `reset` of its jump."""
        values: list[tuple[str, object]] = []
        for key, value in (reset.items() if isinstance(reset, Mapping) else ()):
            name = created._get_value_name(key)
            if name is None:
                error_msg = (
                    f'The `reset` of a jump that creates a member sets its values, such as `s.created.x`, not {key}.'
                )
                raise ValidationError(error_msg)
            start = float(value) if isinstance(value, Expression) and value.is_numeric() else value
            if isinstance(start, Expression) or (not isinstance(start, int | float) and not callable(start)):
                error_msg = (
                    f'The start value of {name!r} of a created member is {start}. Give a number, or a function of the '
                    'random generator that draws it.'
                )
                raise ValidationError(error_msg)
            values.append((name, start))
        return {'values': tuple(values)} if values else {}

    @staticmethod
    def _get_candidate_value(candidate: SimpleNamespace, name: str) -> object:
        """Return a value of a candidate end a weight reads, its live degree for `degree`."""
        if name in vars(candidate):
            return vars(candidate)[name]
        if name == 'degree':
            return neighbors(SR(1))
        error_msg = (
            f'A `weight` reads `s.j.{name}`, which the nodes do not hold. Read one of {sorted(vars(candidate))}.'
        )
        raise ValidationError(error_msg)

    @staticmethod
    def _get_toward(start: SimpleNamespace, end: _Drawn, weight: object) -> Callable[[SimpleNamespace], Expression]:
        """Return the weight of a candidate end of a new edge, from the jump `weight`."""
        expression = SR(weight)

        def toward(candidate: SimpleNamespace) -> Expression:
            mapping: dict[Expression, object] = {
                item: _NetworkJump._get_candidate_value(candidate, name)
                for name, item in vars(end).items()
                if isinstance(item, Expression) and expression.has(item)
            }
            source = vars(candidate).get('source')
            if isinstance(source, SimpleNamespace):
                for name, item in vars(start).items():
                    if isinstance(item, Expression) and name in vars(source):
                        mapping[item] = vars(source)[name]
            return expression.subs(mapping)

        return toward

    @staticmethod
    def _get_edges_request(name: str, count: _Count, amount: object, jump: Mapping[str, Any]) -> tuple[str, dict]:
        """Return the request of a jump that adds edges, from a node or a created node."""
        start, end = count.members
        if not isinstance(end, _Drawn):
            error_msg = (
                f'The jump {name!r} adds edges to {end}, but the other end of a new edge is drawn. Name it `s.j` in an '
                "interaction along pairs, and draw it with `weight`."
            )
            raise ValidationError(error_msg)
        weight = jump.get('weight')
        params: dict[str, object] = {'edges': amount}
        if weight is not None:
            params['toward'] = _NetworkJump._get_toward(start, end, weight)
        if isinstance(start, _Created):
            return 'add-node', {**params, **_NetworkJump._get_values(start, jump.get('reset'))}
        if jump.get('reset') is not None:
            error_msg = f'The jump {name!r} adds edges and has a `reset`, which sets the values of a created member.'
            raise ValidationError(error_msg)
        return 'add-edge', params

    @staticmethod
    def _get_links_request(
        name: str,
        links: _Links,
        counts: list[_Count],
        change: Mapping[object, object],
        jump: Mapping[str, Any],
    ) -> tuple[str, dict]:
        """Return the request of a jump that moves or copies the links of a node."""
        weight = jump.get('weight')
        removed = [count for count in counts if count.kind == 'node' and count.members[0] is links.source]
        if links.kind == 'move' and len(counts) == 1 and removed and change[removed[0]] == -1:
            if not isinstance(links.source, _Drawn):
                error_msg = f'The jump {name!r} contracts a node it does not draw. Move the links of `s.j`.'
                raise ValidationError(error_msg)
            toward = {} if weight is None else {'toward': _NetworkJump._get_toward(links.to, links.source, weight)}
            return 'contract-edge', toward
        if links.kind == 'copy' and not counts and isinstance(links.to, _Created) and weight is None:
            return 'duplicate-node', {'inherit': float(str(links.keep))}
        error_msg = f'The jump {name!r} changes links in a way the engine cannot run. {FORMS}.'
        raise ValidationError(error_msg)

    @staticmethod
    def _get_request(name: str, jump: Mapping[str, Any]) -> tuple[str, dict] | None:
        """Return the kind and settings of the request a jump fires, or `None` for values."""
        change = dict(jump.get('change') or {})
        keys = [key for key in change if isinstance(key, _Count | _Links)]
        if not keys:
            if jump.get('weight') is not None:
                error_msg = f'The jump {name!r} has a `weight`, which draws the end of an edge, but it adds no edge.'
                raise ValidationError(error_msg)
            return None
        if len(keys) != len(change):
            error_msg = f'The jump {name!r} changes a network and other values. Give each change a jump of its own.'
            raise ValidationError(error_msg)
        links = [key for key in keys if isinstance(key, _Links)]
        counts = [key for key in keys if isinstance(key, _Count)]
        if len(links) == 1:
            return _NetworkJump._get_links_request(name, links[0], counts, change, jump)
        if len(counts) == 1 and not links:
            count, amount = counts[0], change[counts[0]]
            first = count.members[0]
            created = isinstance(first, _Created)
            if amount == -1 and not created and jump.get('weight') is None and jump.get('reset') is None:
                return COUNT_REQUESTS[count.kind], {}
            if count.kind == 'node' and isinstance(first, _Created) and amount == 1 and jump.get('weight') is None:
                return 'add-node', {'edges': 0, **_NetworkJump._get_values(first, jump.get('reset'))}
            if count.kind == 'edge' and isinstance(amount, int) and not isinstance(amount, bool) and amount > 0:
                return _NetworkJump._get_edges_request(name, count, amount, jump)
        error_msg = f'The jump {name!r} changes a network in a way the engine cannot run. {FORMS}.'
        raise ValidationError(error_msg)
