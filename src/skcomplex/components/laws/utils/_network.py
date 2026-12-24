"""Define the requests of the engine that the jumps changing a network fire."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from sage.all__sagemath_symbolics import SR, Expression

from ....errors import ValidationError
from ._counts import COUNT_REQUESTS, PATHS, _Count, _Created, _Drawn, _Links, _Placeholder
from ._reductions import neighbors

REWIRE_COUNTS = 2
DRAWS = (None, 'each', 'one')
EDGE_KINDS = frozenset({'add-edge', 'add-node', 'replace-node'})
FORMS = (
    'A jump removes a node with `{node(s.target): -1}` and an edge with `{edge(s.source, s.target): -1}`, adds m edges '
    'from `s.i` along pairs with `{edge(s.i, s.j): m}`, rewires an edge along edges with '
    '`{edge(s.source, s.target): -1, edge(s.source, s.j): 1}`, adds a node with `{edge(s.created, s.j): m}` or '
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
    def _get_weight_params(
        name: str,
        start: SimpleNamespace,
        end: _Drawn,
        jump: Mapping[str, Any],
    ) -> dict[str, object]:
        """Return the settings that draw the end of a new edge, its weight and paths."""
        weight = jump.get('weight')
        if weight is None:
            return {}
        if isinstance(weight, _Count | _Links):
            error_msg = (
                f'The jump {name!r} weighs its ends by a count of an edge, which draws over all pairs. Weigh them by '
                "values of `s.j`, by `paths(s.i, s.j)`, or remove edges along edges with `along='edges'`."
            )
            raise ValidationError(error_msg)
        expression = SR(weight)
        if not expression.has(PATHS):
            return {'toward': _NetworkJump._get_toward(start, end, weight)}
        rest = (expression / PATHS).simplify_full()
        if rest.has(PATHS):
            error_msg = (
                f'The jump {name!r} reads `paths` in its weight other than as a factor. Multiply the weight by it.'
            )
            raise ValidationError(error_msg)
        toward = {} if bool(rest == 1) else {'toward': _NetworkJump._get_toward(start, end, rest)}
        return {'paths': True, **toward}

    @staticmethod
    def _get_rewire_request(
        name: str,
        counts: list[_Count],
        change: Mapping[object, object],
        jump: Mapping[str, Any],
    ) -> tuple[str, dict]:
        """Return the request of a jump that moves one end of an edge to a drawn node."""
        removed = [count for count in counts if change[count] == -1]
        added = [count for count in counts if change[count] == 1]
        if len(removed) != 1 or len(added) != 1 or removed[0].kind != 'edge' or added[0].kind != 'edge':
            error_msg = f'The jump {name!r} changes a network in a way the engine cannot run. {FORMS}.'
            raise ValidationError(error_msg)
        kept, end = added[0].members
        ends = removed[0].members
        if not isinstance(end, _Drawn) or not any(kept is item for item in ends):
            error_msg = (
                f'The jump {name!r} rewires an edge, so it removes the edge and adds one from an end it keeps to the '
                'drawn node, `{edge(s.source, s.target): -1, edge(s.source, s.j): 1}`.'
            )
            raise ValidationError(error_msg)
        keep = 'source' if kept is ends[0] else 'target'
        return 'rewire', {'keep': keep, **_NetworkJump._get_weight_params(name, kept, end, jump)}

    @staticmethod
    def _get_edges_request(
        name: str,
        count: _Count,
        amount: object,
        jump: Mapping[str, Any],
        direction: str = 'out',
    ) -> tuple[str, dict]:
        """Return the request of a jump that adds edges, from a node or a created node."""
        start, end = count.members
        if isinstance(start, _Drawn) and not isinstance(end, _Drawn):
            start, end, direction = end, start, 'in'
        if not isinstance(end, _Drawn):
            error_msg = (
                f'The jump {name!r} adds edges to {end}, but the other end of a new edge is drawn. Name it `s.j` in an '
                "interaction along pairs, and draw it with `weight`."
            )
            raise ValidationError(error_msg)
        params: dict[str, object] = {'edges': amount, **_NetworkJump._get_weight_params(name, start, end, jump)}
        if direction != 'out':
            params['direction'] = direction
        if jump.get('score') is not None:
            params['score'] = _NetworkJump._get_toward(start, end, jump['score'])
        if isinstance(start, _Created) and params.pop('paths', False):
            return 'further', {'further': amount}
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
        removed = [count for count in counts if count.kind == 'node' and count.members[0] is links.source]
        if links.kind == 'move' and len(counts) == 1 and removed and change[removed[0]] == -1:
            if not isinstance(links.source, _Drawn):
                error_msg = f'The jump {name!r} contracts a node it does not draw. Move the links of `s.j`.'
                raise ValidationError(error_msg)
            return 'contract-edge', _NetworkJump._get_weight_params(name, links.to, links.source, jump)
        joined = [count for count in counts if count.kind == 'edge' and count.members[0] is links.to]
        if links.kind == 'copy' and len(joined) == len(counts) <= 1 and isinstance(links.to, _Created):
            params: dict[str, object] = {'edges': 0}
            if joined:
                _, params = _NetworkJump._get_edges_request(name, joined[0], change[joined[0]], jump)
            return 'duplicate-node', {**params, 'inherit': float(str(links.keep))}
        error_msg = f'The jump {name!r} changes links in a way the engine cannot run. {FORMS}.'
        raise ValidationError(error_msg)

    @staticmethod
    def _get_pair_request(
        name: str,
        counts: list[_Count],
        change: Mapping[object, object],
        jump: Mapping[str, Any],
    ) -> tuple[str, dict]:
        """Return the request of a jump that changes two counts, such as a replacement."""
        first, second = sorted(counts, key=lambda count: count.kind != 'node')
        amount = change[second]
        if first.kind == 'node' and change[first] == -1 and isinstance(second.members[0], _Created):
            if isinstance(first.members[0], _Placeholder) or not isinstance(amount, int) or amount < 1:
                error_msg = (
                    f'The jump {name!r} replaces a node, so it removes the node it binds with `node(s.i): -1` and '
                    'joins the created node to m nodes with `edge(s.created, s.j): m`.'
                )
                raise ValidationError(error_msg)
            _, params = _NetworkJump._get_edges_request(name, second, amount, jump)
            return 'replace-node', params
        ends = [count.members for count in counts if count.kind == 'edge']
        reverse = len(ends) == REWIRE_COUNTS and ends[0][0] is ends[1][1] and ends[0][1] is ends[1][0]
        if reverse and change[counts[0]] == change[counts[1]] and isinstance(amount, int) and amount > 0:
            if not isinstance(counts[0].members[1], _Drawn):
                counts = counts[::-1]
            return _NetworkJump._get_edges_request(name, counts[0], amount, jump, 'both')
        return _NetworkJump._get_rewire_request(name, counts, change, jump)

    @staticmethod
    def _get_drawn_params(name: str, kind: str, jump: Mapping[str, Any]) -> dict[str, object]:
        """Return the settings of the keys `draw` and `candidates` of a jump."""
        draw, candidates = jump.get('draw'), jump.get('candidates')
        params: dict[str, object] = {}
        if draw not in DRAWS:
            error_msg = f"The `draw` of the jump {name!r} is 'each' or 'one', not {draw!r}."
            raise ValidationError(error_msg)
        if draw == 'one':
            if jump.get('frequency') is not None:
                error_msg = (
                    f'The jump {name!r} draws one member a step, which needs a `probability`, not a `frequency`.'
                )
                raise ValidationError(error_msg)
            params['one'] = True
        if draw == 'each':
            if kind not in EDGE_KINDS or jump.get('weight') is None:
                error_msg = (
                    f"The jump {name!r} joins each candidate on its own with `draw: 'each'`, which needs a `weight`, "
                    'the probability of each new edge, in a jump that adds edges.'
                )
                raise ValidationError(error_msg)
            params['independent'] = True
        if candidates is not None or jump.get('score') is not None:
            if kind != 'add-edge' or not isinstance(candidates, int) or isinstance(candidates, bool) or candidates < 1:
                error_msg = (
                    f'The jump {name!r} chooses among `candidates`, a whole number of at least 1 with a `score`, which '
                    f'only a jump that adds edges from `s.i` takes, not {candidates!r}.'
                )
                raise ValidationError(error_msg)
            params['candidates'] = candidates
        return params

    @staticmethod
    def _get_request(name: str, jump: Mapping[str, Any]) -> tuple[str, dict] | None:
        """Return the kind and settings of the request a jump fires, or `None` for values."""
        request = _NetworkJump._get_count_request(name, jump)
        if request is None:
            drawn = [key for key in ('draw', 'candidates', 'score') if jump.get(key) is not None]
            if drawn:
                error_msg = f'The jump {name!r} has `{drawn[0]}`, which draws members of a network, but changes none.'
                raise ValidationError(error_msg)
            return None
        kind, params = request
        return kind, {**params, **_NetworkJump._get_drawn_params(name, kind, jump)}

    @staticmethod
    def _get_count_request(name: str, jump: Mapping[str, Any]) -> tuple[str, dict] | None:
        """Return the request of the counts a jump changes, or `None` for values."""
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
        if len(counts) == REWIRE_COUNTS and not links:
            return _NetworkJump._get_pair_request(name, counts, change, jump)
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
