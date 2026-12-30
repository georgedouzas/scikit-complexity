"""Define the requests of the engine that the jumps changing a network fire."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression
from scipy import stats

from ....errors import ValidationError
from ._counts import COUNT_REQUESTS, PATHS, _Count, _Created, _Drawn, _Links, _Placeholder
from ._draws import draws_in
from ._reductions import neighbors

REWIRE_COUNTS = 2
DRAWS = (None, 'each')
FIRES = (None, 'one')
EDGE_KINDS = frozenset({'add-edge', 'add-node', 'replace-node', 'add-hyperedge', 'duplicate-node'})
FORMS = (
    "With `i`, `j`, `k`, `source`, `target`, and `created` the nodes a law reads with `at='i'` and so on, such as "
    "`s.get_value('nodes', at='j')`, a jump removes a node with `{node(target): -1}` and an edge with "
    '`{edge(source, target): -1}`, adds m edges from `i` along pairs with `{edge(i, j): m}`, rewires an edge along '
    'edges with `{edge(source, target): -1, edge(source, j): 1}`, adds a node with `{edge(created, j): m}` or '
    '`{node(created): 1}`, contracts `j` into `i` with `{**move_links(j, i), node(j): -1}`, duplicates `i` with '
    '`copy_links(i, created)`, joins two neighbours of `i` with `{edge(j, k): 1}`, and forms a hyperedge with '
    '`{hyperedge(i, j, size=3): 1}`'
)


class _NetworkJump:
    """The request of the engine that a jump changing a network fires."""

    @staticmethod
    def _get_bound(roles: SimpleNamespace | None) -> list[SimpleNamespace]:
        """Return the namespaces of the roles of an interaction that bind present members."""
        values = vars(roles).values() if roles is not None else ()
        return [value for value in values if isinstance(value, SimpleNamespace) and not isinstance(value, _Placeholder)]

    @staticmethod
    def _get_sample(found: SimpleNamespace, evaluated: list[float], rng: np.random.Generator) -> float:
        """Return one value of a draw of a start value from its distribution."""
        if found.distribution == 'categorical':
            weights = np.asarray(evaluated, dtype=float)
            return float(rng.choice(weights.size, p=weights / weights.sum()))
        arguments = dict(zip(found.keywords, evaluated, strict=True))
        if found.distribution == 'bernoulli':
            return float(rng.random() < arguments['p'])
        return float(getattr(stats, found.distribution).rvs(**arguments, random_state=rng))

    @staticmethod
    def _get_reading_start(
        name: str,
        key: object,
        value: Expression,
        roles: SimpleNamespace | None,
    ) -> Callable[..., float]:
        """Return the start value of a created member as a function of a bound member."""
        reads = {
            item: entry
            for role in _NetworkJump._get_bound(roles)
            for entry, item in vars(role).items()
            if isinstance(item, Expression) and value.has(item)
        }
        draws = draws_in(value)
        zero = value.subs({**dict.fromkeys(reads, 0), **{found.call: 0 for found in draws}})
        if not zero.is_numeric():
            error_msg = (
                f'The start value of {key} of the jump {name!r} is {value}, which reads values the jump does not bind. '
                'Give a number, a function of the random generator, or an expression of `draw` and the values of the '
                'bound members.'
            )
            raise ValidationError(error_msg)

        def start(rng: np.random.Generator, source: Mapping[str, object] | None = None) -> float:
            if reads and source is None:
                error_msg = f'The start value of {key} reads the member the jump fires for, but it fires for none.'
                raise ValidationError(error_msg)
            given = dict(source or {})
            mapping: dict[Expression, object] = {}
            for item, entry in reads.items():
                found = next(found for path, found in given.items() if path.split('.')[-1] == entry)
                mapping[item] = float(np.ravel(np.asarray(found, dtype=float))[0])
            for drawn in reversed(draws):
                evaluated = [float(SR(argument).subs(mapping)) for argument in drawn.arguments]
                mapping[drawn.call] = _NetworkJump._get_sample(drawn, evaluated, rng)
            return float(value.subs(mapping))

        return start

    @staticmethod
    def _get_start(name: str, key: object, value: object, roles: SimpleNamespace | None) -> object:
        """Return the start value of a created member, a number or a function."""
        start = float(value) if isinstance(value, Expression) and value.is_numeric() else value
        if isinstance(start, Expression):
            return _NetworkJump._get_reading_start(name, key, start, roles)
        if not isinstance(start, int | float) and not callable(start):
            error_msg = (
                f'The start value of {key} of the jump {name!r} is {start}. Give a number, or a function of the random '
                'generator that draws it.'
            )
            raise ValidationError(error_msg)
        return start

    @staticmethod
    def _get_reset_params(
        name: str,
        reset: object,
        created: _Created | None,
        roles: SimpleNamespace | None,
    ) -> dict[str, object]:
        """Return the start values of a created member and a mark, from a `reset`."""
        values: list[tuple[str, object]] = []
        marks: list[str] = []
        for key, value in (reset.items() if isinstance(reset, Mapping) else ()):
            found = created._get_value_name(key) if created is not None else None
            if found is not None:
                values.append((found, _NetworkJump._get_start(name, key, value, roles)))
                continue
            marked = [
                name for role in _NetworkJump._get_bound(roles) for name, item in vars(role).items() if item is key
            ]
            mark = next(iter(marked), None)
            if mark is None or not bool(SR(value) == 1):
                error_msg = (
                    f'The `reset` of the jump {name!r} sets the values of the member it creates, such as '
                    "`s.get_value('nodes.x', at='created')`, or marks a member with 1, such as "
                    f"`{{s.get_value('links.added', at='edge'): 1}}`, not {key}: {value}."
                )
                raise ValidationError(error_msg)
            marks.append(mark)
        if len(marks) > 1:
            error_msg = f'The jump {name!r} marks {marks}, but a jump marks one value. Keep one of them.'
            raise ValidationError(error_msg)
        return {**({'values': tuple(values)} if values else {}), **({'mark': marks[0]} if marks else {})}

    @staticmethod
    def _get_candidate_value(candidate: SimpleNamespace, name: str) -> object:
        """Return a value of a candidate end a weight reads, its live degree for `degree`."""
        if name in vars(candidate):
            return vars(candidate)[name]
        if name == 'degree':
            return neighbors(SR(1))
        error_msg = (
            f"A `weight` reads {name!r} of the drawn node, read with `at='j'`, which the nodes do not hold. Read one "
            f'of {sorted(vars(candidate))}.'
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
            neighbour = vars(candidate).get('other')
            if isinstance(vars(end).get('other'), SimpleNamespace) and isinstance(neighbour, SimpleNamespace):
                for name, item in vars(vars(end)['other']).items():
                    if isinstance(item, Expression) and expression.has(item):
                        mapping[item] = _NetworkJump._get_candidate_value(neighbour, name)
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
                "values at `j`, by `paths` of the nodes at `i` and `j`, or remove edges on a view of the edges, "
                "such as `space=network.get_cells('edges')`."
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
                "drawn node, `{edge(source, target): -1, edge(source, j): 1}`, with the nodes read with `at='source'`, "
                "`at='target'`, and `at='j'`."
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
        *,
        roles: SimpleNamespace | None,
        direction: str = 'out',
    ) -> tuple[str, dict]:
        """Return the request of a jump that adds edges, from a node or a created node."""
        start, end = count.members
        if isinstance(start, _Drawn) and not isinstance(end, _Drawn):
            start, end, direction = end, start, 'in'
        if not isinstance(end, _Drawn):
            error_msg = (
                f'The jump {name!r} adds edges to {end}, but the other end of a new edge is drawn. Read it with '
                "`at='j'` in an interaction along pairs, and draw it with `weight`."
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
            return 'add-node', params
        ends = vars(roles) if roles is not None else {}
        if 'source' in ends and start is ends.get('target'):
            params['keep'] = 'target'
        return 'add-edge', params

    @staticmethod
    def _get_links_request(
        name: str,
        links: _Links,
        counts: list[_Count],
        change: Mapping[object, object],
        jump: Mapping[str, Any],
        *,
        roles: SimpleNamespace | None,
    ) -> tuple[str, dict]:
        """Return the request of a jump that moves or copies the links of a node."""
        removed = [count for count in counts if count.kind == 'node' and count.members[0] is links.source]
        if links.kind == 'move' and len(counts) == 1 and removed and change[removed[0]] == -1:
            if not isinstance(links.source, _Drawn):
                error_msg = (
                    f'The jump {name!r} contracts a node it does not draw. Move the links of the node read with '
                    "`at='j'`."
                )
                raise ValidationError(error_msg)
            return 'contract-edge', _NetworkJump._get_weight_params(name, links.to, links.source, jump)
        joined = [count for count in counts if count.kind == 'edge' and count.members[0] is links.to]
        if links.kind == 'copy' and len(joined) == len(counts) <= 1 and isinstance(links.to, _Created):
            params: dict[str, object] = {'edges': 0}
            if joined:
                _, params = _NetworkJump._get_edges_request(name, joined[0], change[joined[0]], jump, roles=roles)
            return 'duplicate-node', {**params, 'inherit': float(str(links.keep)), 'parent': float(str(links.parent))}
        error_msg = f'The jump {name!r} changes links in a way the engine cannot run. {FORMS}.'
        raise ValidationError(error_msg)

    @staticmethod
    def _get_pair_request(
        name: str,
        counts: list[_Count],
        change: Mapping[object, object],
        jump: Mapping[str, Any],
        *,
        roles: SimpleNamespace | None,
    ) -> tuple[str, dict]:
        """Return the request of a jump that changes two counts, such as a replacement."""
        first, second = sorted(counts, key=lambda count: count.kind != 'node')
        amount = change[second]
        if first.kind == 'node' and change[first] == -1 and isinstance(second.members[0], _Created):
            if isinstance(first.members[0], _Placeholder) or not isinstance(amount, int) or amount < 1:
                error_msg = (
                    f'The jump {name!r} replaces a node, so it removes the node it reads with `node(i): -1` and '
                    "joins the created node to m nodes with `edge(created, j): m`, with the nodes read with `at='i'`, "
                    "`at='created'`, and `at='j'`."
                )
                raise ValidationError(error_msg)
            _, params = _NetworkJump._get_edges_request(name, second, amount, jump, roles=roles)
            return 'replace-node', params
        ends = [count.members for count in counts if count.kind == 'edge']
        reverse = len(ends) == REWIRE_COUNTS and ends[0][0] is ends[1][1] and ends[0][1] is ends[1][0]
        if reverse and change[counts[0]] == change[counts[1]] and isinstance(amount, int) and amount > 0:
            if not isinstance(counts[0].members[1], _Drawn):
                counts = counts[::-1]
            return _NetworkJump._get_edges_request(name, counts[0], amount, jump, roles=roles, direction='both')
        return _NetworkJump._get_rewire_request(name, counts, change, jump)

    @staticmethod
    def _get_drawn_params(name: str, kind: str, jump: Mapping[str, Any]) -> dict[str, object]:
        """Return the settings of the keys `fire`, `draw` and `candidates` of a jump."""
        fire, draw, candidates = jump.get('fire'), jump.get('draw'), jump.get('candidates')
        params: dict[str, object] = {}
        if fire not in FIRES:
            error_msg = f"The `fire` of the jump {name!r} is 'one', not {fire!r}."
            raise ValidationError(error_msg)
        if draw not in DRAWS:
            hint = " Fire it for one member with `fire: 'one'`." if draw == 'one' else ''
            error_msg = f"The `draw` of the jump {name!r} is 'each', not {draw!r}.{hint}"
            raise ValidationError(error_msg)
        if fire == 'one':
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
                    f"only a jump that adds edges from the node read with `at='i'` takes, not {candidates!r}."
                )
                raise ValidationError(error_msg)
            params['candidates'] = candidates
        return params

    @staticmethod
    def _get_created(change: Mapping[object, object], roles: SimpleNamespace | None) -> _Created | None:
        """Return the namespace of the member a jump creates, or `None`."""
        for key in change:
            members = key.members if isinstance(key, _Count) else (key.to,) if isinstance(key, _Links) else ()
            found = next((member for member in members if isinstance(member, _Created)), None)
            if found is not None:
                return found
        created = vars(roles).get('created') if roles is not None else None
        return created if isinstance(created, _Created) else None

    @staticmethod
    def _get_request(
        name: str,
        jump: Mapping[str, Any],
        roles: SimpleNamespace | None = None,
    ) -> tuple[str, dict] | None:
        """Return the kind and settings of the request a jump fires, or `None` for values."""
        request = _NetworkJump._get_count_request(name, jump, roles)
        if request is None:
            drawn = [key for key in ('fire', 'draw', 'candidates', 'score', 'otherwise') if jump.get(key) is not None]
            if drawn:
                error_msg = f'The jump {name!r} has `{drawn[0]}`, which draws members of a network, but changes none.'
                raise ValidationError(error_msg)
            return None
        kind, params = request
        created = _NetworkJump._get_created(dict(jump.get('change') or {}), roles)
        reset = _NetworkJump._get_reset_params(name, jump.get('reset'), created, roles)
        return kind, {**params, **reset, **_NetworkJump._get_drawn_params(name, kind, jump)}

    @staticmethod
    def _get_hyperedge_request(
        name: str,
        count: _Count,
        jump: Mapping[str, Any],
    ) -> tuple[str, dict]:
        """Return the request of a jump that forms a hyperedge of a node and drawn nodes."""
        *bound, end = count.members
        if not isinstance(end, _Drawn) or any(isinstance(member, _Drawn) for member in bound) or len(bound) != 1:
            error_msg = (
                f'The jump {name!r} forms a hyperedge of one node and drawn nodes, '
                "`{hyperedge(i, j, size=3): 1}`, with the node read with `at='j'` last for the drawn nodes."
            )
            raise ValidationError(error_msg)
        size = count.size if count.size is not None else len(count.members)
        params = {'hyperedge': size, **_NetworkJump._get_weight_params(name, bound[0], end, jump)}
        if params.pop('paths', False):
            error_msg = f'The jump {name!r} forms a hyperedge, whose nodes `paths` does not weigh.'
            raise ValidationError(error_msg)
        if isinstance(bound[0], _Created):
            return 'add-node', {'edges': 0, **params}
        return 'add-hyperedge', params

    @staticmethod
    def _get_closing_request(
        name: str,
        jump: Mapping[str, Any],
        roles: SimpleNamespace | None,
    ) -> tuple[str, dict]:
        """Return the request of a jump that joins two neighbours of a node."""
        otherwise = jump.get('otherwise')
        if otherwise is None:
            return 'close-triangle', {'edges': 0}
        counts = list(otherwise) if isinstance(otherwise, Mapping) else []
        if len(counts) != 1 or not isinstance(counts[0], _Count) or counts[0].kind != 'edge':
            error_msg = (
                f'The `otherwise` of the jump {name!r} is the change that joins a node without two free neighbours, '
                f"`{{edge(i, j): m}}` with the nodes read with `at='i'` and `at='j'`, not {otherwise!r}."
            )
            raise ValidationError(error_msg)
        amount = otherwise[counts[0]]
        if not isinstance(amount, int) or isinstance(amount, bool) or amount < 1:
            error_msg = f'The `otherwise` of the jump {name!r} adds a whole number of edges, not {amount!r}.'
            raise ValidationError(error_msg)
        _, params = _NetworkJump._get_edges_request(name, counts[0], amount, jump, roles=roles)
        return 'close-triangle', params

    @staticmethod
    def _get_single_request(
        name: str,
        count: _Count,
        amount: object,
        jump: Mapping[str, Any],
        *,
        roles: SimpleNamespace | None,
    ) -> tuple[str, dict] | None:
        """Return the request of a jump that changes one count, or `None`."""
        first = count.members[0]
        whole = isinstance(amount, int) and not isinstance(amount, bool)
        if amount == -1 and not isinstance(first, _Placeholder) and jump.get('weight') is None:
            return COUNT_REQUESTS[count.kind], {}
        if count.kind == 'node' and isinstance(first, _Created) and amount == 1 and jump.get('weight') is None:
            return 'add-node', {'edges': 0}
        if count.kind == 'hyperedge' and amount == 1:
            return _NetworkJump._get_hyperedge_request(name, count, jump)
        if count.kind == 'edge' and all(isinstance(member, _Drawn) for member in count.members) and amount == 1:
            return _NetworkJump._get_closing_request(name, jump, roles)
        if count.kind == 'edge' and whole and isinstance(amount, int) and amount > 0:
            return _NetworkJump._get_edges_request(name, count, amount, jump, roles=roles)
        return None

    @staticmethod
    def _get_attached_request(
        name: str,
        hyperedge: _Count,
        edges: list[_Count],
        change: Mapping[object, object],
        jump: Mapping[str, Any],
        *,
        roles: SimpleNamespace | None,
    ) -> tuple[str, dict]:
        """Return the request of a jump that creates a node in a hyperedge with edges.

        Without `draw: 'each'` the new node joins every member of its hyperedge, the first two being the ends of an
        existing edge, so a simplicial complex grows by gluing a simplex to an edge.
        """
        if change[hyperedge] != 1 or not isinstance(hyperedge.members[0], _Created):
            error_msg = (
                f'The jump {name!r} forms a hyperedge and edges at once, which only a node it creates takes, such as '
                "`{hyperedge(created, j, size=3): 1, edge(created, j): 1}`, with the nodes read with `at='created'` "
                "and `at='j'`."
            )
            raise ValidationError(error_msg)
        kind, params = _NetworkJump._get_hyperedge_request(name, hyperedge, jump)
        rest: dict[object, object] = {count: change[count] for count in edges}
        joined = (
            _NetworkJump._get_pair_request(name, edges, rest, jump, roles=roles)
            if len(edges) == REWIRE_COUNTS
            else (
                _NetworkJump._get_single_request(name, edges[0], rest[edges[0]], jump, roles=roles)
                if len(edges) == 1
                else None
            )
        )
        if joined is None or joined[0] != 'add-node':
            error_msg = (
                f'The jump {name!r} forms a hyperedge of the node it creates and edges that do not join that node. '
                "Join it by `edge(created, j)`, `edge(j, created)`, or both, with the nodes read with `at='created'` "
                "and `at='j'`."
            )
            raise ValidationError(error_msg)
        return kind, {**params, **joined[1]}

    @staticmethod
    def _get_count_request(
        name: str,
        jump: Mapping[str, Any],
        roles: SimpleNamespace | None,
    ) -> tuple[str, dict] | None:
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
            return _NetworkJump._get_links_request(name, links[0], counts, change, jump, roles=roles)
        hyperedges = [count for count in counts if count.kind == 'hyperedge']
        if len(hyperedges) == 1 and len(counts) > 1 and not links:
            edges = [count for count in counts if count.kind != 'hyperedge']
            return _NetworkJump._get_attached_request(name, hyperedges[0], edges, change, jump, roles=roles)
        if len(counts) == REWIRE_COUNTS and not links:
            return _NetworkJump._get_pair_request(name, counts, change, jump, roles=roles)
        if len(counts) == 1 and not links:
            request = _NetworkJump._get_single_request(name, counts[0], change[counts[0]], jump, roles=roles)
            if request is not None:
                return request
        error_msg = f'The jump {name!r} changes a network in a way the engine cannot run. {FORMS}.'
        raise ValidationError(error_msg)
