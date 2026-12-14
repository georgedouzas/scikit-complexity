"""Measure networks."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt
from sklearn.metrics import normalized_mutual_info_score

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import Array, check_random_state
from ._base import _check_choice, _get_kind_params, _read_networks, _validate_source
from ._fit import fit_law
from ._utils import load_module
from .types import DataSource

KINDS: dict[str, dict[str, object]] = {
    'degrees': {'orders': (1, 2)},
    'assortativity': {'attribute': None, 'numeric': False},
    'centrality': {'centrality': 'degree', 'attenuation': None},
    'communities': {'method': 'louvain', 'n_communities': None, 'reference': None, 'weight': 'weight'},
    'modularity': {'partition': None, 'weight': 'weight'},
    'neighbor-degree': {},
    'spectrum': {'weight': 'weight'},
    'summary': {'measures': None, 'n_samples': None},
}
CENTRALITIES = ('degree', 'betweenness', 'closeness', 'eigenvector', 'pagerank', 'katz', 'edge-betweenness')
METHODS = ('louvain', 'label-propagation', 'girvan-newman', 'leading-eigenvector')
SPLITTING_METHODS = ('girvan-newman', 'leading-eigenvector')
SUMMARY_MEASURES = ('size', 'clustering', 'transitivity', 'paths', 'components', 'reciprocity')
MIN_FIT_NODES = 50
HEAVY_TAIL = 5
FIT_CANDIDATES = 20
KATZ_SHARE = 0.9


@dataclass(frozen=True)
class NetworkMeasuresResult:
    """A result of `network_measures`, measures of a network at every frame.

    It holds what the kind measures at every frame: the degrees, how alike linked nodes are, how central each node is,
    the communities, the spectrum, or a summary of size, clustering, and paths, such as the clustering 0 of a ring. It
    reports the hubs of the internet, the clustering of a social network, and the paths of a power grid. The fields the
    kind does not fill are `None`.

    Read more in the user guide, under Analyse.

    Args:
        degrees:
            The degree of every node of every frame, for `'degrees'`.

        moments:
            The degree moments, frames by orders, for `'degrees'`.

        exponent:
            The fitted degree exponent of every frame, for `'degrees'`.

        in_degrees:
            The in degree of every node of every frame, `None` for an undirected frame, for `'degrees'`, or `None`
            when no frame is directed.

        out_degrees:
            The out degree of every node of every frame, `None` for an undirected frame, for `'degrees'`, or `None`
            when no frame is directed.

        in_moments:
            The moments of the in degrees of the orders of every frame, `None` for an undirected frame, for
            `'degrees'`, or `None` when no frame is directed.

        out_moments:
            The moments of the out degrees of the orders of every frame, `None` for an undirected frame, for
            `'degrees'`, or `None` when no frame is directed.

        assortativity:
            The assortativity of every frame, for `'assortativity'`.

        centrality:
            A mapping from node to its centrality for every frame, or from edge to its centrality for
            `'edge-betweenness'`, for `'centrality'`.

        labels:
            The community of every node of every frame, from 0, for `'communities'` and `'modularity'`.

        modularity:
            The modularity of every frame, for `'communities'` and `'modularity'`.

        agreement:
            The normalized mutual information with the reference of every frame, for `'communities'` with a
            reference.

        distinct_degrees:
            The distinct degrees of every frame, for `'neighbor-degree'`.

        neighbor_degree:
            The mean neighbour degree of the nodes of every distinct degree of every frame, for `'neighbor-degree'`.

        adjacency_spectrum:
            The adjacency eigenvalues of every frame, real and ascending for an undirected frame, complex and by
            descending modulus for a directed one, for `'spectrum'`. Its largest modulus is the spectral radius.

        laplacian_spectrum:
            The Laplacian eigenvalues of the undirected graph of every frame, ascending, for `'spectrum'`. The second
            is the algebraic connectivity, 0 for a disconnected frame.

        normalized_laplacian_spectrum:
            The normalised Laplacian eigenvalues of the undirected graph of every frame, ascending, for `'spectrum'`.

        fiedler_vector:
            The eigenvector of the algebraic connectivity of every frame in node order, `nan` for a disconnected frame
            and empty below two nodes, for `'spectrum'`.

        modularity_matrix:
            The modularity matrix of every frame in node order, for `'spectrum'`.

        n_nodes:
            The number of nodes of every frame, for `'summary'`.

        n_edges:
            The number of edges of every frame, for `'summary'`.

        clustering:
            The average clustering of every frame, for `'summary'`.

        transitivity:
            The share of the connected triples of every frame that close into triangles, for `'summary'`.

        path_length:
            The average shortest path length of the largest component of every frame, estimated from the sampled
            sources when `n_samples` is set, for `'summary'`.

        diameter:
            The diameter of the largest component of every frame, a lower bound when `n_samples` is set, for
            `'summary'`.

        components:
            The sizes of the connected components of every frame, one integer array per frame, largest first, for
            `'summary'`. The arrays differ in length when the number of components changes between frames.

        reciprocity:
            The share of the edges of every frame whose reverse edge is present, `nan` for an undirected frame, for
            `'summary'`.

    See Also:
        network_measures: Returns this result.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.core.analysis import network_measures
        >>> spectrum = network_measures(nx.cycle_graph(4), kind='spectrum')
        >>> spectrum.laplacian_spectrum[0].round(6).tolist() == [0, 2, 2, 4]
        True
    """

    degrees: list[npt.NDArray[np.int64]] | None = None
    moments: Array | None = None
    exponent: Array | None = None
    in_degrees: list[npt.NDArray[np.int64] | None] | None = None
    out_degrees: list[npt.NDArray[np.int64] | None] | None = None
    in_moments: list[npt.NDArray[np.float64] | None] | None = None
    out_moments: list[npt.NDArray[np.float64] | None] | None = None
    assortativity: Array | None = None
    centrality: list[dict[object, float]] | None = None
    labels: list[npt.NDArray[np.int64]] | None = None
    modularity: Array | None = None
    agreement: Array | None = None
    distinct_degrees: list[npt.NDArray[np.int64]] | None = None
    neighbor_degree: list[npt.NDArray[np.float64]] | None = None
    adjacency_spectrum: list[npt.NDArray[np.float64] | npt.NDArray[np.complex128]] | None = None
    laplacian_spectrum: list[npt.NDArray[np.float64]] | None = None
    normalized_laplacian_spectrum: list[npt.NDArray[np.float64]] | None = None
    fiedler_vector: list[npt.NDArray[np.float64]] | None = None
    modularity_matrix: list[npt.NDArray[np.float64]] | None = None
    n_nodes: npt.NDArray[np.int64] | None = None
    n_edges: npt.NDArray[np.int64] | None = None
    clustering: Array | None = None
    transitivity: Array | None = None
    path_length: Array | None = None
    diameter: npt.NDArray[np.int64] | None = None
    components: list[npt.NDArray[np.int64]] | None = None
    reciprocity: Array | None = None


@carry_tags(
    Tags(
        'analysis',
        analysis_tags=AnalysisTags('network', space=frozenset({'network'})),
        extras=frozenset({'analysis'}),
    ),
)
def network_measures(
    source: DataSource,
    *,
    kind: str = 'summary',
    kind_params: Mapping[str, object] | None = None,
    random_state: int | np.random.Generator | None = None,
) -> NetworkMeasuresResult:
    """Return measures of a graph or of the network of every frame of a trajectory.

    A network is a set of nodes joined by links, and the measures describe how many links each node has, how they
    cluster, and how far apart nodes are, such as the clustering 0 and diameter 5 of a ring of 10 nodes. The kinds
    read the graph of every frame. It measures the hubs of the internet, the clustering of a social network, the paths
    of a power grid, and the epidemic threshold `1 / λ1` of a contact network.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, a graph, or a network snapshot.

        kind:
            What to return. `'degrees'` gives the degree of every node, the moments `<k^n>` of the degree distribution
            for every order of `orders`, and the fitted exponent of a heavy tailed degree distribution, `nan` below 50
            nodes or for a narrow one. A directed frame gives its in and out degrees and their moments too.
            `'assortativity'` gives the assortativity by degree, or by a node attribute, positive when linked nodes
            are alike. `'centrality'` gives a centrality of every node, or of every edge. `'communities'` detects
            communities and gives their modularity and their agreement with a reference partition. `'modularity'`
            gives the modularity of the partition `partition`. `'neighbor-degree'` gives the mean degree of the
            neighbours of nodes against their degree, rising in assortative networks. `'spectrum'` gives the adjacency
            and Laplacian eigenvalues, the Fiedler vector, and the modularity matrix. It is dense, of cost `n³` per
            frame, and reads a directed frame as undirected for the Laplacian. `'summary'` gives the measures of
            `measures`, with the path measures on the largest component.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `orders` are
            the orders `n` of the degree moments. `attribute` is the node attribute of the assortativity, or `None`
            for the degree, and `numeric` whether it is a number compared by correlation rather than a category
            compared by equality. `centrality` is `'degree'`, `'betweenness'`, `'closeness'`, `'eigenvector'`,
            `'pagerank'`, `'katz'`, or `'edge-betweenness'`, the betweenness of every edge, keyed by edge, all
            unweighted, and `attenuation` the attenuation of the Katz centrality, below the inverse spectral radius,
            or `None` for 0.9 over the spectral radius of every frame. `method` is the community detection:
            `'louvain'`, Louvain modularity maximization, `'label-propagation'`, `'girvan-newman'`, the removal of the
            edges of highest betweenness, which suits graphs of a few hundred nodes, or `'leading-eigenvector'`, the
            splits by the leading eigenvector of the modularity matrix of igraph. Label propagation and the removals
            of Girvan-Newman ignore the weights. `n_communities` is the number of communities Girvan-Newman and the
            leading eigenvector method stop at, or `None` for the split of highest modularity of Girvan-Newman and as
            many as the leading eigenvector method finds. `reference` is the reference community of every node in
            node order, the name of a node attribute that holds it, or `None`. `partition` is the community of every
            node in node order, or the name of a node attribute that holds it. `weight` is the edge attribute read as
            the weight, or `None` for an unweighted graph. `measures` are the measures of the summary, among
            `'size'`, the numbers of nodes and edges, `'clustering'`, `'transitivity'`, `'paths'`, the path length and
            diameter, `'components'`, and `'reciprocity'`, or `None` for all of them, and the others stay `None`.
            `n_samples` is the number of source nodes from which the summary estimates the mean path length, with the
            diameter then a lower bound by the two sweep method, or `None` for the exact values.

        random_state:
            The seed or the generator of the Louvain method and of the sampled sources of the summary.

    Returns:
        result:
            The measure of every frame.

    Raises:
        AnalysisError:
            The kind, centrality, method, or summary measure is unknown, a setting the kind does not read is given,
            the Katz attenuation is given for another centrality or is too large, `n_communities` is given for a
            method that does not read it, or the kind `'modularity'` has no partition.

        TagError:
            The system of a trajectory has no network space.

    See Also:
        motifs: Counts the small patterns of links of a network.
        neighbors: Gives the neighbours of agents, grid cells, or network nodes.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.core.analysis import network_measures
        >>> halves = network_measures(nx.path_graph(4), kind='modularity', kind_params={'partition': [0, 0, 1, 1]})
        >>> halves.modularity.round(3).tolist()
        [0.167]
    """
    _validate_source(network_measures, source)
    params = _get_kind_params('network_measures', kind, kind_params, KINDS)
    _check_params(kind, params)
    graphs = _read_networks(source)
    if kind == 'summary':
        measures = SUMMARY_MEASURES if params['measures'] is None else tuple(params['measures'])
        result = _summarize(graphs, measures, params['n_samples'], random_state)
    elif kind == 'degrees':
        result = _measure_degrees(graphs, params['orders'])
    elif kind == 'assortativity':
        assortativity = [_assortativity(graph, params['attribute'], numeric=params['numeric']) for graph in graphs]
        result = NetworkMeasuresResult(assortativity=np.asarray(assortativity))
    elif kind == 'centrality':
        centrality = [_centrality(graph, params['centrality'], params['attenuation']) for graph in graphs]
        result = NetworkMeasuresResult(centrality=centrality)
    elif kind == 'neighbor-degree':
        pairs = [_neighbor_degree(graph) for graph in graphs]
        result = NetworkMeasuresResult(
            distinct_degrees=[degrees for degrees, _ in pairs],
            neighbor_degree=[connectivity for _, connectivity in pairs],
        )
    elif kind == 'spectrum':
        result = _measure_spectra(graphs, params['weight'])
    elif kind == 'modularity':
        scored = [_score_partition(graph, params['partition'], params['weight']) for graph in graphs]
        result = NetworkMeasuresResult(
            labels=[labels for labels, _ in scored],
            modularity=np.asarray([modularity for _, modularity in scored]),
        )
    else:
        result = _detect_communities(graphs, params, random_state)
    return result


def _check_params(kind: str, params: dict[str, Any]) -> None:
    """Raise an error for an unknown choice, an ignored setting, or no partition."""
    if kind == 'summary':
        for name in params['measures'] or ():
            _check_choice('network_measures', 'measures', name, SUMMARY_MEASURES)
    if kind == 'centrality':
        _check_choice('network_measures', 'centrality', params['centrality'], CENTRALITIES)
        if params['attenuation'] is not None and params['centrality'] != 'katz':
            error_msg = (
                f'network_measures of centrality {params["centrality"]!r} does not read attenuation. Only the '
                'centrality katz reads it.'
            )
            raise AnalysisError(error_msg)
    if kind == 'communities':
        _check_choice('network_measures', 'method', params['method'], METHODS)
        if params['n_communities'] is not None and params['method'] not in SPLITTING_METHODS:
            error_msg = (
                f'network_measures of method {params["method"]!r} does not read n_communities. The methods '
                f'{", ".join(SPLITTING_METHODS)} read it.'
            )
            raise AnalysisError(error_msg)
    if kind == 'modularity' and params['partition'] is None:
        error_msg = (
            'network_measures of kind modularity scores a given partition. Give the partition in kind_params, the '
            'community of every node in node order or the name of a node attribute.'
        )
        raise AnalysisError(error_msg)


def _detect_communities(
    graphs: list[nx.Graph],
    params: dict[str, Any],
    random_state: int | np.random.Generator | None,
) -> NetworkMeasuresResult:
    """Return the communities of every frame, their modularity, and their agreement."""
    found = [
        _communities(
            graph,
            params['method'],
            reference=params['reference'],
            random_state=random_state,
            weight=params['weight'],
            n_communities=params['n_communities'],
        )
        for graph in graphs
    ]
    return NetworkMeasuresResult(
        labels=[labels for labels, _, _ in found],
        modularity=np.asarray([modularity for _, modularity, _ in found]),
        agreement=None if params['reference'] is None else np.asarray([agreement for _, _, agreement in found]),
    )


def _degrees(graph: nx.Graph) -> npt.NDArray[np.int64]:
    """Return the degree of every node, in node order."""
    return np.asarray([degree for _, degree in graph.degree()], dtype=int)


def _measure_degrees(graphs: list[nx.Graph], orders: Sequence[int]) -> NetworkMeasuresResult:
    """Return the degrees, their moments, and the exponent of every frame.

    A directed frame gives its in and out degrees and their moments too.
    """
    degrees = [_degrees(graph) for graph in graphs]
    directed = any(graph.is_directed() for graph in graphs)
    ins = [_directed_degrees(graph, 'in') for graph in graphs] if directed else None
    outs = [_directed_degrees(graph, 'out') for graph in graphs] if directed else None
    return NetworkMeasuresResult(
        degrees=degrees,
        moments=np.asarray([_moments(values, orders) for values in degrees]),
        exponent=np.asarray([_degree_exponent(graph) for graph in graphs]),
        in_degrees=ins,
        out_degrees=outs,
        in_moments=None if ins is None else [None if values is None else _moments(values, orders) for values in ins],
        out_moments=None if outs is None else [None if values is None else _moments(values, orders) for values in outs],
    )


def _directed_degrees(graph: nx.Graph, direction: str) -> npt.NDArray[np.int64] | None:
    """Return the in or out degree of every node of a directed graph, in node order.

    An undirected graph gives `None`.
    """
    if not graph.is_directed():
        return None
    view = graph.in_degree() if direction == 'in' else graph.out_degree()
    return np.asarray([degree for _, degree in view], dtype=int)


def _moments(values: npt.NDArray[np.int64], orders: Sequence[int]) -> npt.NDArray[np.float64]:
    """Return the moments of the degrees of every order."""
    return np.asarray([float(np.mean(values.astype(float) ** order)) for order in orders])


def _degree_exponent(graph: nx.Graph) -> float:
    """Return the fitted exponent of a heavy-tailed degree distribution.

    It is `nan` for a small or narrow one.
    """
    values = _degrees(graph)
    if values.size < MIN_FIT_NODES or values.max() < HEAVY_TAIL * max(values.mean(), 1.0):
        return float('nan')
    load_module('powerlaw', 'network_measures')
    exponent = fit_law(
        values[values > 0],
        kind_params={'discrete': True, 'n_resamples': 0, 'n_candidates': FIT_CANDIDATES, 'compare_with': ()},
    ).exponent
    return float('nan') if exponent is None else exponent


def _summarize(
    graphs: list[nx.Graph],
    measures: tuple[str, ...],
    samples: int | None,
    random_state: int | np.random.Generator | None,
) -> NetworkMeasuresResult:
    """Return the chosen summary measures of every frame, with the others `None`."""
    rows = [_summary(graph, measures, samples, random_state) for graph in graphs]
    return NetworkMeasuresResult(
        n_nodes=_column(rows, 'n_nodes', int),
        n_edges=_column(rows, 'n_edges', int),
        clustering=_column(rows, 'clustering', float),
        transitivity=_column(rows, 'transitivity', float),
        path_length=_column(rows, 'path_length', float),
        diameter=_column(rows, 'diameter', int),
        components=(
            [
                np.asarray(components, dtype=np.int64)
                for row in rows
                if isinstance(components := row['components'], list)
            ]
            if 'components' in measures
            else None
        ),
        reciprocity=_column(rows, 'reciprocity', float),
    )


def _column(rows: list[dict[str, float | int | list[int]]], name: str, dtype: type) -> npt.NDArray[Any] | None:
    """Return the values of a summary measure of every frame, or `None` without it."""
    return np.asarray([row[name] for row in rows], dtype=dtype) if rows and name in rows[0] else None


def _summary(
    graph: nx.Graph,
    measures: tuple[str, ...] = SUMMARY_MEASURES,
    samples: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, float | int | list[int]]:
    """Return the chosen summary measures of a network.

    They are among the size, clustering, transitivity, paths, components, and reciprocity.
    """
    undirected = graph.to_undirected()
    empty = graph.number_of_nodes() == 0
    row: dict[str, float | int | list[int]] = {}
    if 'size' in measures:
        row['n_nodes'] = graph.number_of_nodes()
        row['n_edges'] = graph.number_of_edges()
    if 'clustering' in measures:
        row['clustering'] = 0.0 if empty else float(nx.average_clustering(undirected))
    if 'transitivity' in measures:
        row['transitivity'] = float(nx.transitivity(undirected))
    if 'paths' in measures:
        largest = undirected.subgraph(max(nx.connected_components(undirected), key=len)) if not empty else undirected
        row['path_length'], row['diameter'] = _paths(largest, samples, random_state)
    if 'components' in measures:
        row['components'] = sorted((len(component) for component in nx.connected_components(undirected)), reverse=True)
    if 'reciprocity' in measures:
        directed = graph.is_directed() and graph.number_of_edges() > 0
        row['reciprocity'] = float(nx.overall_reciprocity(graph)) if directed else float('nan')
    return row


def _paths(largest: nx.Graph, samples: int | None, random_state: int | np.random.Generator | None) -> tuple[float, int]:
    """Return the mean shortest path length and the diameter of a connected graph.

    With fewer samples than nodes, the mean is over the paths from that many seeded sources, and the diameter is the two
    sweep lower bound.
    """
    size = largest.number_of_nodes()
    if size <= 1:
        return 0.0, 0
    if samples is None or samples >= size:
        return float(nx.average_shortest_path_length(largest)), int(nx.diameter(largest))
    nodes = list(largest)
    sources = check_random_state(random_state).choice(size, size=samples, replace=False)
    total = sum(sum(nx.single_source_shortest_path_length(largest, nodes[index]).values()) for index in sources)
    return float(total / (samples * (size - 1))), int(nx.approximation.diameter(largest, seed=random_state))


def _assortativity(graph: nx.Graph, attribute: str | None, *, numeric: bool) -> float:
    """Return the assortativity of a network.

    It is by degree, or by a categorical or numeric node attribute.
    """
    if attribute is None:
        return float(nx.degree_assortativity_coefficient(graph))
    if numeric:
        return float(nx.numeric_assortativity_coefficient(graph, attribute))
    return float(nx.attribute_assortativity_coefficient(graph, attribute))


def _centrality(graph: nx.Graph, measure: str, alpha: float | None) -> dict[object, float]:
    """Return a centrality of every node, or the betweenness of every edge.

    The centrality is the degree, betweenness, closeness, eigenvector, PageRank, or Katz centrality.
    """
    if measure == 'katz':
        return _katz(graph, alpha)
    functions = {
        'degree': nx.degree_centrality,
        'betweenness': nx.betweenness_centrality,
        'closeness': nx.closeness_centrality,
        'eigenvector': nx.eigenvector_centrality_numpy,
        'pagerank': nx.pagerank,
        'edge-betweenness': nx.edge_betweenness_centrality,
    }
    return dict(functions[measure](graph))


def _katz(graph: nx.Graph, alpha: float | None) -> dict[object, float]:
    """Return the Katz centrality of every node.

    The attenuation is `alpha`, or 0.9 over the spectral radius, and it stays below the inverse spectral radius.
    """
    radius = float(np.max(np.abs(nx.adjacency_spectrum(graph, weight=None)))) if graph.number_of_nodes() else 0.0
    if alpha is None:
        alpha = KATZ_SHARE / radius if radius > 0 else 0.0
    elif alpha * radius >= 1:
        error_msg = (
            f'network_measures has alpha={alpha!r}, at or above the inverse spectral radius {1 / radius:.6g} of a '
            'frame, where the Katz series diverges. Give a smaller alpha, or None for 0.9 of it.'
        )
        raise AnalysisError(error_msg)
    return dict(nx.katz_centrality_numpy(graph, alpha=alpha, beta=1.0))


def _neighbor_degree(graph: nx.Graph) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Return the distinct degrees and the mean degree of their nodes' neighbours.

    The mean is over the neighbours of the nodes of every degree.
    """
    connectivity = nx.average_degree_connectivity(graph)
    ordered = sorted(connectivity)
    return np.asarray(ordered, dtype=np.int64), np.asarray(
        [connectivity[degree] for degree in ordered],
        dtype=float,
    )


def _measure_spectra(graphs: list[nx.Graph], weight: str | None) -> NetworkMeasuresResult:
    """Return the spectra, Fiedler vector, and modularity matrix of every frame."""
    undirected = [graph.to_undirected() for graph in graphs]
    return NetworkMeasuresResult(
        adjacency_spectrum=[_adjacency_spectrum(graph, weight) for graph in graphs],
        laplacian_spectrum=[np.sort(nx.laplacian_spectrum(graph, weight=weight)) for graph in undirected],
        normalized_laplacian_spectrum=[
            np.sort(nx.normalized_laplacian_spectrum(graph, weight=weight)) for graph in undirected
        ],
        fiedler_vector=[_fiedler_vector(graph, weight) for graph in undirected],
        modularity_matrix=[_modularity_matrix(graph, weight) for graph in graphs],
    )


def _adjacency_spectrum(graph: nx.Graph, weight: str | None) -> npt.NDArray[np.float64] | npt.NDArray[np.complex128]:
    """Return the adjacency eigenvalues.

    They are real and ascending for an undirected graph, and complex and by descending modulus for a directed one.
    """
    values = nx.adjacency_spectrum(graph, weight=weight)
    if not graph.is_directed():
        return np.sort(values.real)
    return values[np.argsort(-np.abs(values), kind='stable')]


def _fiedler_vector(graph: nx.Graph, weight: str | None) -> npt.NDArray[np.float64]:
    """Return the Fiedler vector of an undirected graph.

    A disconnected graph gives a vector of `nan`, and a graph below two nodes an empty vector.
    """
    size = graph.number_of_nodes()
    if size <= 1:
        return np.empty(0)
    if not nx.is_connected(graph):
        return np.full(size, np.nan)
    return np.asarray(nx.fiedler_vector(graph, weight=weight, seed=0), dtype=float)


def _modularity_matrix(graph: nx.Graph, weight: str | None) -> npt.NDArray[np.float64]:
    """Return the modularity matrix of a graph in node order.

    A directed graph gives the directed modularity matrix.
    """
    if graph.is_directed():
        return np.asarray(nx.directed_modularity_matrix(graph, weight=weight), dtype=float)
    return np.asarray(nx.modularity_matrix(graph, weight=weight), dtype=float)


def _score_partition(
    graph: nx.Graph,
    partition: Sequence[object] | str | None,
    weight: str | None,
) -> tuple[npt.NDArray[np.int64], float]:
    """Return the labels of a given partition and its modularity.

    The labels are recoded from 0 in order of first appearance.
    """
    given = [graph.nodes[node][partition] for node in graph.nodes()] if isinstance(partition, str) else partition
    codes: dict[object, int] = {}
    labels = np.asarray([codes.setdefault(label, len(codes)) for label in given or ()], dtype=np.int64)
    return labels, float(nx.community.modularity(graph, _groups(graph, labels), weight=weight))


def _groups(graph: nx.Graph, labels: Sequence[int] | npt.NDArray[np.int64]) -> list[set[object]]:
    """Return the nodes of every community from the labels in node order."""
    groups: dict[int, set[object]] = {}
    for node, label in zip(graph.nodes(), labels, strict=True):
        groups.setdefault(int(label), set()).add(node)
    return list(groups.values())


def _communities(
    graph: nx.Graph,
    method: str,
    *,
    reference: Sequence[object] | str | None,
    random_state: int | np.random.Generator | None,
    weight: str | None,
    n_communities: int | None,
) -> tuple[npt.NDArray[np.int64], float, float | None]:
    """Return the community of every node, the modularity, and the agreement.

    The agreement is with a reference partition.
    """
    if method == 'louvain':
        partition = nx.community.louvain_communities(graph, weight=weight, seed=random_state)
    elif method == 'label-propagation':
        partition = list(nx.community.label_propagation_communities(graph.to_undirected()))
    elif method == 'girvan-newman':
        partition = _girvan_newman(graph, weight, n_communities)
    else:
        partition = _leading_eigenvector(graph, weight, n_communities)
    membership = {node: index for index, members in enumerate(partition) for node in members}
    labels = np.asarray([membership[node] for node in graph.nodes()], dtype=np.int64)
    modularity = float(nx.community.modularity(graph, partition, weight=weight))
    if reference is None:
        return labels, modularity, None
    truth = [graph.nodes[node][reference] for node in graph.nodes()] if isinstance(reference, str) else reference
    return labels, modularity, float(normalized_mutual_info_score(list(truth), labels))


def _girvan_newman(graph: nx.Graph, weight: str | None, n_communities: int | None) -> list[set[object]]:
    """Return the communities of the Girvan-Newman hierarchy.

    It is the first split of `n_communities` communities, or the split of highest modularity without it. The edges are
    removed by unweighted betweenness, and the weight enters only the modularity.
    """
    undirected = graph.to_undirected()
    found = [set(component) for component in nx.connected_components(undirected)]
    splits = nx.community.girvan_newman(undirected)
    if n_communities is None:
        best = max(
            [found, *([set(community) for community in split] for split in splits)],
            key=lambda split: nx.community.modularity(graph, split, weight=weight),
        )
        return list(best)
    for split in splits:
        if len(found) >= n_communities:
            break
        found = [set(community) for community in split]
    return found


def _leading_eigenvector(graph: nx.Graph, weight: str | None, n_communities: int | None) -> list[set[object]]:
    """Return the communities of the leading eigenvector method of igraph.

    It splits the undirected graph.
    """
    undirected = graph.to_undirected()
    weights = None if weight is None else [float(data.get(weight, 1.0)) for _, _, data in undirected.edges(data=True)]
    converted = load_module('igraph', 'network_measures').Graph.from_networkx(undirected)
    membership = converted.community_leading_eigenvector(clusters=n_communities, weights=weights).membership
    return _groups(undirected, membership)
