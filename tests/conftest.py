"""Shared fixtures: random graphs in both our format and NetworkX's."""

from __future__ import annotations

import networkx as nx
import pytest

from votegraph.graph import Graph


def from_nx(g_nx: nx.Graph) -> Graph:
    """Copy a NetworkX graph (nodes + edges) into a :class:`votegraph.Graph`."""
    return Graph.from_edges(g_nx.edges(), nodes=g_nx.nodes())


# A spread of shapes: empty-ish, sparse with many components, dense, trees,
# a graph with isolated nodes, and disjoint cliques ("perfect party blocs").
CASES = {
    "single_node": nx.empty_graph(1),
    "no_edges": nx.empty_graph(7),
    "path": nx.path_graph(10),
    "star": nx.star_graph(8),
    "two_cliques": nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(4)),
    "karate": nx.karate_club_graph(),
    **{f"gnp_sparse_{s}": nx.gnp_random_graph(60, 0.03, seed=s) for s in range(5)},
    **{f"gnp_dense_{s}": nx.gnp_random_graph(40, 0.3, seed=s) for s in range(3)},
    "barbell": nx.barbell_graph(6, 3),  # two blocs joined by a bridge path
}


@pytest.fixture(params=sorted(CASES), ids=sorted(CASES))
def graph_pair(request) -> tuple[Graph, nx.Graph]:
    """Yield ``(our_graph, networkx_graph)`` for every case in :data:`CASES`."""
    g_nx = CASES[request.param]
    return from_nx(g_nx), g_nx
