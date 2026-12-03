"""BFS, connected components and degree centrality vs. NetworkX."""

from __future__ import annotations

import networkx as nx
import pytest

from votegraph.algorithms import (
    bfs,
    bfs_distances,
    connected_components,
    degree_centrality,
    is_connected,
    largest_component,
    top_k,
)
from votegraph.graph import Graph


# ------------------------------------------------------------------ BFS
def test_bfs_reaches_same_nodes_as_networkx(graph_pair):
    g, g_nx = graph_pair
    for src in list(g_nx.nodes)[:10]:
        assert set(bfs(g, src)) == nx.node_connected_component(g_nx, src)


def test_bfs_distances_match_shortest_path_lengths(graph_pair):
    g, g_nx = graph_pair
    for src in list(g_nx.nodes)[:10]:
        assert bfs_distances(g, src) == dict(nx.single_source_shortest_path_length(g_nx, src))


def test_bfs_order_is_nondecreasing_in_distance(graph_pair):
    g, _ = graph_pair
    src = next(iter(g))
    dist = bfs_distances(g, src)
    order = bfs(g, src)
    assert order[0] == src
    assert [dist[v] for v in order] == sorted(dist[v] for v in order)


def test_bfs_unknown_source_raises():
    with pytest.raises(KeyError):
        bfs(Graph([1]), 99)
    with pytest.raises(KeyError):
        bfs_distances(Graph([1]), 99)


# ----------------------------------------------------------- components
def test_components_match_networkx(graph_pair):
    g, g_nx = graph_pair
    ours = connected_components(g)
    theirs = list(nx.connected_components(g_nx))
    assert sorted(map(frozenset, ours), key=sorted) == sorted(map(frozenset, theirs), key=sorted)


def test_components_partition_nodes_and_are_sorted(graph_pair):
    g, _ = graph_pair
    comps = connected_components(g)
    assert sum(len(c) for c in comps) == len(g)
    assert set().union(*comps) == set(g)
    assert [len(c) for c in comps] == sorted((len(c) for c in comps), reverse=True)


def test_is_connected_matches_networkx(graph_pair):
    g, g_nx = graph_pair
    assert is_connected(g) == nx.is_connected(g_nx)


def test_largest_component_matches_networkx(graph_pair):
    g, g_nx = graph_pair
    biggest = max(nx.connected_components(g_nx), key=len)
    assert set(largest_component(g)) == biggest or len(largest_component(g)) == len(biggest)


def test_empty_graph_edge_cases():
    empty = Graph()
    assert connected_components(empty) == []
    assert not is_connected(empty)
    with pytest.raises(ValueError):
        largest_component(empty)


# ------------------------------------------------------------ centrality
def test_degree_centrality_matches_networkx(graph_pair):
    g, g_nx = graph_pair
    assert degree_centrality(g) == pytest.approx(nx.degree_centrality(g_nx))


def test_degree_centrality_empty_graph():
    assert degree_centrality(Graph()) == {}


def test_top_k_orders_by_score():
    scores = {"a": 0.2, "b": 0.9, "c": 0.5, "d": 0.9}
    assert top_k(scores, 3) == [("b", 0.9), ("d", 0.9), ("c", 0.5)]
    assert top_k(scores, 0) == []
