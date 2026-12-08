"""BFS, components and centrality (degree, betweenness, PageRank) vs. NetworkX."""

from __future__ import annotations

import networkx as nx
import pytest

from votegraph.algorithms import (
    betweenness_centrality,
    bfs,
    bfs_distances,
    connected_components,
    degree_centrality,
    is_connected,
    largest_component,
    pagerank,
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


# ----------------------------------------------------------- betweenness
@pytest.mark.parametrize("normalized", [True, False])
def test_betweenness_matches_networkx(graph_pair, normalized):
    g, g_nx = graph_pair
    ours = betweenness_centrality(g, normalized=normalized)
    assert ours == pytest.approx(nx.betweenness_centrality(g_nx, normalized=normalized))


def test_betweenness_ignores_weights(weighted_pair):
    g, g_nx = weighted_pair
    assert betweenness_centrality(g) == pytest.approx(
        nx.betweenness_centrality(g_nx, weight=None)
    )


def test_betweenness_known_values():
    star = Graph.from_edges([(0, leaf) for leaf in range(1, 6)])
    assert betweenness_centrality(star) == pytest.approx({0: 1.0, **dict.fromkeys(range(1, 6), 0.0)})
    # Two triangles joined through node "x": every path between them uses x.
    g = Graph.from_edges([("a", "b"), ("b", "c"), ("c", "a"), ("c", "x"),
                          ("x", "d"), ("d", "e"), ("e", "f"), ("f", "d")])
    bc = betweenness_centrality(g)
    assert max(bc, key=bc.get) == "x"
    assert bc["a"] == bc["b"] == 0.0


def test_betweenness_bridge_path_is_highest():
    # barbell: two 6-cliques joined by a 3-node path (nodes 6, 7, 8).
    bc = betweenness_centrality(Graph.from_edges(nx.barbell_graph(6, 3).edges()))
    assert max(bc, key=bc.get) == 7  # middle of the bridge


def test_betweenness_small_graphs():
    assert betweenness_centrality(Graph()) == {}
    assert betweenness_centrality(Graph(["a"])) == {"a": 0.0}
    assert betweenness_centrality(Graph.from_edges([("a", "b")])) == {"a": 0.0, "b": 0.0}


# -------------------------------------------------------------- PageRank
@pytest.mark.parametrize("alpha", [0.85, 0.5])
def test_pagerank_matches_networkx(graph_pair, alpha):
    g, g_nx = graph_pair
    # The fixture copies edges without weights (some NetworkX graphs, e.g.
    # karate, carry them), so compare with unweighted PageRank.
    expected = nx.pagerank(g_nx, alpha=alpha, weight=None, tol=1e-13, max_iter=10_000)
    assert pagerank(g, alpha=alpha) == pytest.approx(expected, abs=1e-9)


def test_pagerank_weighted_matches_networkx(weighted_pair):
    g, g_nx = weighted_pair
    expected = nx.pagerank(g_nx, weight="weight", tol=1e-13, max_iter=10_000)
    assert pagerank(g) == pytest.approx(expected, abs=1e-9)
    unweighted = nx.pagerank(g_nx, weight=None, tol=1e-13, max_iter=10_000)
    assert pagerank(g, weighted=False) == pytest.approx(unweighted, abs=1e-9)


def test_pagerank_is_a_distribution(graph_pair):
    g, _ = graph_pair
    pr = pagerank(g)
    assert set(pr) == set(g)
    assert all(x > 0 for x in pr.values())
    assert sum(pr.values()) == pytest.approx(1.0)


def test_pagerank_symmetric_and_edgeless_graphs():
    triangle = Graph.from_edges([(1, 2), (2, 3), (3, 1)])
    assert pagerank(triangle) == pytest.approx({1: 1 / 3, 2: 1 / 3, 3: 1 / 3})
    assert pagerank(Graph(range(4))) == pytest.approx(dict.fromkeys(range(4), 0.25))
    assert pagerank(Graph()) == {}


def test_pagerank_invalid_input():
    g = Graph.from_edges([(1, 2, -0.5)])
    with pytest.raises(ValueError, match="non-negative"):
        pagerank(g)
    assert pagerank(g, weighted=False) == pytest.approx({1: 0.5, 2: 0.5})
    with pytest.raises(ValueError, match="alpha"):
        pagerank(Graph([1]), alpha=1.5)
    with pytest.raises(RuntimeError, match="converge"):
        pagerank(Graph.from_edges(nx.path_graph(10).edges()), max_iter=2)
