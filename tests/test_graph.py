"""Graph data structure and threshold-graph construction."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from votegraph.graph import Graph, build_threshold_graph


def test_basic_operations():
    g = Graph(["a", "b", "c"])
    g.add_edge("a", "b", 0.7)
    g.add_edge("b", "c")
    assert len(g) == 3 and g.number_of_edges() == 2
    assert g.has_edge("b", "a") and not g.has_edge("a", "c")
    assert g.weight("b", "a") == 0.7
    assert sorted(g.neighbors("b")) == ["a", "c"]
    assert g.edges() == [("a", "b", 0.7), ("b", "c", 1.0)]
    assert g.density() == pytest.approx(2 / 3)


def test_self_loop_rejected():
    with pytest.raises(ValueError):
        Graph().add_edge(1, 1)


def test_node_attributes_and_subgraph():
    g = Graph()
    g.add_node(1, partido="PT")
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    sub = g.subgraph([1, 2])
    assert sub.nodes == [1, 2] and sub.number_of_edges() == 1
    assert sub.node_attrs[1] == {"partido": "PT"}


def test_to_networkx_roundtrip():
    g = Graph.from_edges([(1, 2, 0.5), (2, 3, 0.8)], nodes=[4])
    g_nx = g.to_networkx()
    assert set(g_nx.nodes) == {1, 2, 3, 4}
    assert g_nx[2][3]["weight"] == 0.8


def _nx_threshold(sim, labels, t):
    """Reference implementation: the obvious double loop."""
    g = nx.Graph()
    g.add_nodes_from(labels)
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            if not np.isnan(sim[i, j]) and sim[i, j] >= t:
                g.add_edge(labels[i], labels[j], weight=sim[i, j])
    return g


@pytest.mark.parametrize("t", [0.0, 0.3, 0.5, 0.75, 0.99, 1.01])
def test_threshold_graph_matches_reference(t):
    rng = np.random.default_rng(0)
    a = rng.random((30, 30))
    sim = (a + a.T) / 2
    np.fill_diagonal(sim, 1.0)
    sim[3, 7] = sim[7, 3] = np.nan  # "too few shared votes"
    labels = [f"d{i}" for i in range(30)]
    ours = build_threshold_graph(sim, labels, t)
    ref = _nx_threshold(sim, labels, t)
    assert len(ours) == 30  # isolated nodes kept
    assert {frozenset(e[:2]) for e in ours.edges()} == {frozenset(e) for e in ref.edges()}
    assert not ours.has_edge("d3", "d7")
    for u, v, w in ours.edges():
        assert w == pytest.approx(ref[u][v]["weight"])


def test_threshold_graph_attrs_and_validation():
    sim = np.array([[1.0, 0.9], [0.9, 1.0]])
    g = build_threshold_graph(sim, [10, 20], 0.5, node_attrs={10: {"partido": "PL"}})
    assert g.node_attrs[10] == {"partido": "PL"} and g.node_attrs[20] == {}
    with pytest.raises(ValueError):
        build_threshold_graph(np.ones((2, 3)), [1, 2], 0.5)
    with pytest.raises(ValueError):
        build_threshold_graph(sim, [1, 2, 3], 0.5)
