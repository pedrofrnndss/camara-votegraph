"""Centrality measures.

Milestone 1 provides degree centrality; betweenness (Brandes) and PageRank
(power iteration) follow in later milestones.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

from collections.abc import Mapping

from votegraph.graph import Graph, Node


def degree_centrality(graph: Graph) -> dict[Node, float]:
    r"""Fraction of the other nodes each node is connected to.

    .. math:: C_D(v) = \frac{\deg(v)}{n - 1}

    In the voting graph this is the share of colleagues a deputy votes
    "like" (above the similarity threshold).

    Parameters
    ----------
    graph : Graph

    Returns
    -------
    dict
        ``{node: centrality}`` in ``[0, 1]``. Matches
        :func:`networkx.degree_centrality`, including the convention that a
        single-node graph gets ``1.0``.

    Examples
    --------
    >>> g = Graph.from_edges([("a", "b"), ("a", "c")])
    >>> degree_centrality(g)
    {'a': 1.0, 'b': 0.5, 'c': 0.5}
    """
    n = len(graph)
    if n <= 1:
        return {v: 1.0 for v in graph}
    return {v: graph.degree(v) / (n - 1) for v in graph}


def top_k(scores: Mapping[Node, float], k: int = 10) -> list[tuple[Node, float]]:
    """Return the ``k`` highest-scoring nodes, ties broken by node order.

    Parameters
    ----------
    scores : mapping
        ``{node: score}`` as returned by any centrality function.
    k : int, default 10

    Returns
    -------
    list of (node, score)
        Sorted by decreasing score.

    Examples
    --------
    >>> top_k({"a": 0.1, "b": 0.9, "c": 0.5}, k=2)
    [('b', 0.9), ('c', 0.5)]
    """
    return sorted(scores.items(), key=lambda kv: -kv[1])[:k]
