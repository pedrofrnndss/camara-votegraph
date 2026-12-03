"""Breadth-first search and connected components.

In the voting graph a connected component is a set of deputies linked by
chains of "votes like" relations. At a high similarity threshold the Chamber
splits into several components, a first, crude picture of the voting blocs.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

from collections import deque

from votegraph.graph import Graph, Node


def bfs(graph: Graph, source: Node) -> list[Node]:
    """Return nodes reachable from ``source`` in breadth-first order.

    Parameters
    ----------
    graph : Graph
    source : hashable
        Start node.

    Returns
    -------
    list
        ``source`` first, then nodes in non-decreasing hop distance.

    Raises
    ------
    KeyError
        If ``source`` is not in ``graph``.

    Notes
    -----
    Classic queue-based BFS: each node is enqueued at most once (marked
    visited when *discovered*, not when dequeued), so it runs in
    :math:`O(V + E)`.

    Examples
    --------
    >>> g = Graph.from_edges([(1, 2), (1, 3), (3, 4)], nodes=[5])
    >>> bfs(g, 1)
    [1, 2, 3, 4]
    """
    if source not in graph:
        raise KeyError(f"source {source!r} not in graph")
    visited = {source}
    order = [source]
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in graph.neighbors(u):
            if v not in visited:
                visited.add(v)
                order.append(v)
                queue.append(v)
    return order


def bfs_distances(graph: Graph, source: Node) -> dict[Node, int]:
    """Hop distance from ``source`` to every reachable node.

    Parameters
    ----------
    graph : Graph
    source : hashable

    Returns
    -------
    dict
        ``{node: distance}``; unreachable nodes are absent.

    Examples
    --------
    >>> g = Graph.from_edges([(1, 2), (2, 3)])
    >>> bfs_distances(g, 1)
    {1: 0, 2: 1, 3: 2}
    """
    if source not in graph:
        raise KeyError(f"source {source!r} not in graph")
    dist = {source: 0}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in graph.neighbors(u):
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def connected_components(graph: Graph) -> list[set[Node]]:
    """Partition the nodes into connected components.

    Parameters
    ----------
    graph : Graph

    Returns
    -------
    list of set
        One set per component, sorted by size (largest first); ties keep the
        order in which components were discovered. Isolated nodes form
        singleton components.

    Notes
    -----
    Runs one BFS from every not-yet-visited node: :math:`O(V + E)` total.

    Examples
    --------
    >>> g = Graph.from_edges([(1, 2), (3, 4), (4, 5)], nodes=[6])
    >>> connected_components(g)
    [{3, 4, 5}, {1, 2}, {6}]
    """
    seen: set[Node] = set()
    comps: list[set[Node]] = []
    for node in graph:
        if node not in seen:
            comp = set(bfs(graph, node))
            seen |= comp
            comps.append(comp)
    comps.sort(key=len, reverse=True)  # stable sort keeps discovery order on ties
    return comps


def is_connected(graph: Graph) -> bool:
    """Return ``True`` if the graph is non-empty and has a single component."""
    return len(graph) > 0 and len(bfs(graph, next(iter(graph)))) == len(graph)


def largest_component(graph: Graph) -> Graph:
    """Return the subgraph induced by the largest connected component.

    Raises
    ------
    ValueError
        If the graph is empty.
    """
    if len(graph) == 0:
        raise ValueError("empty graph has no components")
    return graph.subgraph(connected_components(graph)[0])
