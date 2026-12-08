"""Communities: label propagation and modularity.

A *community* is a group of deputies more densely connected to each other
than to the rest of the Chamber. Communities are found from the votes alone,
without looking at parties, so comparing them with party membership
(:mod:`votegraph.algorithms.comparison`) tells whether the real voting blocs
follow party lines. Modularity scores how sharply a partition, into
communities or into parties, divides the graph: a measure of polarization.

| Author: Pedro Fernandes
| Date: 2026 December 07
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from votegraph.graph import Graph, Node


def label_propagation(
    graph: Graph,
    weighted: bool = False,
    seed: int | None = None,
    max_sweeps: int = 10_000,
) -> list[set[Node]]:
    """Communities by asynchronous label propagation.

    Every node starts with its own label. In each sweep the nodes are visited
    in random order, and a node whose label is not among the most frequent
    labels of its neighbours adopts one of those (ties broken at random).
    The process stops when every node already holds a most-frequent label, so
    each node ends up agreeing with the plurality of its neighbours.

    Parameters
    ----------
    graph : Graph
    weighted : bool, default False
        Count each neighbour's label with the edge weight (voting similarity)
        instead of 1.
    seed : int, optional
        Seed for the random visiting order and tie-breaking. The result
        depends on it; fix it for reproducible runs.
    max_sweeps : int, default 10000
        Safety limit on the number of sweeps.

    Returns
    -------
    list of set
        The communities, largest first (ties keep the order in which their
        first node appears in the graph). Isolated nodes are singletons.

    Raises
    ------
    RuntimeError
        If labels still change after ``max_sweeps`` sweeps.

    Notes
    -----
    This is the algorithm of Raghavan, Albert and Kumara [Raghavan2007]_.
    Each sweep costs :math:`O(V + E)` and, in practice, few sweeps are needed.
    It uses the random generator exactly as NetworkX's
    ``asyn_lpa_communities`` does, so with the same seed and the same node
    and neighbour order both return the same communities (the test suite
    checks this).

    Because it is randomized, different seeds can give different partitions;
    the analysis therefore reports results over several seeds. In dense
    graphs one label can also spread across groups that are only loosely
    connected.

    References
    ----------
    .. [Raghavan2007] U. N. Raghavan, R. Albert and S. Kumara, "Near linear
       time algorithm to detect community structures in large-scale
       networks", *Physical Review E* 76, 036106, 2007.

    Examples
    --------
    Two separate groups and an isolated node:

    >>> g = Graph.from_edges([(1, 2), (2, 3), (3, 1), (4, 5)], nodes=[6])
    >>> label_propagation(g, seed=0)
    [{1, 2, 3}, {4, 5}, {6}]
    """
    nodes = graph.nodes
    n = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}
    nbrs = [
        [(index[u], graph.weight(v, u) if weighted else 1.0) for u in graph.neighbors(v)]
        for v in nodes
    ]
    rng = random.Random(seed)
    labels = list(range(n))  # label = index of the node that started it

    for _ in range(max_sweeps):
        changed = False
        order = list(range(n))
        rng.shuffle(order)
        for v in order:
            if not nbrs[v]:
                continue
            # Label frequencies among the neighbours, in first-seen order.
            freq: dict[int, float] = {}
            for u, w in nbrs[v]:
                freq[labels[u]] = freq.get(labels[u], 0.0) + w
            top = max(freq.values())
            best = [lab for lab, f in freq.items() if f == top]
            if labels[v] not in best:
                labels[v] = rng.choice(best)
                changed = True
        if not changed:
            break
    else:
        raise RuntimeError(f"label propagation did not settle in {max_sweeps} sweeps")

    groups: dict[int, set[Node]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, set()).add(nodes[i])
    return sorted(groups.values(), key=len, reverse=True)


def modularity(
    graph: Graph,
    communities: Iterable[Iterable[Node]],
    weighted: bool = True,
    resolution: float = 1.0,
) -> float:
    r"""Newman-Girvan modularity of a partition.

    .. math:: Q = \sum_{c} \left[\frac{L_c}{m}
              - \gamma \left(\frac{d_c}{2m}\right)^{2}\right]

    :math:`L_c` is the number (or total weight) of edges inside community
    :math:`c`, :math:`d_c` the sum of the degrees of its nodes, :math:`m` the
    number of edges and :math:`\gamma` the resolution. The first term is the
    share of edges that fall inside communities; the second is that share's
    expected value if edges were placed at random with the same degrees
    [Newman2004]_. :math:`Q` near 0 means the partition is no better than
    chance; values above about 0.3 indicate clear community structure.

    In the voting graph, the modularity of the communities found by label
    propagation measures how sharply the Chamber is divided into blocs, and
    the modularity of the party partition how much "votes alike" links stay
    inside parties. Modularity of roll-call networks has been used as a
    measure of polarization in the U.S. Congress [Waugh2009]_.

    Parameters
    ----------
    graph : Graph
    communities : iterable of iterable
        A partition of the nodes: every node in exactly one community.
    weighted : bool, default True
        Use edge weights (voting similarity); if ``False`` every edge counts
        as 1.
    resolution : float, default 1.0
        :math:`\gamma`; values above 1 favour smaller communities.

    Returns
    -------
    float
        In :math:`[-1/2, 1)` at the default resolution. Matches :func:`networkx.community.modularity`
        (whose default also uses the ``weight`` attribute), including 0 for a
        graph without edges (NetworkX 3.5 and later; older versions raise
        ``ZeroDivisionError`` there).

    Raises
    ------
    ValueError
        If ``communities`` is not a partition of the graph's nodes, or a
        weight is negative.

    Notes
    -----
    One pass over the edges accumulates :math:`L_c` and :math:`d_c` for every
    community, so the cost is :math:`O(V + E)`.

    References
    ----------
    .. [Newman2004] M. E. J. Newman and M. Girvan, "Finding and evaluating
       community structure in networks", *Physical Review E* 69, 026113, 2004.
    .. [Waugh2009] A. S. Waugh, L. Pei, J. H. Fowler, P. J. Mucha and
       M. A. Porter, "Party polarization in Congress: a network science
       approach", arXiv:0907.3509, 2009.

    Examples
    --------
    Two triangles joined by one edge, split into the two triangles:

    >>> g = Graph.from_edges([(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6), (6, 4)])
    >>> round(modularity(g, [{1, 2, 3}, {4, 5, 6}]), 4)
    0.3571
    >>> modularity(g, [set(g)])  # one community: no better than chance
    0.0
    """
    communities = [list(c) for c in communities]
    label = membership(communities)
    if len(label) != len(graph) or any(v not in graph for v in label):
        raise ValueError("communities must cover every node of the graph exactly once")

    k = len(communities)
    inside = [0.0] * k  # L_c
    degree = [0.0] * k  # d_c
    m = 0.0
    for u, v, w in graph.edges():
        if not weighted:
            w = 1.0
        elif w < 0:
            raise ValueError("modularity needs non-negative edge weights")
        m += w
        cu, cv = label[u], label[v]
        degree[cu] += w
        degree[cv] += w
        if cu == cv:
            inside[cu] += w
    if m == 0:
        return 0.0
    return sum(inside[c] / m - resolution * (degree[c] / (2 * m)) ** 2 for c in range(k))


def membership(communities: Iterable[Iterable[Node]]) -> dict[Node, int]:
    """Map each node to the index of its community.

    Parameters
    ----------
    communities : iterable of iterable
        A partition, e.g. the output of :func:`label_propagation`.

    Returns
    -------
    dict
        ``{node: community_index}``.

    Raises
    ------
    ValueError
        If a node appears in more than one community.

    Examples
    --------
    >>> membership([{"a", "b"}, {"c"}]) == {"a": 0, "b": 0, "c": 1}
    True
    """
    out: dict[Node, int] = {}
    for i, comm in enumerate(communities):
        for v in comm:
            if v in out:
                raise ValueError(f"node {v!r} is in more than one community")
            out[v] = i
    return out
