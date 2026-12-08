"""Centrality measures: degree, betweenness (Brandes) and PageRank.

Each one answers a different "who matters?" question about a deputy:

* **degree**: how many colleagues they vote like;
* **betweenness**: how often they sit on the shortest chains of "votes like"
  relations between other deputies, i.e. whether they *bridge* blocs;
* **PageRank**: how central they are once the importance of their
  neighbours is taken into account.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np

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


def betweenness_centrality(graph: Graph, normalized: bool = True) -> dict[Node, float]:
    r"""Betweenness centrality by Brandes' algorithm.

    .. math:: C_B(v) = \sum_{s \ne v \ne t} \frac{\sigma_{st}(v)}{\sigma_{st}}

    where :math:`\sigma_{st}` is the number of shortest paths between
    :math:`s` and :math:`t` and :math:`\sigma_{st}(v)` the number of those that
    pass through :math:`v`. A deputy with high betweenness links groups that
    would otherwise be far apart: a *bridge* between voting blocs.

    Parameters
    ----------
    graph : Graph
    normalized : bool, default True
        Divide by the number of pairs not involving :math:`v`,
        :math:`\binom{n-1}{2}`, so values lie in ``[0, 1]``.

    Returns
    -------
    dict
        ``{node: centrality}``. Matches
        :func:`networkx.betweenness_centrality` (unweighted, no endpoints).

    Notes
    -----
    Paths are counted in hops; edge weights are ignored. In a threshold graph
    every edge already means "votes alike", so the number of such steps
    between two deputies is the natural distance.

    Brandes' algorithm [Brandes2001]_ avoids enumerating paths. For each
    source :math:`s`:

    1. a BFS records the hop distance, the path count :math:`\sigma_{sv}` and
       the predecessors of every node on shortest paths from :math:`s`;
    2. nodes are revisited from the farthest to the nearest, accumulating the
       dependency

       .. math:: \delta_s(v) = \sum_{w:\, v \in P_s(w)}
                 \frac{\sigma_{sv}}{\sigma_{sw}} \bigl(1 + \delta_s(w)\bigr),

       which is added to :math:`C_B(v)`.

    That is :math:`O(V + E)` per source and :math:`O(VE)` in total, instead of
    the :math:`O(V^3)` of all-pairs shortest paths. Each undirected pair is
    seen from both ends, so raw sums are halved (or, when normalized, divided
    by :math:`(n-1)(n-2)`).

    References
    ----------
    .. [Brandes2001] U. Brandes, "A faster algorithm for betweenness centrality",
       *Journal of Mathematical Sociology* 25(2):163-177, 2001.

    Examples
    --------
    The middle of a path carries every path between its two ends:

    >>> g = Graph.from_edges([("a", "b"), ("b", "c")])
    >>> betweenness_centrality(g)
    {'a': 0.0, 'b': 1.0, 'c': 0.0}
    >>> betweenness_centrality(g, normalized=False)
    {'a': 0.0, 'b': 1.0, 'c': 0.0}
    """
    nodes = graph.nodes
    n = len(nodes)
    # Integer ids and adjacency lists: much faster than dict look-ups in the
    # O(VE) inner loop.
    index = {v: i for i, v in enumerate(nodes)}
    adj = [[index[u] for u in graph.neighbors(v)] for v in nodes]
    bc = [0.0] * n

    for s in range(n):
        # Phase 1: BFS from s, counting shortest paths and their predecessors.
        order: list[int] = []  # nodes in non-decreasing distance from s
        preds: list[list[int]] = [[] for _ in range(n)]
        sigma = [0.0] * n
        dist = [-1] * n
        sigma[s] = 1.0
        dist[s] = 0
        queue = deque([s])
        while queue:
            v = queue.popleft()
            order.append(v)
            next_dist = dist[v] + 1
            for w in adj[v]:
                if dist[w] < 0:  # first time w is seen
                    dist[w] = next_dist
                    queue.append(w)
                if dist[w] == next_dist:  # v precedes w on a shortest path
                    sigma[w] += sigma[v]
                    preds[w].append(v)

        # Phase 2: back-propagate dependencies, farthest nodes first.
        delta = [0.0] * n
        for w in reversed(order):
            coeff = (1.0 + delta[w]) / sigma[w]
            for v in preds[w]:
                delta[v] += sigma[v] * coeff
            if w != s:
                bc[w] += delta[w]

    if normalized:
        scale = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0  # n <= 2: all zero
    else:
        scale = 0.5  # every undirected pair was counted from both endpoints
    return {v: bc[i] * scale for i, v in enumerate(nodes)}


def pagerank(
    graph: Graph,
    alpha: float = 0.85,
    weighted: bool = True,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> dict[Node, float]:
    r"""PageRank by power iteration.

    A random walker moves to a neighbour with probability :math:`\alpha`
    (choosing it in proportion to the edge weight) and jumps to a uniformly
    random node otherwise. PageRank is the share of time it spends at each
    node [Page1999]_:

    .. math:: x_j = \frac{1-\alpha}{n}
              + \alpha \sum_{i \sim j} \frac{w_{ij}}{s_i}\, x_i
              + \frac{\alpha}{n} \sum_{i:\, s_i = 0} x_i,

    with :math:`s_i = \sum_j w_{ij}` the strength of node :math:`i`. The last
    term spreads the mass of isolated ("dangling") nodes uniformly. Unlike
    degree, a deputy scores high when the colleagues they vote like are
    themselves central.

    Parameters
    ----------
    graph : Graph
    alpha : float, default 0.85
        Probability of following an edge instead of jumping (damping factor).
    weighted : bool, default True
        Use edge weights (voting similarity) as transition weights; if
        ``False`` every edge counts as 1.
    tol : float, default 1e-10
        Stop when the L1 change between iterations falls below ``tol``.
    max_iter : int, default 1000

    Returns
    -------
    dict
        ``{node: score}``; scores are positive and sum to 1. Matches
        :func:`networkx.pagerank` with the same ``alpha``.

    Raises
    ------
    ValueError
        If ``alpha`` is outside ``[0, 1]`` or a weight is negative.
    RuntimeError
        If the iteration has not converged after ``max_iter`` steps.

    Notes
    -----
    Each iteration is one sparse matrix-vector product, written with
    :func:`numpy.bincount` over the :math:`2E` directed copies of the edges:
    :math:`O(V + E)` per iteration. The error shrinks by a factor of about
    :math:`\alpha` per step, so ``tol=1e-10`` takes roughly 150 iterations.

    References
    ----------
    .. [Page1999] L. Page, S. Brin, R. Motwani and T. Winograd, "The PageRank
       citation ranking: bringing order to the web", Stanford InfoLab, 1999.

    Examples
    --------
    >>> g = Graph.from_edges([("a", "b"), ("b", "c")])
    >>> {v: round(x, 4) for v, x in pagerank(g).items()}
    {'a': 0.2568, 'b': 0.4865, 'c': 0.2568}
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    nodes = graph.nodes
    n = len(nodes)
    if n == 0:
        return {}

    # Both directions of every undirected edge: walker moves src -> dst.
    index = {v: i for i, v in enumerate(nodes)}
    edges = graph.edges()
    i = np.array([index[u] for u, _, _ in edges], dtype=np.intp)
    j = np.array([index[v] for _, v, _ in edges], dtype=np.intp)
    w = np.array([wt if weighted else 1.0 for _, _, wt in edges], dtype=float)
    if (w < 0).any():
        raise ValueError("PageRank needs non-negative edge weights")
    src, dst, w = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([w, w])

    strength = np.bincount(src, weights=w, minlength=n)
    dangling = strength == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(strength[src] > 0, w / strength[src], 0.0)  # P(src -> dst)

    x = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        x_new = alpha * np.bincount(dst, weights=x[src] * step, minlength=n)
        x_new += (alpha * x[dangling].sum() + 1.0 - alpha) / n
        if np.abs(x_new - x).sum() < tol:
            return {v: float(x_new[k]) for k, v in enumerate(nodes)}
        x = x_new
    raise RuntimeError(f"PageRank did not converge in {max_iter} iterations")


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
