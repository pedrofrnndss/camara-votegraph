"""A minimal undirected, weighted graph and the threshold-graph builder.

The graph is stored as an adjacency map ``{node: {neighbor: weight}}``. This
keeps every operation the analysis needs (neighbour iteration, degree, edge
lookup) at O(1) or O(deg) without depending on NetworkX.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

Node = Hashable


class Graph:
    """Undirected weighted graph backed by an adjacency map.

    Parameters
    ----------
    nodes : iterable of hashable, optional
        Nodes to add at construction time.

    Attributes
    ----------
    node_attrs : dict
        Per-node attribute dictionaries (e.g. name, party, state).

    Examples
    --------
    >>> g = Graph(["a", "b", "c"])
    >>> g.add_edge("a", "b", weight=0.9)
    >>> g.degree("a"), g.degree("c")
    (1, 0)
    >>> sorted(g.neighbors("a"))
    ['b']
    """

    def __init__(self, nodes: Iterable[Node] | None = None) -> None:
        self._adj: dict[Node, dict[Node, float]] = {}
        self.node_attrs: dict[Node, dict[str, Any]] = {}
        if nodes is not None:
            for n in nodes:
                self.add_node(n)

    # ------------------------------------------------------------------ build
    def add_node(self, node: Node, **attrs: Any) -> None:
        """Add ``node`` (no-op if present) and merge ``attrs`` into its attributes.

        Parameters
        ----------
        node : hashable
            Node identifier.
        **attrs
            Arbitrary attributes stored in :attr:`node_attrs`.
        """
        self._adj.setdefault(node, {})
        self.node_attrs.setdefault(node, {}).update(attrs)

    def add_edge(self, u: Node, v: Node, weight: float = 1.0) -> None:
        """Add an undirected edge ``u -- v`` (adding missing endpoints).

        Parameters
        ----------
        u, v : hashable
            Endpoints. Self-loops are rejected.
        weight : float, default 1.0
            Edge weight (here: the voting similarity of the two deputies).

        Raises
        ------
        ValueError
            If ``u == v``.
        """
        if u == v:
            raise ValueError(f"self-loops are not allowed (node {u!r})")
        self.add_node(u)
        self.add_node(v)
        self._adj[u][v] = weight
        self._adj[v][u] = weight

    # ---------------------------------------------------------------- queries
    def __contains__(self, node: object) -> bool:
        return node in self._adj

    def __len__(self) -> int:
        return len(self._adj)

    def __iter__(self) -> Iterator[Node]:
        return iter(self._adj)

    @property
    def nodes(self) -> list[Node]:
        """list of hashable : All nodes, in insertion order."""
        return list(self._adj)

    def edges(self) -> list[tuple[Node, Node, float]]:
        """Return every edge exactly once.

        Returns
        -------
        list of (u, v, weight)
            Each undirected edge appears once, with ``u`` inserted before ``v``.
        """
        order = {n: i for i, n in enumerate(self._adj)}
        return [
            (u, v, w)
            for u, nbrs in self._adj.items()
            for v, w in nbrs.items()
            if order[u] < order[v]
        ]

    def number_of_edges(self) -> int:
        """Return the number of undirected edges."""
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    def neighbors(self, node: Node) -> Iterator[Node]:
        """Iterate over the neighbours of ``node``.

        Raises
        ------
        KeyError
            If ``node`` is not in the graph.
        """
        return iter(self._adj[node])

    def degree(self, node: Node) -> int:
        """Return the number of neighbours of ``node``."""
        return len(self._adj[node])

    def has_edge(self, u: Node, v: Node) -> bool:
        """Return ``True`` if the edge ``u -- v`` exists."""
        return u in self._adj and v in self._adj[u]

    def weight(self, u: Node, v: Node) -> float:
        """Return the weight of edge ``u -- v`` (``KeyError`` if absent)."""
        return self._adj[u][v]

    def density(self) -> float:
        """Return ``2m / (n (n - 1))``, the fraction of possible edges present."""
        n = len(self)
        return 0.0 if n < 2 else 2 * self.number_of_edges() / (n * (n - 1))

    def subgraph(self, nodes: Iterable[Node]) -> "Graph":
        """Return the subgraph induced by ``nodes`` (attributes are copied)."""
        keep = set(nodes)
        sub = Graph()
        for n in self._adj:
            if n in keep:
                sub.add_node(n, **self.node_attrs.get(n, {}))
        for u, v, w in self.edges():
            if u in keep and v in keep:
                sub.add_edge(u, v, w)
        return sub

    # ---------------------------------------------------------------- interop
    def to_networkx(self):  # pragma: no cover - trivial, exercised in tests
        """Convert to a :class:`networkx.Graph` (used only for validation).

        Returns
        -------
        networkx.Graph
        """
        import networkx as nx

        g = nx.Graph()
        for n in self._adj:
            g.add_node(n, **self.node_attrs.get(n, {}))
        g.add_weighted_edges_from(self.edges())
        return g

    @classmethod
    def from_edges(
        cls, edges: Iterable[tuple], nodes: Iterable[Node] | None = None
    ) -> "Graph":
        """Build a graph from ``(u, v)`` or ``(u, v, weight)`` tuples.

        Parameters
        ----------
        edges : iterable of tuple
            Edge list.
        nodes : iterable of hashable, optional
            Extra (possibly isolated) nodes to include.
        """
        g = cls(nodes)
        for e in edges:
            g.add_edge(*e)
        return g

    def __repr__(self) -> str:
        return f"Graph(n={len(self)}, m={self.number_of_edges()})"


def build_threshold_graph(
    similarity: np.ndarray,
    labels: Sequence[Node],
    threshold: float,
    node_attrs: Mapping[Node, Mapping[str, Any]] | None = None,
) -> Graph:
    """Connect every pair whose similarity is at least ``threshold``.

    Parameters
    ----------
    similarity : ndarray of shape (n, n)
        Symmetric similarity matrix. ``NaN`` entries (pairs with too few
        roll calls in common) never produce an edge.
    labels : sequence of hashable, length n
        Node identifier for each row/column (e.g. deputy ids).
    threshold : float
        Minimum similarity for an edge, inclusive.
    node_attrs : mapping, optional
        ``{label: {attr: value}}`` copied onto the nodes.

    Returns
    -------
    Graph
        Graph with all ``n`` nodes (isolated ones included) and an edge
        weighted by similarity for every qualifying pair.

    Raises
    ------
    ValueError
        If the matrix is not square or does not match ``labels``.

    Examples
    --------
    >>> import numpy as np
    >>> s = np.array([[1.0, 0.9, 0.2], [0.9, 1.0, 0.5], [0.2, 0.5, 1.0]])
    >>> build_threshold_graph(s, ["a", "b", "c"], 0.5).edges()
    [('a', 'b', 0.9), ('b', 'c', 0.5)]
    """
    s = np.asarray(similarity, dtype=float)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise ValueError(f"similarity must be square, got shape {s.shape}")
    if s.shape[0] != len(labels):
        raise ValueError(
            f"{len(labels)} labels for a {s.shape[0]}x{s.shape[0]} matrix"
        )

    g = Graph()
    for lab in labels:
        g.add_node(lab, **dict((node_attrs or {}).get(lab, {})))

    # Upper triangle only (k=1 skips the diagonal); NaN >= t is False.
    with np.errstate(invalid="ignore"):
        rows, cols = np.nonzero(np.triu(s >= threshold, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        g.add_edge(labels[i], labels[j], float(s[i, j]))
    return g
