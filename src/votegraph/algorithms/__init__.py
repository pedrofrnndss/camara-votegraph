"""Graph algorithms implemented from scratch.

Every function here has a NetworkX counterpart that the test suite uses as
ground truth; NetworkX itself is never imported by this package at runtime.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from votegraph.algorithms.centrality import (
    betweenness_centrality,
    degree_centrality,
    pagerank,
    top_k,
)
from votegraph.algorithms.components import (
    bfs,
    bfs_distances,
    connected_components,
    is_connected,
    largest_component,
)

__all__ = [
    "bfs",
    "bfs_distances",
    "connected_components",
    "is_connected",
    "largest_component",
    "degree_centrality",
    "betweenness_centrality",
    "pagerank",
    "top_k",
]
