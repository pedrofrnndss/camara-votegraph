"""Graph algorithms implemented from scratch.

Every algorithm here has a reference counterpart (NetworkX for graph
algorithms, scikit-learn for ARI/NMI) that the test suite uses as ground
truth; neither library is imported by this package at runtime.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from votegraph.algorithms.centrality import (
    betweenness_centrality,
    degree_centrality,
    pagerank,
    top_k,
)
from votegraph.algorithms.communities import label_propagation, membership, modularity
from votegraph.algorithms.comparison import (
    adjusted_rand_index,
    contingency_table,
    normalized_mutual_info,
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
    "label_propagation",
    "membership",
    "modularity",
    "adjusted_rand_index",
    "normalized_mutual_info",
    "contingency_table",
]
