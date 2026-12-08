"""
votegraph
====================================
Who really votes together in the Brazilian Chamber of Deputies?

Every deputy is a node and two deputies are joined by an edge when they vote
the same way often enough. The package is organised as a small pipeline:

1. :mod:`votegraph.api` downloads roll-call votes from the Câmara's open-data
   portal (with an on-disk cache).
2. :mod:`votegraph.data` turns raw votes into a deputy x roll-call matrix.
3. :mod:`votegraph.similarity` computes pairwise voting similarity.
4. :mod:`votegraph.graph` builds a thresholded, undirected graph.
5. :mod:`votegraph.algorithms` analyses it with algorithms implemented from
   scratch (NetworkX is used only to validate them in the test suite).
6. :mod:`votegraph.polarization` repeats the analysis year by year.
7. :mod:`votegraph.dashboard` shows everything in an interactive page
   (``votegraph dashboard``), with positions from :mod:`votegraph.layout`.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from votegraph.graph import Graph, build_threshold_graph

__all__ = ["Graph", "build_threshold_graph"]
__version__ = "0.1.0"
