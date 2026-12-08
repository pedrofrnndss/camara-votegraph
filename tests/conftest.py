"""Shared fixtures: random graphs in both our format and NetworkX's."""

from __future__ import annotations

import random

import networkx as nx
import pandas as pd
import pytest

from votegraph.graph import Graph


def from_nx(g_nx: nx.Graph) -> Graph:
    """Copy a NetworkX graph (nodes + edges) into a :class:`votegraph.Graph`."""
    return Graph.from_edges(g_nx.edges(), nodes=g_nx.nodes())


# A spread of shapes: empty-ish, sparse with many components, dense, trees,
# a graph with isolated nodes, and disjoint cliques ("perfect party blocs").
CASES = {
    "single_node": nx.empty_graph(1),
    "no_edges": nx.empty_graph(7),
    "path": nx.path_graph(10),
    "star": nx.star_graph(8),
    "two_cliques": nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(4)),
    "karate": nx.karate_club_graph(),
    **{f"gnp_sparse_{s}": nx.gnp_random_graph(60, 0.03, seed=s) for s in range(5)},
    **{f"gnp_dense_{s}": nx.gnp_random_graph(40, 0.3, seed=s) for s in range(3)},
    "barbell": nx.barbell_graph(6, 3),  # two blocs joined by a bridge path
}


@pytest.fixture(params=sorted(CASES), ids=sorted(CASES))
def graph_pair(request) -> tuple[Graph, nx.Graph]:
    """Yield ``(our_graph, networkx_graph)`` for every case in :data:`CASES`."""
    g_nx = CASES[request.param]
    return from_nx(g_nx), g_nx


@pytest.fixture(params=range(3), ids=lambda s: f"weighted_{s}")
def weighted_pair(request) -> tuple[Graph, nx.Graph]:
    """Random G(40, 0.15) graph with similarity-like weights in [0.5, 1]."""
    seed = request.param
    rng = random.Random(seed)
    g_nx = nx.gnp_random_graph(40, 0.15, seed=seed)
    for u, v in g_nx.edges:
        g_nx[u][v]["weight"] = rng.uniform(0.5, 1.0)
    g = Graph.from_edges(
        [(u, v, d["weight"]) for u, v, d in g_nx.edges(data=True)], nodes=g_nx.nodes
    )
    return g, g_nx


FLIP = {"Sim": "Não", "Não": "Sim"}


def make_synthetic_votes(n_rollcalls: int = 150, seed: int = 0) -> pd.DataFrame:
    """Three parties of 8 deputies who follow their party line 95% of the time.

    Parties AAA and BBB take the same side on about 70% of roll calls; CCC
    votes independently of both. All roll calls fall in January 2024.
    """
    rng = random.Random(seed)
    parties = {"AAA": range(1, 9), "BBB": range(9, 17), "CCC": range(17, 25)}
    rows = []
    for r in range(n_rollcalls):
        a = rng.choice(["Sim", "Não"])
        line = {"AAA": a, "BBB": a if rng.random() < 0.7 else FLIP[a],
                "CCC": rng.choice(["Sim", "Não"])}
        for party, deputies in parties.items():
            for d in deputies:
                vote = line[party] if rng.random() < 0.95 else FLIP[line[party]]
                rows.append((f"v{r}", f"2024-01-{1 + r % 28:02d}", d, f"Dep {d}",
                             party, "SP", vote))
    return pd.DataFrame(rows, columns=["votacao_id", "data", "deputado_id", "nome",
                                       "partido", "uf", "voto"])


@pytest.fixture(scope="session")
def synthetic_votes() -> pd.DataFrame:
    """Votes from :func:`make_synthetic_votes` (shared, do not modify)."""
    return make_synthetic_votes()
