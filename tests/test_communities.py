"""Label propagation and modularity vs. NetworkX; ARI and NMI vs. scikit-learn."""

from __future__ import annotations

import random

import networkx as nx
import pytest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from votegraph.algorithms import (
    adjusted_rand_index,
    connected_components,
    contingency_table,
    label_propagation,
    membership,
    modularity,
    normalized_mutual_info,
)
from votegraph.graph import Graph


def as_partition(communities) -> set[frozenset]:
    return {frozenset(c) for c in communities}


def same_neighbour_order(g: Graph, g_nx: nx.Graph) -> bool:
    return [list(g.neighbors(v)) for v in g] == [list(g_nx[v]) for v in g_nx]


# ------------------------------------------------------ label propagation
@pytest.mark.parametrize("seed", range(3))
def test_lpa_matches_networkx_for_same_seed(graph_pair, seed):
    g, _ = graph_pair
    g_nx = g.to_networkx()  # same node and neighbour order, hence same random draws
    assert same_neighbour_order(g, g_nx)
    theirs = nx.community.asyn_lpa_communities(g_nx, seed=seed)
    assert as_partition(label_propagation(g, seed=seed)) == as_partition(theirs)


@pytest.mark.parametrize("seed", range(3))
def test_weighted_lpa_matches_networkx_for_same_seed(weighted_pair, seed):
    g, _ = weighted_pair
    g_nx = g.to_networkx()
    assert same_neighbour_order(g, g_nx)
    theirs = nx.community.asyn_lpa_communities(g_nx, weight="weight", seed=seed)
    assert as_partition(label_propagation(g, weighted=True, seed=seed)) == as_partition(theirs)


@pytest.mark.parametrize("seed", range(5))
def test_lpa_result_is_a_stable_partition(graph_pair, seed):
    g, _ = graph_pair
    comms = label_propagation(g, seed=seed)
    assert sum(len(c) for c in comms) == len(g)
    assert set().union(*comms) == set(g)
    assert [len(c) for c in comms] == sorted((len(c) for c in comms), reverse=True)
    # Stopping rule: every node holds one of its neighbours' most frequent labels.
    label = membership(comms)
    for v in g:
        counts: dict[int, int] = {}
        for u in g.neighbors(v):
            counts[label[u]] = counts.get(label[u], 0) + 1
        if counts:
            assert counts.get(label[v], 0) == max(counts.values())


def test_lpa_communities_stay_inside_components(graph_pair):
    g, _ = graph_pair
    comp_of = membership(connected_components(g))
    for comm in label_propagation(g, seed=0):
        assert len({comp_of[v] for v in comm}) == 1


@pytest.mark.parametrize("seed", range(5))
def test_lpa_recovers_planted_blocs(seed):
    # Four "parties" of 15 that vote together, with a few cross-party links.
    g_nx = nx.planted_partition_graph(4, 15, 0.9, 0.01, seed=seed)
    g = Graph.from_edges(g_nx.edges(), nodes=g_nx.nodes)
    truth = {frozenset(b) for b in g_nx.graph["partition"]}
    assert as_partition(label_propagation(g, seed=seed)) == truth


def test_lpa_is_reproducible_and_handles_small_graphs():
    g = Graph.from_edges(nx.karate_club_graph().edges())
    assert label_propagation(g, seed=7) == label_propagation(g, seed=7)
    assert label_propagation(Graph()) == []
    assert label_propagation(Graph(["x"])) == [{"x"}]


def test_lpa_gives_up_after_max_sweeps():
    path = Graph.from_edges(nx.path_graph(10).edges())
    with pytest.raises(RuntimeError, match="settle"):
        label_propagation(path, seed=0, max_sweeps=1)


# ------------------------------------------------------------ modularity
def random_partition(nodes, k: int, seed: int) -> list[set]:
    rng = random.Random(seed)
    groups: dict[int, set] = {}
    for v in nodes:
        groups.setdefault(rng.randrange(k), set()).add(v)
    return list(groups.values())


def partitions_of(g: Graph):
    """A spread of partitions: found, structural, random and trivial."""
    yield "lpa", label_propagation(g, seed=0)
    yield "components", connected_components(g)
    for k in (2, 5):
        yield f"random_{k}", random_partition(list(g), k, seed=k)
    yield "singletons", [{v} for v in g]
    yield "whole", [set(g)]


def test_modularity_matches_networkx(graph_pair):
    g, _ = graph_pair
    g_nx = g.to_networkx()  # unit weights, like our copy
    for name, part in partitions_of(g):
        for gamma in (1.0, 0.5, 2.0):
            if g.number_of_edges() == 0:
                # 0 by definition, as in NetworkX >= 3.5. Older versions (the
                # last ones for Python 3.10) divide by zero here instead.
                assert modularity(g, part, resolution=gamma) == 0.0, name
                continue
            expected = nx.community.modularity(g_nx, part, resolution=gamma)
            assert modularity(g, part, resolution=gamma) == pytest.approx(expected, abs=1e-12), name


def test_weighted_modularity_matches_networkx(weighted_pair):
    g, g_nx = weighted_pair
    for name, part in partitions_of(g):
        assert modularity(g, part) == pytest.approx(
            nx.community.modularity(g_nx, part, weight="weight"), abs=1e-12), name
        assert modularity(g, part, weighted=False) == pytest.approx(
            nx.community.modularity(g_nx, part, weight=None), abs=1e-12), name


def test_modularity_known_values():
    # Two disjoint equal cliques split into the cliques: Q = 1 - 2 * (1/2)^2.
    two = Graph.from_edges(nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5)).edges())
    assert modularity(two, [set(range(5)), set(range(5, 10))]) == pytest.approx(0.5)
    assert modularity(two, [set(two)]) == pytest.approx(0.0)
    assert modularity(Graph(range(3)), [{0}, {1}, {2}]) == 0.0  # no edges


def test_planted_blocs_score_higher_than_random_partitions():
    g_nx = nx.planted_partition_graph(4, 15, 0.9, 0.01, seed=0)
    g = Graph.from_edges(g_nx.edges(), nodes=g_nx.nodes)
    planted = modularity(g, g_nx.graph["partition"])
    assert planted > 0.6
    assert all(modularity(g, random_partition(list(g), 4, s)) < 0.1 for s in range(5))


def test_modularity_rejects_non_partitions():
    g = Graph.from_edges([(1, 2), (2, 3)])
    with pytest.raises(ValueError, match="cover every node"):
        modularity(g, [{1, 2}])  # node 3 missing
    with pytest.raises(ValueError, match="cover every node"):
        modularity(g, [{1, 2}, {3, 99}])  # 99 is not in the graph
    with pytest.raises(ValueError, match="more than one"):
        modularity(g, [{1, 2}, {2, 3}])
    with pytest.raises(ValueError, match="non-negative"):
        modularity(Graph.from_edges([(1, 2, -1.0)]), [{1}, {2}])


def test_membership_rejects_overlaps():
    with pytest.raises(ValueError, match="more than one"):
        membership([{1, 2}, {2, 3}])


# ------------------------------------------------------------- ARI / NMI
def random_labelings(seed: int, n: int, k1: int, k2: int):
    rng = random.Random(seed)
    return [rng.randrange(k1) for _ in range(n)], [rng.randrange(k2) for _ in range(n)]


CASES = [(n, k1, k2) for n in (1, 2, 10, 200) for k1 in (1, 2, 5, 30) for k2 in (1, 3, 30)]


@pytest.mark.parametrize("n,k1,k2", CASES)
@pytest.mark.parametrize("seed", range(2))
def test_ari_and_nmi_match_sklearn(seed, n, k1, k2):
    a, b = random_labelings(seed, n, k1, k2)
    assert adjusted_rand_index(a, b) == pytest.approx(adjusted_rand_score(a, b), abs=1e-12)
    assert normalized_mutual_info(a, b) == pytest.approx(
        normalized_mutual_info_score(a, b), abs=1e-12
    )


def test_scores_on_correlated_labelings_match_sklearn():
    # A "party" labeling and a noisy copy of it: the realistic case.
    rng = random.Random(1)
    parties = [rng.choice(["PT", "PL", "PSD", "MDB", "PP"]) for _ in range(300)]
    blocs = [p if rng.random() < 0.8 else rng.choice("ABC") for p in parties]
    assert adjusted_rand_index(parties, blocs) == pytest.approx(adjusted_rand_score(parties, blocs))
    assert normalized_mutual_info(parties, blocs) == pytest.approx(
        normalized_mutual_info_score(parties, blocs)
    )


def test_scores_ignore_label_names():
    a = ["PT", "PT", "PL", "PL", "PSD"]
    b = [7, 7, 3, 3, 9]
    assert adjusted_rand_index(a, b) == 1.0
    assert normalized_mutual_info(a, b) == pytest.approx(1.0)


def test_scores_edge_cases():
    assert adjusted_rand_index([], []) == normalized_mutual_info([], []) == 1.0
    one_group, singletons = [0] * 5, list(range(5))
    assert adjusted_rand_index(one_group, singletons) == pytest.approx(
        adjusted_rand_score(one_group, singletons)
    )
    assert normalized_mutual_info(one_group, singletons) == normalized_mutual_info_score(
        one_group, singletons
    )
    with pytest.raises(ValueError, match="length"):
        adjusted_rand_index([1, 2], [1])


def test_contingency_table_counts_pairs_of_groups():
    table = contingency_table(["a", "a", "b", "b", "b"], [1, 2, 2, 2, 1])
    assert table.tolist() == [[1, 1], [1, 2]]
    assert table.sum() == 5
