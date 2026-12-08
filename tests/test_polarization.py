"""Per-year polarization: density-matched thresholds and synthetic scenarios."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from votegraph.graph import build_threshold_graph
from votegraph.polarization import polarization_by_year, threshold_for_density

FLIP = {"Sim": "Não", "Não": "Sim"}


# ------------------------------------------------------ density threshold
def random_similarity(n: int, seed: int, nan_share: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = rng.random((n, n))
    s = (s + s.T) / 2
    np.fill_diagonal(s, 1.0)
    if nan_share:
        mask = np.triu(rng.random((n, n)) < nan_share, k=1)
        s[mask | mask.T] = np.nan
    return s


@pytest.mark.parametrize("density", [0.05, 0.2, 0.33, 0.5, 1.0])
@pytest.mark.parametrize("seed", range(3))
def test_threshold_gives_the_requested_number_of_edges(density, seed):
    n = 40
    s = random_similarity(n, seed)
    g = build_threshold_graph(s, list(range(n)), threshold_for_density(s, density))
    assert g.number_of_edges() == max(1, round(density * n * (n - 1) / 2))


def test_threshold_ignores_pairs_that_cannot_be_compared():
    n = 30
    s = random_similarity(n, 0, nan_share=0.5)
    comparable = int((~np.isnan(s[np.triu_indices(n, 1)])).sum())
    g = build_threshold_graph(s, list(range(n)), threshold_for_density(s, 0.2))
    assert g.number_of_edges() == round(0.2 * n * (n - 1) / 2)
    # Asking for more edges than comparable pairs keeps all comparable pairs.
    g_all = build_threshold_graph(s, list(range(n)), threshold_for_density(s, 1.0))
    assert g_all.number_of_edges() == comparable


def test_threshold_rejects_bad_input():
    s = random_similarity(5, 0)
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match="density"):
            threshold_for_density(s, bad)
    with pytest.raises(ValueError, match="comparable"):
        threshold_for_density(np.full((3, 3), np.nan), 0.5)


# ------------------------------------------------------- by-year analysis
def two_party_year(year: int, same_side: float, n_rollcalls: int, rng: random.Random):
    """Parties AAA and BBB (12 deputies each) take the same side on a share
    ``same_side`` of roll calls; each deputy follows the party line 90% of
    the time."""
    rows = []
    for r in range(n_rollcalls):
        a = rng.choice(["Sim", "Não"])
        line = {"AAA": a, "BBB": a if rng.random() < same_side else FLIP[a]}
        for party, deputies in (("AAA", range(1, 13)), ("BBB", range(13, 25))):
            for d in deputies:
                vote = line[party] if rng.random() < 0.9 else FLIP[line[party]]
                rows.append((f"{year}-{r}", f"{year}-03-{1 + r % 28:02d}", d, f"Dep {d}",
                             party, "SP", vote))
    return rows


@pytest.fixture(scope="module")
def consensus_then_polarized() -> pd.DataFrame:
    rng = random.Random(0)
    rows = (two_party_year(2023, 0.97, 120, rng)   # parties agree on almost everything
            + two_party_year(2024, 0.2, 120, rng)  # parties mostly disagree
            + two_party_year(2025, 0.5, 10, rng))  # too few roll calls: skipped
    return pd.DataFrame(rows, columns=["votacao_id", "data", "deputado_id", "nome",
                                       "partido", "uf", "voto"])


def test_polarized_year_scores_higher(consensus_then_polarized):
    df = polarization_by_year(consensus_then_polarized, densities=(0.33,), seeds=5,
                              pair=("AAA", "BBB")).set_index("year")
    assert df.index.tolist() == [2023, 2024]  # 2025 has < 50 votes per deputy
    assert df.loc[2024, "pair_agreement"] < df.loc[2023, "pair_agreement"] - 0.3
    assert df.loc[2024, "q_parties"] > df.loc[2023, "q_parties"] + 0.2
    assert df.loc[2024, "q_blocs"] > df.loc[2023, "q_blocs"] + 0.2
    # Two parties that disagree: label propagation finds exactly them.
    assert df.loc[2024, "blocs_min"] == df.loc[2024, "blocs_max"] == 2
    assert df.loc[2024, "q_blocs"] == pytest.approx(df.loc[2024, "q_parties"])


def test_modularity_measures_separation_not_the_size_of_the_gap():
    # Parties that agree on 80% of roll calls are still cleanly separated
    # (every deputy is closer to their own party), so at equal density the
    # modularity is the same as for parties that agree on 20%; only the
    # pair agreement tells the two years apart.
    rng = random.Random(0)
    rows = two_party_year(2023, 0.8, 120, rng) + two_party_year(2024, 0.2, 120, rng)
    votes = pd.DataFrame(rows, columns=["votacao_id", "data", "deputado_id", "nome",
                                        "partido", "uf", "voto"])
    df = polarization_by_year(votes, densities=(0.33,), seeds=3,
                              pair=("AAA", "BBB")).set_index("year")
    assert df.loc[2023, "q_parties"] == pytest.approx(df.loc[2024, "q_parties"], abs=0.01)
    assert df.loc[2023, "pair_agreement"] > df.loc[2024, "pair_agreement"] + 0.3


def test_by_year_table_shape(consensus_then_polarized):
    df = polarization_by_year(consensus_then_polarized, densities=(0.33, 0.1), seeds=2)
    assert len(df) == 2 * 2  # two usable years x two densities
    assert set(df.columns) >= {"year", "roll_calls", "deputies", "pair_agreement", "density",
                               "threshold", "blocs_min", "blocs_max", "q_blocs",
                               "q_blocs_sd", "q_parties"}
    assert df["pair_agreement"].isna().all()  # default pair (PT, PL) is absent
    assert (df["roll_calls"] == 120).all() and (df["deputies"] == 24).all()
