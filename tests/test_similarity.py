"""Similarity matrices vs. brute-force pairwise loops."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from votegraph.data import deputy_table, vote_matrix
from votegraph.similarity import (
    agreement_matrix,
    co_presence,
    cosine_matrix,
    similarity_matrix,
)


def _random_votes(n=25, k=80, p_absent=0.3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.choice([1.0, -1.0, 0.0], size=(n, k), p=[0.45, 0.45, 0.10])
    x[rng.random((n, k)) < p_absent] = np.nan
    return x


def _brute_agreement(x, min_common):
    n = x.shape[0]
    out = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            both = ~np.isnan(x[i]) & ~np.isnan(x[j])
            if both.sum() >= max(min_common, 1):
                out[i, j] = np.mean(x[i, both] == x[j, both])
    return out


def _brute_cosine(x, min_common):
    n = x.shape[0]
    out = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            both = ~np.isnan(x[i]) & ~np.isnan(x[j])
            a, b = x[i, both], x[j, both]
            den = np.linalg.norm(a) * np.linalg.norm(b)
            if both.sum() >= max(min_common, 1) and den > 0:
                out[i, j] = a @ b / den
    return out


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("min_common", [0, 1, 40])
def test_agreement_matches_brute_force(seed, min_common):
    x = _random_votes(seed=seed)
    np.testing.assert_allclose(agreement_matrix(x, min_common), _brute_agreement(x, min_common))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("min_common", [1, 40])
def test_cosine_matches_brute_force(seed, min_common):
    x = _random_votes(seed=seed)
    np.testing.assert_allclose(cosine_matrix(x, min_common), _brute_cosine(x, min_common),
                               atol=1e-12)


def test_properties():
    x = _random_votes(seed=7)
    for sim in (agreement_matrix(x), cosine_matrix(x)):
        np.testing.assert_allclose(sim, sim.T)
    a = agreement_matrix(x)
    assert np.nanmin(a) >= 0 and np.nanmax(a) <= 1
    assert np.allclose(np.diag(a), 1.0)


def test_identical_and_opposite_voters():
    x = np.array([[1, -1, 1, 1], [1, -1, 1, 1], [-1, 1, -1, -1]], dtype=float)
    a, c = agreement_matrix(x), cosine_matrix(x)
    assert a[0, 1] == 1 and a[0, 2] == 0
    assert c[0, 1] == pytest.approx(1) and c[0, 2] == pytest.approx(-1)


def test_co_presence_counts():
    x = np.array([[1, np.nan, 1], [np.nan, np.nan, -1]])
    assert co_presence(x).tolist() == [[2, 1], [1, 1]]


def test_dispatch_and_dataframe_input():
    x = _random_votes(n=5, k=10)
    df = pd.DataFrame(x)
    np.testing.assert_allclose(similarity_matrix(df, "agreement"), agreement_matrix(x))
    with pytest.raises(ValueError):
        similarity_matrix(x, "jaccard")
    with pytest.raises(ValueError):
        agreement_matrix(np.ones(3))


# ------------------------------------------------------------ data shaping
@pytest.fixture
def long_votes():
    return pd.DataFrame({
        "votacao_id": ["v1", "v1", "v1", "v2", "v2", "v3"],
        "data": ["2023-03-01"] * 3 + ["2023-04-01"] * 2 + ["2023-05-01"],
        "deputado_id": [1, 2, 3, 1, 2, 1],
        "nome": ["Ana", "Bia", "Caio", "Ana", "Bia", "Ana"],
        "partido": ["PT", "PL", "PT", "PSB", "PL", "PSB"],
        "uf": ["SP", "RJ", "BA", "SP", "RJ", "SP"],
        "voto": ["Sim", "Não", "Artigo 17", "Obstrução", "Abstenção", "Sim"],
    })


def test_vote_matrix_encoding(long_votes):
    m = vote_matrix(long_votes)
    assert m.index.tolist() == [1, 2, 3] and m.columns.tolist() == ["v1", "v2", "v3"]
    assert m.loc[1].tolist() == [1.0, -1.0, 1.0]  # Obstrução counts as "Não"
    assert m.loc[2, "v2"] == 0.0  # Abstenção
    assert np.isnan(m.loc[3, "v1"])  # Artigo 17 (Speaker) -> missing
    assert vote_matrix(long_votes, min_votes=2).index.tolist() == [1, 2]


def test_deputy_table_modal_and_last_party(long_votes):
    t = deputy_table(long_votes)
    assert t.loc[1, "partido"] == "PSB" and t.loc[1, "partido_ultimo"] == "PSB"
    assert t.loc[1, "n_partidos"] == 2 and t.loc[1, "n_votos"] == 3
    assert t.loc[2, "nome"] == "Bia"
