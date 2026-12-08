"""Polarization over time: one voting graph per year, compared at equal density.

Modularity depends on the similarity threshold, and the overall level of
agreement changes from year to year (a year of consensual votes has higher
similarities everywhere). Comparing years at one fixed threshold would mix
those two effects. Instead, each year's threshold is chosen so that its graph
has the same *edge density*: the same share of "votes alike" pairs. What
differs between years is then only how those edges are arranged, which is
what modularity measures.

| Author: Pedro Fernandes
| Date: 2026 December 07
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from votegraph.algorithms import label_propagation, modularity
from votegraph.data import deputy_table, vote_matrix
from votegraph.graph import build_threshold_graph
from votegraph.similarity import similarity_matrix


def threshold_for_density(similarity: np.ndarray, density: float) -> float:
    """Return the threshold whose graph has (about) the requested density.

    Parameters
    ----------
    similarity : ndarray of shape (n, n)
        Symmetric similarity matrix; ``NaN`` marks pairs that cannot be
        compared (they never become edges).
    density : float
        Target share of the :math:`n(n-1)/2` possible edges, in ``(0, 1]``.

    Returns
    -------
    float
        The :math:`k`-th largest pair similarity, with
        :math:`k = \\mathrm{round}(\\text{density} \\cdot n(n-1)/2)`. Connecting
        pairs with similarity ``>=`` this value gives exactly :math:`k` edges
        unless there are ties at the threshold; if fewer than :math:`k` pairs
        are comparable, every comparable pair is kept.

    Raises
    ------
    ValueError
        If ``density`` is not in ``(0, 1]`` or no pair is comparable.

    Examples
    --------
    >>> import numpy as np
    >>> s = np.array([[1.0, 0.9, 0.5], [0.9, 1.0, 0.7], [0.5, 0.7, 1.0]])
    >>> threshold_for_density(s, 2 / 3)  # keep the 2 most similar of 3 pairs
    0.7
    """
    if not 0 < density <= 1:
        raise ValueError(f"density must be in (0, 1], got {density}")
    s = np.asarray(similarity, dtype=float)
    n = s.shape[0]
    pairs = s[np.triu_indices(n, k=1)]
    pairs = np.sort(pairs[~np.isnan(pairs)])[::-1]
    if pairs.size == 0:
        raise ValueError("no comparable pairs")
    k = max(1, round(density * n * (n - 1) / 2))
    return float(pairs[min(k, pairs.size) - 1])


def polarization_by_year(
    votes: pd.DataFrame,
    densities: Sequence[float] = (0.33, 0.10),
    seeds: int = 20,
    min_votes: int = 50,
    min_common: int = 50,
    pair: tuple[str, str] = ("PT", "PL"),
    min_bloc: int = 5,
) -> pd.DataFrame:
    """Measure polarization separately for each calendar year.

    For every year: build the vote matrix and similarity from that year's
    roll calls only; for every density, pick the threshold with
    :func:`threshold_for_density`, find blocs with
    :func:`~votegraph.algorithms.label_propagation` (``seeds`` runs) and
    compute the modularity of the blocs and of the parties.

    Parameters
    ----------
    votes : pandas.DataFrame
        Long-format votes from :func:`votegraph.data.load_votes`.
    densities : sequence of float, default (0.33, 0.10)
        Edge densities to compare at. On the full 57th Legislature, 0.33
        corresponds to a threshold of about 0.80 (two blocs) and 0.10 to
        about 0.90 (four blocs).
    seeds : int, default 20
        Label-propagation runs per year and density.
    min_votes, min_common : int, default 50
        Filters as in the main analysis, lower because one year has only
        about 150 to 430 roll calls.
    pair : (str, str), default ("PT", "PL")
        Two parties whose mean agreement is reported: the governing party
        and the main opposition party in the 57th Legislature.
    min_bloc : int, default 5
        Communities with fewer deputies are not counted as blocs.

    Returns
    -------
    pandas.DataFrame
        One row per (year, density) with columns ``year``, ``roll_calls``,
        ``deputies``, ``pair_agreement`` (mean agreement between deputies of
        the two ``pair`` parties; ``NaN`` if one is missing), ``density``,
        ``threshold``, ``blocs_min``, ``blocs_max``, ``q_blocs`` and
        ``q_blocs_sd`` (mean and standard deviation over seeds) and
        ``q_parties``. Years with fewer than two deputies left after the
        filters are skipped.

    Notes
    -----
    The measures answer different questions:

    * ``pair_agreement`` is the *size* of the gap between the two camps.
    * ``q_blocs`` and ``q_parties`` measure *separation*: how cleanly the
      most similar pairs fall inside groups. At equal density, two parties
      that agree on 80% of roll calls but are each internally more cohesive
      are as separated (modularity about 0.5) as two that agree on 20%;
      modularity drops only when the camps overlap, i.e. when many deputies
      vote more like the other side than like their own.

    ``pair_agreement`` and ``q_parties`` do not depend on random seeds, so
    they are the steadier signals. Differences between years also reflect
    what was put to a vote, not only how deputies behaved.
    """
    years = pd.to_datetime(votes["data"]).dt.year
    rows = []
    for year in sorted(years.unique()):
        v = votes[years == year]
        m = vote_matrix(v, min_votes=min_votes)
        ids = m.index.tolist()
        if len(ids) < 2:
            continue
        sim = similarity_matrix(m, "agreement", min_common=min_common)
        party = deputy_table(v).loc[ids, "partido"].to_numpy()
        a, b = party == pair[0], party == pair[1]
        block = sim[np.ix_(a, b)]  # empty, or all NaN, if a party is absent
        pair_agreement = float(np.nanmean(block)) if np.isfinite(block).any() else np.nan
        parties = [[ids[i] for i in np.flatnonzero(party == p)] for p in pd.unique(party)]
        for density in densities:
            threshold = threshold_for_density(sim, density)
            g = build_threshold_graph(sim, ids, threshold)
            runs = [label_propagation(g, seed=s) for s in range(seeds)]
            q = np.array([modularity(g, c, weighted=False) for c in runs])
            blocs = [sum(len(c) >= min_bloc for c in comms) for comms in runs]
            rows.append({
                "year": int(year),
                "roll_calls": m.shape[1],
                "deputies": len(ids),
                "pair_agreement": pair_agreement,
                "density": density,
                "threshold": threshold,
                "blocs_min": min(blocs),
                "blocs_max": max(blocs),
                "q_blocs": float(q.mean()),
                "q_blocs_sd": float(q.std()),
                "q_parties": modularity(g, parties, weighted=False),
            })
    return pd.DataFrame(rows)
