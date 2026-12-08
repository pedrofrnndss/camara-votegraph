"""Comparing two partitions: Adjusted Rand Index and Normalized Mutual Information.

Both scores take two labelings of the same items, here each deputy's
community and each deputy's party, and measure how much they agree,
whatever the label names are. They answer question (a): do the voting blocs
match the parties?

| Author: Pedro Fernandes
| Date: 2026 December 07
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np


def contingency_table(
    labels_true: Sequence[Hashable], labels_pred: Sequence[Hashable]
) -> np.ndarray:
    """Count the items in each pair of groups.

    Parameters
    ----------
    labels_true, labels_pred : sequence of hashable
        Two labelings of the same items, in the same order.

    Returns
    -------
    ndarray of int, shape (k_true, k_pred)
        Entry ``[i, j]`` counts the items in group ``i`` of ``labels_true``
        and group ``j`` of ``labels_pred`` (groups in order of first
        appearance).

    Raises
    ------
    ValueError
        If the two labelings have different lengths.

    Examples
    --------
    >>> contingency_table(["PT", "PT", "PL", "PL"], [0, 0, 0, 1])
    array([[2, 0],
           [1, 1]])
    """
    if len(labels_true) != len(labels_pred):
        raise ValueError(
            f"labelings differ in length: {len(labels_true)} vs {len(labels_pred)}"
        )
    a, ka = _codes(labels_true)
    b, kb = _codes(labels_pred)
    table = np.zeros((ka, kb), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    return table


def _codes(labels: Sequence[Hashable]) -> tuple[np.ndarray, int]:
    """Encode labels as integers 0..k-1 in order of first appearance."""
    seen: dict[Hashable, int] = {}
    codes = [seen.setdefault(x, len(seen)) for x in labels]
    return np.asarray(codes, dtype=np.intp), len(seen)


def _pairs(x: np.ndarray) -> float:
    """Total number of unordered pairs, ``sum(x * (x - 1) / 2)``."""
    x = np.asarray(x, dtype=float)
    return float((x * (x - 1) / 2).sum())


def adjusted_rand_index(
    labels_true: Sequence[Hashable], labels_pred: Sequence[Hashable]
) -> float:
    r"""Adjusted Rand Index between two labelings.

    The Rand index is the share of item pairs on which the two labelings
    agree (both put the pair together, or both put it apart). The adjusted
    version [Hubert1985]_ subtracts what random labelings with the same group
    sizes would score:

    .. math:: \mathrm{ARI} = \frac{\sum_{ij} \binom{n_{ij}}{2} - E}
              {\tfrac12 \left[\sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2}\right] - E},
              \qquad
              E = \frac{\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}}{\binom{n}{2}},

    where :math:`n_{ij}` is the contingency table and :math:`a_i`,
    :math:`b_j` its row and column sums.

    Parameters
    ----------
    labels_true, labels_pred : sequence of hashable
        Two labelings of the same items, in the same order.

    Returns
    -------
    float
        1 for identical partitions (up to renaming), about 0 for unrelated
        ones; it can be negative. Matches
        :func:`sklearn.metrics.adjusted_rand_score`, including returning 1
        when both labelings are trivial in the same way.

    References
    ----------
    .. [Hubert1985] L. Hubert and P. Arabie, "Comparing partitions",
       *Journal of Classification* 2:193-218, 1985.

    Examples
    --------
    >>> adjusted_rand_index([0, 0, 1, 1], ["b", "b", "a", "a"])
    1.0
    >>> round(adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]), 3)
    -0.5
    """
    table = contingency_table(labels_true, labels_pred)
    total = _pairs(np.array([table.sum()]))
    together = _pairs(table)
    rows, cols = _pairs(table.sum(axis=1)), _pairs(table.sum(axis=0))
    expected = rows * cols / total if total else 0.0
    best = (rows + cols) / 2
    if best == expected:  # both labelings trivial (one group, or all singletons)
        return 1.0
    return (together - expected) / (best - expected)


def normalized_mutual_info(
    labels_true: Sequence[Hashable], labels_pred: Sequence[Hashable]
) -> float:
    r"""Normalized Mutual Information between two labelings.

    .. math:: \mathrm{NMI}(A, B) = \frac{I(A; B)}{\tfrac12\,[H(A) + H(B)]}

    :math:`I(A; B)` is how much knowing a deputy's group in one labeling
    tells about their group in the other (in nats); dividing by the mean
    entropy puts it on a 0-1 scale.

    Parameters
    ----------
    labels_true, labels_pred : sequence of hashable
        Two labelings of the same items, in the same order.

    Returns
    -------
    float
        In ``[0, 1]``: 1 for identical partitions, 0 for independent ones.
        Matches :func:`sklearn.metrics.normalized_mutual_info_score` with its
        default arithmetic-mean normalization.

    Notes
    -----
    Unlike ARI, NMI is not corrected for chance: splitting the items into
    many small groups raises it even when the groups are random. Reporting
    both guards against reading too much into either.

    Examples
    --------
    >>> normalized_mutual_info([0, 0, 1, 1], ["b", "b", "a", "a"])
    1.0
    >>> normalized_mutual_info([0, 0, 1, 1], [0, 1, 0, 1])
    0.0
    """
    table = contingency_table(labels_true, labels_pred)
    n = table.sum()
    if n == 0 or table.shape == (1, 1):  # nothing to split: a perfect match
        return 1.0
    p = table / n
    pa, pb = p.sum(axis=1), p.sum(axis=0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum())
    if mi <= 0:
        return 0.0
    h_a = float(-(pa * np.log(pa)).sum())
    h_b = float(-(pb * np.log(pb)).sum())
    return mi / ((h_a + h_b) / 2)
