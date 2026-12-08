"""Node positions for drawing the voting graph: a map of voting agreement.

Used only to *draw* the graph (the dashboard): no result in the analysis
depends on these positions.

| Author: Pedro Fernandes
| Date: 2026 December 07
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from votegraph.graph import Node


def classical_mds(similarity: np.ndarray, dims: int = 2) -> tuple[np.ndarray, np.ndarray]:
    r"""Classical multidimensional scaling of a similarity matrix.

    Places the items in ``dims`` dimensions so that the distance between two
    of them approximates their dissimilarity :math:`d_{ij} = 1 - s_{ij}`
    (Torgerson's method [Torgerson1952]_). With :math:`D^{(2)}` the matrix of
    squared dissimilarities and :math:`J = I - \tfrac1n \mathbf{1}\mathbf{1}^T`
    the centring matrix,

    .. math:: B = -\tfrac12 \, J D^{(2)} J,

    and the coordinates are the top ``dims`` eigenvectors of :math:`B`, each
    scaled by the square root of its eigenvalue. The first axis is the
    direction along which the items differ most: in the voting data, the
    government-opposition divide.

    Parameters
    ----------
    similarity : ndarray of shape (n, n)
        Symmetric similarity matrix with values in ``[0, 1]``; ``NaN`` marks
        pairs that cannot be compared.
    dims : int, default 2

    Returns
    -------
    coords : ndarray of shape (n, dims)
        Centred on the origin. Distances are on the scale of :math:`d`.
    explained : ndarray of shape (dims,)
        Share of the total (positive) variance along each axis.

    Notes
    -----
    Uncomparable pairs get the mean dissimilarity of the comparable ones, a
    neutral guess; with the default filters about 6% of deputy pairs are
    filled this way. The eigendecomposition of the dense :math:`n \times n`
    matrix costs :math:`O(n^3)`: well under a second for ~600 deputies. If
    the dissimilarities are not exactly Euclidean, :math:`B` has negative
    eigenvalues; they only appear past the first axes and are left out.
    The sign of each axis is arbitrary.

    References
    ----------
    .. [Torgerson1952] W. S. Torgerson, "Multidimensional scaling: I. Theory
       and method", *Psychometrika* 17(4):401-419, 1952.

    Examples
    --------
    Dissimilarities 0.1, 0.7 and 0.8 fit exactly on a line, so the first
    axis holds all the variance and reproduces them:

    >>> s = np.array([[1.0, 0.9, 0.2], [0.9, 1.0, 0.3], [0.2, 0.3, 1.0]])
    >>> coords, explained = classical_mds(s)
    >>> explained.round(2)
    array([1., 0.])
    >>> x = coords[:, 0]
    >>> [round(abs(float(x[i] - x[j])), 2) for i, j in [(0, 1), (1, 2), (0, 2)]]
    [0.1, 0.7, 0.8]
    """
    s = np.asarray(similarity, dtype=float)
    n = s.shape[0]
    if s.shape != (n, n):
        raise ValueError(f"similarity must be square, got shape {s.shape}")
    if not 1 <= dims <= n:
        raise ValueError(f"dims must be in [1, {n}], got {dims}")
    d = 1.0 - s
    off = ~np.eye(n, dtype=bool)
    known = off & ~np.isnan(d)
    fill = d[known].mean() if known.any() else 0.0
    d = np.where(np.isnan(d), fill, d)
    np.fill_diagonal(d, 0.0)

    d2 = d**2
    # J D2 J, written as double centring: subtract row and column means, add the grand mean.
    b = -0.5 * (d2 - d2.mean(axis=0) - d2.mean(axis=1)[:, None] + d2.mean())
    vals, vecs = np.linalg.eigh((b + b.T) / 2)  # ascending; symmetrize against rounding
    top = np.argsort(vals)[::-1][:dims]
    lam = np.clip(vals[top], 0.0, None)
    coords = vecs[:, top] * np.sqrt(lam)
    total = vals[vals > 0].sum()
    explained = lam / total if total > 0 else np.zeros(dims)
    return coords, explained


def mds_layout(
    similarity: np.ndarray, nodes: Sequence[Node]
) -> dict[Node, tuple[float, float]]:
    """Two-dimensional :func:`classical_mds` positions, keyed by node.

    Parameters
    ----------
    similarity : ndarray of shape (n, n)
    nodes : sequence
        The node for each row of ``similarity``.

    Returns
    -------
    dict
        ``{node: (x, y)}``, scaled so the larger coordinate range spans
        ``[-1, 1]`` (both axes by the same factor, so distances stay
        comparable). The positions depend only on the similarities, not on
        any threshold.

    Examples
    --------
    >>> s = np.array([[1.0, 0.9, 0.2], [0.9, 1.0, 0.3], [0.2, 0.3, 1.0]])
    >>> sorted(mds_layout(s, ["a", "b", "c"]))
    ['a', 'b', 'c']
    """
    if len(nodes) != np.shape(similarity)[0]:
        raise ValueError(f"{len(nodes)} nodes for {np.shape(similarity)[0]} rows")
    if len(nodes) < 2:
        return {v: (0.0, 0.0) for v in nodes}
    coords, _ = classical_mds(similarity, dims=2)
    scale = np.abs(coords).max()
    if scale > 0:
        coords = coords / scale
    return {v: (float(x), float(y)) for v, (x, y) in zip(nodes, coords)}
