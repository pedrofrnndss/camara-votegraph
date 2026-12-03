r"""Pairwise voting similarity between deputies.

Two measures are provided, both computed only over the roll calls in which
**both** deputies cast a vote (absences are ignored, not counted as
disagreement):

Agreement rate (default)
    .. math:: s_{ij} = \frac{\#\{k : x_{ik} = x_{jk}\}}{\#\{k : x_{ik}, x_{jk}
              \text{ both present}\}}

    Interpretable: ``0.9`` means "voted the same way 90% of the time".

Cosine similarity
    .. math:: s_{ij} = \frac{\sum_k x_{ik} x_{jk}}{\sqrt{\sum_k x_{ik}^2}
              \sqrt{\sum_k x_{jk}^2}}

    with sums over co-present roll calls. Ranges in ``[-1, 1]``, so blocs
    that vote *against* each other get negative similarity.

Pairs that shared fewer than ``min_common`` roll calls get ``NaN`` (too little
evidence), which :func:`votegraph.graph.build_threshold_graph` never connects.
Both are computed with matrix products, i.e. ``O(n^2 k)`` but vectorised.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_array(votes: np.ndarray | pd.DataFrame) -> np.ndarray:
    x = votes.to_numpy(dtype=float) if isinstance(votes, pd.DataFrame) else np.asarray(votes, float)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D deputies x roll-calls matrix, got shape {x.shape}")
    return x


def _matmul_t(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``a @ b.T`` for finite inputs.

    Some BLAS builds (e.g. Apple Accelerate with NumPy 2.x) emit spurious
    floating-point warnings from ``matmul`` on perfectly finite data; the
    inputs here never contain NaN/inf, so those warnings are suppressed.
    """
    with np.errstate(all="ignore"):
        return a @ b.T


def co_presence(votes: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Count roll calls in which both deputies voted.

    Parameters
    ----------
    votes : array_like of shape (n_deputies, n_rollcalls)
        Encoded votes, ``NaN`` for absent.

    Returns
    -------
    ndarray of int, shape (n, n)
        ``c[i, j]`` = number of roll calls where ``i`` and ``j`` both voted;
        the diagonal is each deputy's own vote count.
    """
    present = (~np.isnan(_as_array(votes))).astype(np.int64)
    return _matmul_t(present, present)


def agreement_matrix(votes: np.ndarray | pd.DataFrame, min_common: int = 1) -> np.ndarray:
    """Fraction of co-present roll calls in which two deputies voted identically.

    Parameters
    ----------
    votes : array_like of shape (n_deputies, n_rollcalls)
        Encoded votes (any finite values, e.g. ``1/-1/0``), ``NaN`` = absent.
    min_common : int, default 1
        Minimum shared roll calls for a pair to get a value; below it the
        entry is ``NaN``.

    Returns
    -------
    ndarray of float, shape (n, n)
        Symmetric, values in ``[0, 1]``; diagonal is 1 for anyone who voted.

    Examples
    --------
    >>> x = np.array([[1, 1, -1], [1, -1, -1], [np.nan, 1, -1]])
    >>> agreement_matrix(x).round(2)
    array([[1.  , 0.67, 1.  ],
           [0.67, 1.  , 0.5 ],
           [1.  , 0.5 , 1.  ]])
    """
    x = _as_array(votes)
    agree = np.zeros((x.shape[0], x.shape[0]), dtype=np.int64)
    # One indicator matrix per distinct vote value: I_c[i, k] = 1 iff x[i, k] == c.
    # (I_c @ I_c.T)[i, j] counts roll calls where both chose c.
    for c in np.unique(x[~np.isnan(x)]):
        ind = (x == c).astype(np.int64)
        agree += _matmul_t(ind, ind)
    common = co_presence(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = agree / common
    sim[common < max(min_common, 1)] = np.nan
    return sim


def cosine_matrix(votes: np.ndarray | pd.DataFrame, min_common: int = 1) -> np.ndarray:
    """Cosine similarity over co-present roll calls.

    Parameters
    ----------
    votes : array_like of shape (n_deputies, n_rollcalls)
        Encoded votes, ``NaN`` = absent.
    min_common : int, default 1
        As in :func:`agreement_matrix`.

    Returns
    -------
    ndarray of float, shape (n, n)
        Symmetric, values in ``[-1, 1]``; ``NaN`` where undefined (too few
        common votes, or one deputy only abstained on the shared votes).

    Notes
    -----
    The norms are restricted to the *shared* roll calls, so the value for a
    pair does not depend on votes only one of them attended:
    ``num = X0 @ X0.T``, ``norm2[i, j] = (X0**2) @ P.T`` where ``X0`` is the
    matrix with ``NaN -> 0`` and ``P`` the presence mask.

    Examples
    --------
    >>> x = np.array([[1, 1], [-1, -1], [1, np.nan]])
    >>> cosine_matrix(x).round(2)
    array([[ 1., -1.,  1.],
           [-1.,  1., -1.],
           [ 1., -1.,  1.]])
    """
    x = _as_array(votes)
    present = (~np.isnan(x)).astype(float)
    x0 = np.nan_to_num(x, nan=0.0)
    num = _matmul_t(x0, x0)
    sq = _matmul_t(x0**2, present)  # sq[i, j] = sum_k x_ik^2 over k where j present
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = num / np.sqrt(sq * sq.T)
    sim[(co_presence(x) < max(min_common, 1)) | ~np.isfinite(sim)] = np.nan
    return np.clip(sim, -1.0, 1.0, out=sim, where=~np.isnan(sim))


def similarity_matrix(
    votes: np.ndarray | pd.DataFrame, method: str = "agreement", min_common: int = 1
) -> np.ndarray:
    """Dispatch to :func:`agreement_matrix` or :func:`cosine_matrix`.

    Parameters
    ----------
    votes : array_like of shape (n_deputies, n_rollcalls)
    method : {"agreement", "cosine"}, default "agreement"
    min_common : int, default 1

    Returns
    -------
    ndarray of float, shape (n, n)
    """
    funcs = {"agreement": agreement_matrix, "cosine": cosine_matrix}
    if method not in funcs:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(funcs)}")
    return funcs[method](votes, min_common=min_common)
