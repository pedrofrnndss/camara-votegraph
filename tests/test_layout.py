"""Classical MDS layout: exact recovery of planar points, NaN handling, edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from votegraph.layout import classical_mds, mds_layout


def _dist(xy: np.ndarray) -> np.ndarray:
    return np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)


@pytest.mark.parametrize("seed", range(3))
def test_recovers_points_in_the_plane(seed):
    # Points in 2-D give Euclidean dissimilarities: MDS must reproduce every
    # distance exactly (positions only up to rotation and reflection).
    xy = np.random.default_rng(seed).random((30, 2)) * 0.5
    sim = 1 - _dist(xy)
    coords, explained = classical_mds(sim)
    assert np.allclose(_dist(coords), _dist(xy), atol=1e-9)
    assert explained.sum() == pytest.approx(1.0)
    assert explained[0] >= explained[1]
    assert np.allclose(coords.mean(axis=0), 0, atol=1e-12)


def test_first_axis_separates_two_camps():
    # Two camps: 0.9 agreement inside, 0.3 across.
    camp = np.repeat([0, 1], 10)
    sim = np.where(camp[:, None] == camp[None, :], 0.9, 0.3)
    np.fill_diagonal(sim, 1.0)
    x = classical_mds(sim, dims=1)[0][:, 0]
    side = np.sign(x)
    assert (side[camp == 0] == side[0]).all() and (side[camp == 1] == -side[0]).all()


def test_nan_pairs_get_the_mean_dissimilarity():
    xy = np.random.default_rng(5).random((12, 2)) * 0.5
    sim = 1 - _dist(xy)
    sim[0, 1] = sim[1, 0] = np.nan
    filled = sim.copy()
    off = ~np.eye(12, dtype=bool) & ~np.isnan(sim)
    filled[0, 1] = filled[1, 0] = 1 - (1 - sim[off]).mean()
    assert np.allclose(_dist(classical_mds(sim)[0]), _dist(classical_mds(filled)[0]))


def test_layout_keys_scale_and_determinism():
    xy = np.random.default_rng(1).random((20, 2)) * 0.5
    sim = 1 - _dist(xy)
    nodes = [f"d{i}" for i in range(20)]
    pos = mds_layout(sim, nodes)
    assert list(pos) == nodes and pos == mds_layout(sim, nodes)
    arr = np.array(list(pos.values()))
    assert np.abs(arr).max() == pytest.approx(1.0)
    # one common scale factor: distance ratios are kept
    d_in, d_out = _dist(xy), _dist(arr)
    ratio = d_out[np.triu_indices(20, 1)] / d_in[np.triu_indices(20, 1)]
    assert np.allclose(ratio, ratio[0])


def test_small_and_invalid_inputs():
    assert mds_layout(np.ones((0, 0)), []) == {}
    assert mds_layout(np.ones((1, 1)), ["a"]) == {"a": (0.0, 0.0)}
    pos = mds_layout(np.array([[1.0, 0.4], [0.4, 1.0]]), ["a", "b"])
    assert pos["a"][0] == pytest.approx(-pos["b"][0]) and abs(pos["a"][0]) == pytest.approx(1)
    with pytest.raises(ValueError):
        mds_layout(np.ones((2, 2)), ["a"])
    with pytest.raises(ValueError):
        classical_mds(np.ones((2, 3)))
    with pytest.raises(ValueError):
        classical_mds(np.ones((2, 2)), dims=3)
