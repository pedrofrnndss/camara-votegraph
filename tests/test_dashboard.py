"""Dashboard data, figures and page rendering on synthetic votes (no browser)."""

from __future__ import annotations

import pytest

pytest.importorskip("plotly")
pytest.importorskip("dash")

from votegraph.dashboard import (  # noqa: E402
    CARDS,
    OTHER_GROUP,
    DashboardData,
    cohesion_figure,
    create_app,
    heatmap_figure,
    is_loopback,
    network_figure,
    party_group,
    render_page,
    year_figures,
)


@pytest.fixture(scope="module")
def data(synthetic_votes) -> DashboardData:
    return DashboardData(synthetic_votes, seeds=3)


def test_party_groups():
    assert party_group("PL") == "PL"
    assert party_group("MDB").startswith("Centrão")
    assert party_group("AAA") == OTHER_GROUP


def test_data_at_threshold_is_cached_and_complete(data):
    res = data.at(0.85)
    assert data.at(0.85) is res
    assert len(res["table"]) == len(data.ids) == 24
    s = res["summary"]
    assert s["deputies"] == 24 and s["blocs"] == (3, 3)
    assert s["ari"] == pytest.approx(1.0)  # the three parties are the three blocs
    assert s["q_blocs"] == pytest.approx(s["q_parties"])
    assert set(data.pos) == set(data.ids)


def test_party_bloc_counts_add_up(data):
    counts = data.party_bloc_counts(0.85)
    assert counts.sum(axis=1).tolist() == [8, 8, 8]
    assert (counts.max(axis=1) == 8).all()  # each party sits in one bloc


def test_cohesion_is_sorted_and_high_for_disciplined_parties(data):
    c = data.cohesion
    assert c["cohesion"].is_monotonic_decreasing
    assert (c["cohesion"] > 0.85).all()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_figures_build(data, theme):
    net = network_figure(data, 0.85, "betweenness", None, theme)
    assert [t.name for t in net.data][1:] == [OTHER_GROUP]  # synthetic parties are "other"
    hi = network_figure(data, 0.85, "degree", "AAA", theme)
    assert [t.name for t in hi.data][1:] == ["Other deputies", "AAA"]
    heat = heatmap_figure(data, 0.85, theme)
    assert len(heat.layout.annotations) == 3  # one full cell per party
    cohesion_figure(data, theme)
    gap, mod = year_figures(data, theme)
    assert list(gap.data[0].x) == [2024]
    assert [t.name for t in mod.data] == ["Blocs", "Parties"]


def test_year_figures_without_the_year_table(synthetic_votes):
    d = DashboardData(synthetic_votes, seeds=2, by_year=False)
    gap, mod = year_figures(d)
    assert len(gap.data[0].x) == 0


def test_render_page_matches_the_callback_outputs(data):
    app = create_app(data)
    out = render_page(data, 0.85, "pagerank", "BBB", "dark")
    callback = next(iter(app.callback_map.values()))
    assert len(out) == len(callback["output"]) == 16 + len(CARDS)
    page_style, stats, *_ = out
    assert page_style["background"] == "#0b0b0b"
    assert len(stats) == 7
    records = out[3]
    assert len(records) == 24 and {"deputy", "pagerank", "bloc"} <= set(records[0])


@pytest.mark.parametrize("host, local", [("127.0.0.1", True), ("localhost", True), ("::1", True),
                                         ("0.0.0.0", False), ("192.168.0.10", False),
                                         ("example.org", False)])
def test_is_loopback(host, local):
    assert is_loopback(host) is local
