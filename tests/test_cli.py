"""Command-line report on synthetic votes (no network, no real data)."""

from __future__ import annotations

import pytest

from votegraph.cli import build_report, main

def test_report_has_every_section_and_finds_the_parties(synthetic_votes):
    report = build_report(synthetic_votes, threshold=0.85)
    for section in ("GRAPH", "TOP 10 BY DEGREE", "TOP 10 BY BETWEENNESS",
                    "TOP 10 BY PAGERANK", "COMMUNITIES", "Modularity",
                    "THRESHOLD SWEEP: GRAPH", "THRESHOLD SWEEP: BLOCS",
                    "POLARIZATION BY YEAR"):
        assert section in report
    assert "kept (>= 100 votes): 24" in report
    # Within-party agreement is ~0.9 and across parties <= ~0.7, so at 0.85
    # the three parties are the three blocs, whatever the seed.
    assert "Blocs (>= 5 deputies) : 3 depending" in report
    assert "ARI 1.000 +/- 0.000" in report


def test_report_rejects_too_strict_filters(synthetic_votes):
    with pytest.raises(ValueError, match="lower --min-votes"):
        build_report(synthetic_votes, threshold=0.85, min_votes=10_000)


def test_main_report_reads_votes_csv(tmp_path, capsys, synthetic_votes):
    synthetic_votes.to_csv(tmp_path / "votes.csv", index=False)
    assert main(["report", "--data", str(tmp_path), "--threshold", "0.85", "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "WHO REALLY VOTES TOGETHER?" in out
    assert "TOP 3 BY BETWEENNESS" in out


@pytest.mark.parametrize("command", ["report", "dashboard"])
def test_main_without_data_exits_with_hint(tmp_path, command):
    with pytest.raises(SystemExit):
        main([command, "--data", str(tmp_path)])
