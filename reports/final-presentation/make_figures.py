"""
make_figures.py
====================================
Regenerate every figure and number used in the final presentation.

Run from the repository root after ``votegraph fetch --legislatura 57``::

    python reports/final-presentation/make_figures.py
    python reports/final-presentation/make_figures.py --dashboard   # + screenshot

``--dashboard`` also captures the dashboard: start ``votegraph dashboard``
first; the screenshot is taken with headless Google Chrome (set ``CHROME`` to
its path if it is not in the default macOS location).

Outputs (next to this file):

* ``figures/*.pdf``            vector figures included by ``slides.tex``
* ``figures/dashboard.png``    screenshot of the dashboard's network view
* ``generated/numbers.tex``    LaTeX macros with every number on the slides

| Author: Pedro Fernandes
| Date: 2026 December 07
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from votegraph.algorithms import (  # noqa: E402
    adjusted_rand_index,
    betweenness_centrality,
    degree_centrality,
    label_propagation,
    membership,
    modularity,
)
from votegraph.cli import LPA_SEEDS, MIN_BLOC, MIN_COMMON, MIN_VOTES  # noqa: E402
from votegraph.dashboard import GROUPS, OTHER_GROUP, party_group  # noqa: E402
from votegraph.data import deputy_table, load_votes, vote_matrix  # noqa: E402
from votegraph.graph import build_threshold_graph  # noqa: E402
from votegraph.layout import classical_mds, mds_layout  # noqa: E402
from votegraph.polarization import polarization_by_year  # noqa: E402
from votegraph.similarity import similarity_matrix  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)  # Avenir's style-bit warnings

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
GEN = HERE / "generated"

MAP_THRESHOLD = 0.85   # the working threshold (graph, bridges)
BLOC_THRESHOLDS = (0.80, 0.90)  # two blocs / four blocs
SWEEP = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
MIN_PARTY = 8          # parties shown in the heatmap
TOP_BRIDGES = 8
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
URL = "http://127.0.0.1:8050/"
# The network card in a 1440 x 1000 window at 2x (pixels of the screenshot).
CARD_BOX = (70, 556, 2810, 1818)

# ---- palette: same reference instance as the dashboard and Report 2 (light)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
GRID, AXIS, OTHER = "#e7e7e7", "#c2c2c2", "#b8b8b8"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
GROUP_COLOR = {name: c for (name, _), c in zip(GROUPS, (BLUE, ORANGE, AQUA))}
GROUP_COLOR[OTHER_GROUP] = OTHER
CENTRAO = GROUPS[2][1]

plt.rcParams.update({
    "font.family": "Avenir Next",  # the slides' typeface (macOS)
    "font.size": 7.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 8,
    "axes.titleweight": "demibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.labelcolor": INK2,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def _save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def _tex(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def _runs(graph, seeds: int) -> list[list[set]]:
    return [label_propagation(graph, seed=s) for s in range(seeds)]


def _bloc_name(members: list[str]) -> str:
    """Name a bloc after its leading party, or "Centrão" if that party is one."""
    party, n = Counter(members).most_common(1)[0]
    if party in CENTRAO:
        return "Centrão"
    return party if n / len(members) >= 0.8 else f"{party}-led"


def title_map(ids, parties, pos) -> None:
    """Every deputy on the agreement map, coloured by party group (no edges)."""
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    groups = np.array([party_group(p) for p in parties])
    xy = np.array([pos[v] for v in ids])
    for name in [OTHER_GROUP] + [g for g, _ in GROUPS]:
        m = groups == name
        ax.scatter(xy[m, 0], xy[m, 1], s=11, color=GROUP_COLOR[name], linewidths=0.6,
                   edgecolors="white", zorder=2 if name != OTHER_GROUP else 1)
    ax.set_aspect("equal")
    ax.axis("off")
    _save(fig, "title_map")


def blocs_heatmap(parties, labels, names) -> None:
    """Share of each party's deputies in each bloc, blocs ordered left to right."""
    df = pd.DataFrame({"party": parties, "bloc": [names.get(b, "Small or\nisolated")
                                                   for b in labels]})
    counts = pd.crosstab(df["party"], df["bloc"])
    counts = counts[counts.sum(axis=1) >= MIN_PARTY]
    order = [n for n in ("PSOL", "PT-led", "Centrão", "PL-led") if n in counts.columns]
    order += [c for c in counts.columns if c not in order and not c.startswith("Small")]
    order += [c for c in counts.columns if c.startswith("Small")]
    counts = counts[order]
    share = counts.div(counts.sum(axis=1), axis=0)
    # rows: grouped by the bloc holding most of the party, then by size
    main = share.to_numpy().argmax(axis=1)
    rows = sorted(range(len(share)), key=lambda i: (main[i], -counts.iloc[i].sum()))
    counts, share = counts.iloc[rows], share.iloc[rows]

    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(share.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            if share.iat[i, j] >= 0.10:
                ax.text(j, i, int(counts.iat[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if share.iat[i, j] > 0.55 else INK)
    ax.set_xticks(range(share.shape[1]), share.columns, fontsize=7)
    ax.set_yticks(range(share.shape[0]), share.index, fontsize=6.5)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, share.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, share.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "blocs_heatmap")


def bridges_chart(table: pd.DataFrame) -> None:
    """Top deputies by betweenness, coloured by party group."""
    top = table.nlargest(TOP_BRIDGES, "betweenness").iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.1, 1.95))
    colors = [GROUP_COLOR[party_group(p)] for p in top["party"]]
    ax.barh(range(len(top)), top["betweenness"], color=colors, height=0.62)
    ax.set_axisbelow(True)
    ax.set_yticks(range(len(top)), [f"{n} ({p}-{u})" for n, p, u in
                                    zip(top["name"], top["party"], top["uf"])], fontsize=7)
    for i, b in enumerate(top["betweenness"]):
        ax.text(b + 0.002, i, f"{b:.3f}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, top["betweenness"].max() * 1.22)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("betweenness (share of shortest paths)", fontsize=6.5)
    seen = list(dict.fromkeys(party_group(p) for p in top["party"][::-1]))
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in seen]
    short = {g: g.split(":")[0] for g in seen}
    ax.legend(handles, [short[g] for g in seen], loc="lower right", fontsize=6.5,
              handlelength=0.9, handleheight=0.9, borderaxespad=0.1)
    _save(fig, "bridges")


def modularity_chart(sweep: pd.DataFrame) -> None:
    """Modularity of the blocs vs. of the parties across thresholds."""
    fig, ax = plt.subplots(figsize=(2.6, 1.5))
    for col, color, label in (("q_blocs", BLUE, "Voting blocs"), ("q_parties", ORANGE, "Parties")):
        ax.plot(sweep["threshold"], sweep[col], color=color, lw=2, marker="o", ms=4.5,
                mec="white", mew=1.2, zorder=3)
        ax.annotate(label, (sweep["threshold"].iloc[-1], sweep[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK)
    ax.set_xlim(sweep["threshold"].min() - 0.02, sweep["threshold"].max() + 0.07)
    ax.set_ylim(0, None)
    ax.set_xticks(sweep["threshold"])
    ax.set_title("Modularity by similarity threshold", fontsize=7.5)
    _save(fig, "modularity_sweep")


def gap_chart(years: pd.DataFrame) -> None:
    """Mean PT-PL agreement per year."""
    fig, ax = plt.subplots(figsize=(2.6, 1.5))
    ax.plot(years["year"], years["pair_agreement"], color=BLUE, lw=2, marker="o", ms=4.5,
            mec="white", mew=1.2, zorder=3)
    for x, y in zip(years["year"], years["pair_agreement"]):
        ax.annotate(f"{y:.0%}", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7, color=INK)
    ax.set_ylim(0, 0.52)
    ax.set_xticks(years["year"])
    ax.set_xlim(years["year"].min() - 0.4, years["year"].max() + 0.4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("PT–PL agreement by year", fontsize=7.5)
    _save(fig, "pt_pl_gap")


def capture_dashboard() -> None:
    """Screenshot the running dashboard and keep its network card."""
    from PIL import Image  # matplotlib's dependency

    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "full.png"
        subprocess.run([
            CHROME, "--headless=new", "--hide-scrollbars", f"--user-data-dir={tmp}/profile",
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader",  # WebGL for Scattergl
            "--window-size=1440,1000", "--force-device-scale-factor=2",
            "--virtual-time-budget=40000", f"--screenshot={shot}", URL,
        ], check=True, capture_output=True)
        Image.open(shot).crop(CARD_BOX).save(FIG / "dashboard.png", optimize=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    p.add_argument("--dashboard", action="store_true", help="also capture the dashboard")
    args = p.parse_args()
    FIG.mkdir(exist_ok=True)
    GEN.mkdir(exist_ok=True)

    votes = load_votes("data")
    m = vote_matrix(votes, min_votes=MIN_VOTES)
    ids = m.index.tolist()
    sim = similarity_matrix(m, "agreement", min_common=MIN_COMMON)
    info = deputy_table(votes).loc[ids]
    parties = info["partido"].tolist()
    party = np.array(parties)
    nums: dict[str, str] = {}

    # ---- data and cohesion
    nums["RollCalls"] = f"{votes['votacao_id'].nunique():,}"
    nums["Votes"] = f"{len(votes):,}"
    nums["Deputies"] = f"{len(ids):,}"
    nums["MinVotes"] = str(MIN_VOTES)
    dates = pd.to_datetime(votes["data"])
    nums["Period"] = f"{dates.min():%b %Y} -- {dates.max():%b %Y}"
    iu = np.triu_indices(len(ids), k=1)
    same = (party[:, None] == party[None, :])[iu]
    s = sim[iu]
    nums["SameParty"] = f"{np.nanmean(s[same]):.0%}"
    nums["CrossParty"] = f"{np.nanmean(s[~same]):.0%}"
    for p_ in ("PT", "UNIÃO"):
        mask = party == p_
        block = sim[np.ix_(mask, mask)][np.triu_indices(mask.sum(), k=1)]
        nums[f"Cohesion{'PT' if p_ == 'PT' else 'Uniao'}"] = f"{np.nanmean(block):.0%}"

    # ---- map (title slide) and its explained variance
    pos = mds_layout(sim, ids)
    xy = np.array([pos[v] for v in ids])
    pt, pl = party == "PT", party == "PL"
    if xy[pt, 0].mean() > xy[pl, 0].mean():
        xy[:, 0] *= -1
    if xy[pt | pl, 1].mean() < xy[:, 1].mean():
        xy[:, 1] *= -1
    pos = {v: tuple(c) for v, c in zip(ids, xy)}
    nums["MDSAxisOne"] = f"{classical_mds(sim)[1][0]:.0%}"
    title_map(ids, parties, pos)

    # ---- working graph: size, bridges, hubs
    g = build_threshold_graph(sim, ids, MAP_THRESHOLD)
    nums["Threshold"] = f"{MAP_THRESHOLD:.2f}"
    nums["Edges"] = f"{g.number_of_edges():,}"
    bc, dc = betweenness_centrality(g), degree_centrality(g)
    table = pd.DataFrame({"id": ids, "name": info["nome"].to_numpy(), "party": parties,
                          "uf": info["uf"].to_numpy(), "votes": info["n_votos"].to_numpy(),
                          "betweenness": [bc[v] for v in ids], "degree": [dc[v] for v in ids]})
    bridges_chart(table)
    top = table.loc[table["betweenness"].idxmax()]
    nums["TopBridge"] = _tex(f"{top['name']} ({top['party']}-{top['uf']})")
    hub = table.loc[table["degree"].idxmax()]
    nums["TopHub"] = _tex(f"{hub['name']} ({hub['party']}-{hub['uf']})")
    nums["TopHubShare"] = f"{hub['degree']:.0%}"

    # ---- blocs vs parties (question a)
    for t in BLOC_THRESHOLDS:
        gt = build_threshold_graph(sim, ids, t)
        runs = _runs(gt, LPA_SEEDS)
        key = f"{round(t * 100):d}"
        word = {80: "Eighty", 90: "Ninety"}[int(key)]
        blocs = [sum(len(c) >= MIN_BLOC for c in r) for r in runs]
        nums[f"Blocs{word}"] = str(Counter(blocs).most_common(1)[0][0])
        aris = [adjusted_rand_index(parties, [membership(r)[v] for v in ids]) for r in runs]
        nums[f"ARI{word}"] = f"{np.mean(aris):.2f}"
        nums[f"QBlocs{word}"] = f"{np.mean([modularity(gt, r, weighted=False) for r in runs]):.2f}"
        groups: dict = {}
        for v, p_ in zip(ids, parties):
            groups.setdefault(p_, []).append(v)
        nums[f"QParties{word}"] = f"{modularity(gt, list(groups.values()), weighted=False):.2f}"
        if t == 0.90:  # heatmap from seed 0
            label = membership(runs[0])
            sizes = Counter(label.values())
            names = {}
            for b, n in sizes.items():
                if n >= MIN_BLOC:
                    names[b] = _bloc_name([p_ for v, p_ in zip(ids, parties) if label[v] == b])
            blocs_heatmap(parties, [label[v] for v in ids], names)
            nums["BlocsNinetySeeds"] = f"{sum(b == 4 for b in blocs)}/{LPA_SEEDS}"

    # ---- polarization (question c)
    rows = []
    for t in SWEEP:
        gt = build_threshold_graph(sim, ids, t)
        runs = _runs(gt, LPA_SEEDS)
        groups = {}
        for v, p_ in zip(ids, parties):
            groups.setdefault(p_, []).append(v)
        rows.append({"threshold": t,
                     "q_blocs": np.mean([modularity(gt, r, weighted=False) for r in runs]),
                     "q_parties": modularity(gt, list(groups.values()), weighted=False)})
    modularity_chart(pd.DataFrame(rows))

    years = polarization_by_year(votes, densities=(0.33,), seeds=LPA_SEEDS)
    gap_chart(years)
    first, low = years.iloc[0], years.loc[years["pair_agreement"].idxmin()]
    peak = years.loc[years["q_blocs"].idxmax()]
    nums["GapFirstYear"], nums["GapFirst"] = str(int(first["year"])), f"{first['pair_agreement']:.0%}"
    nums["GapLowYear"], nums["GapLow"] = str(int(low["year"])), f"{low['pair_agreement']:.0%}"
    nums["QPeakYear"], nums["QPeak"] = str(int(peak["year"])), f"{peak['q_blocs']:.2f}"
    nums["QFirstYear"] = f"{first['q_blocs']:.2f}"

    if args.dashboard:
        capture_dashboard()

    lines = ["% Generated by make_figures.py -- do not edit by hand."]
    lines += [f"\\newcommand{{\\n{k}}}{{{v.replace('%', chr(92) + '%')}}}"
              for k, v in nums.items()]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(nums)} numbers and the figures to {HERE}")


if __name__ == "__main__":
    main()
