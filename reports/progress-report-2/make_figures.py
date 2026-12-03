"""
make_figures.py
====================================
Regenerate every figure, table and number used in Progress Report 2.

Run from the repository root after ``votegraph fetch --legislatura 57``::

    python reports/progress-report-2/make_figures.py

Outputs (next to this file):

* ``figures/*.pdf``      vector figures included by ``report.tex``
* ``generated/*.tex``    LaTeX macros and table rows with the numbers

Keeping the numbers generated (instead of typed into the report) guarantees
that the text, tables and figures always agree with the data.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from votegraph.algorithms import connected_components, degree_centrality, top_k  # noqa: E402
from votegraph.data import deputy_table, load_votes, vote_matrix  # noqa: E402
from votegraph.graph import build_threshold_graph  # noqa: E402
from votegraph.similarity import similarity_matrix  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
GEN = HERE / "generated"

# Analysis parameters (same defaults as `votegraph report`).
MIN_VOTES = 50
MIN_COMMON = 30
MAP_THRESHOLD = 0.85
MIN_PARTY_SIZE = 8  # parties shown in the heatmap / cohesion table

# ---- palette (reference instance, light mode; slots 1-3 validated all-pairs)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
GRID, AXIS, OTHER = "#e7e7e7", "#c2c2c2", "#b8b8b8"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "legend.labelcolor": INK2,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
})


def _save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=160)  # quick preview, not used by LaTeX
    plt.close(fig)


def _tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def spectral_axes(graph, nodes):
    """Spectral embedding from the normalized Laplacian (eigenvectors 2 and 3).

    ``L = I - D^{-1/2} A D^{-1/2}``; the eigenvector of the second-smallest
    eigenvalue (Fiedler vector) splits the graph along its weakest cut.
    """
    idx = {n: i for i, n in enumerate(nodes)}
    a = np.zeros((len(nodes), len(nodes)))
    for u, v, _ in graph.edges():
        if u in idx and v in idx:
            a[idx[u], idx[v]] = a[idx[v], idx[u]] = 1.0
    dm = 1.0 / np.sqrt(a.sum(axis=1))
    lap = np.eye(len(nodes)) - dm[:, None] * a * dm[None, :]
    vals, vecs = np.linalg.eigh(lap)
    return vals, dm[:, None] * vecs[:, 1:3]


def main() -> None:
    FIG.mkdir(exist_ok=True)
    GEN.mkdir(exist_ok=True)

    votes = load_votes("data")
    deps = deputy_table(votes)
    m = vote_matrix(votes, min_votes=MIN_VOTES)
    ids = m.index.tolist()
    sim = similarity_matrix(m, "agreement", min_common=MIN_COMMON)
    party = deps.loc[ids, "partido"].to_numpy()
    party_of = dict(zip(ids, party))
    sizes = pd.Series(party).value_counts()
    big = sizes[sizes >= MIN_PARTY_SIZE].index.tolist()

    iu = np.triu_indices(len(ids), k=1)
    pair = sim[iu]
    ok = ~np.isnan(pair)
    same = party[iu[0]] == party[iu[1]]
    chance_homophily = float(np.sum((sizes / len(ids)) ** 2))

    # ------------------------------------------------ fig 1: similarity dist.
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    bins = np.linspace(0, 1, 41)
    means = []
    for mask, color, label in [(same, BLUE, "same party"), (~same, ORANGE, "different parties")]:
        h, _ = np.histogram(pair[ok & mask], bins=bins, density=True)
        ax.stairs(h, bins, color=color, lw=1.6, label=label)
        means.append((pair[ok & mask].mean(), color))
    top_y = ax.get_ylim()[1]
    for mu, color in means:
        ax.axvline(mu, color=color, lw=0.9, alpha=0.8)
        ax.annotate(f"mean {mu:.2f}", (mu, top_y * 0.55), xytext=(-3, 0), ha="right",
                    textcoords="offset points", color=INK2, fontsize=7.5)
    ax.set_xlabel("agreement rate between two deputies")
    ax.set_ylabel("density of pairs")
    ax.set_xlim(0, 1)
    ax.set_title("How often do two deputies vote the same way?")
    ax.legend(loc="upper left")
    _save(fig, "similarity_hist")

    # ------------------------------------------------ fig 2: threshold sweep
    ts = np.round(np.arange(0.50, 0.976, 0.025), 3)
    rows = []
    for t in ts:
        g = build_threshold_graph(sim, ids, float(t))
        comps = connected_components(g)
        e = g.edges()
        rows.append({
            "t": t, "edges": len(e), "density": g.density(), "components": len(comps),
            "largest": len(comps[0]), "isolated": sum(len(c) == 1 for c in comps),
            "homophily": np.mean([party_of[a] == party_of[b] for a, b, _ in e]) if e else np.nan,
        })
    sweep = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"wspace": 0.35})
    a1.plot(sweep.t, sweep.density, color=BLUE, lw=1.6, label="edge density")
    a1.plot(sweep.t, sweep.homophily, color=ORANGE, lw=1.6, label="share of edges within a party")
    a1.axhline(chance_homophily, color=INK2, lw=0.8)
    a1.annotate("party share expected by chance", (0.5, chance_homophily), xytext=(0, -9),
                textcoords="offset points", fontsize=7, color=INK2)
    a1.set_ylim(0, 1)
    a1.set_xlabel("similarity threshold")
    a1.set_ylabel("fraction")
    a1.set_title("(a) Density and party share of edges")
    a1.legend(loc="upper right", fontsize=7)
    a2.plot(sweep.t, sweep.components, color=BLUE, lw=1.6, marker="o", ms=3)
    a2.set_xlabel("similarity threshold")
    a2.set_ylabel("connected components")
    a2.set_title("(b) Connected components")
    _save(fig, "threshold_sweep")

    # ------------------------------------------------ fig 3: spectral map
    g = build_threshold_graph(sim, ids, MAP_THRESHOLD)
    lc = [n for n in ids if n in connected_components(g)[0]]
    vals, xy = spectral_axes(g, lc)
    # Orient the picture: PL arm to the right, left-wing arm pointing up.
    lc_party = np.array([party_of[n] for n in lc])
    if xy[lc_party == "PT", 0].mean() > xy[lc_party == "PL", 0].mean():
        xy[:, 0] *= -1
    if xy[lc_party == "PT", 1].mean() < xy[lc_party == "PL", 1].mean():
        xy[:, 1] *= -1
    groups = [
        ("PL", {"PL"}, BLUE),
        ("PT, PSOL, PCdoB", {"PT", "PSOL", "PCdoB"}, ORANGE),
        ("UNIÃO, PP, PSD, MDB, REPUBLICANOS", {"UNIÃO", "PP", "PSD", "MDB", "REPUBLICANOS"}, AQUA),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    grouped = set().union(*(s for _, s, _ in groups))
    other = ~np.isin(lc_party, list(grouped))
    ax.scatter(xy[other, 0], xy[other, 1], s=10, color=OTHER, lw=0.4, edgecolor="white",
               label="other parties", zorder=2)
    for label, members, color in groups:
        sel = np.isin(lc_party, list(members))
        ax.scatter(xy[sel, 0], xy[sel, 1], s=12, color=color, lw=0.4, edgecolor="white",
                   label=label, zorder=3)
    # Direct labels for the three regions of the "L".
    pl_xy = np.median(xy[lc_party == "PL"], axis=0)
    left_xy = np.median(xy[np.isin(lc_party, ["PT", "PSOL", "PCdoB"])], axis=0)
    hinge = np.median(xy[np.isin(lc_party, ["PP", "UNIÃO", "MDB", "PSD", "REPUBLICANOS"])], axis=0)
    kw = dict(textcoords="offset points", fontsize=7.5, color=INK, fontweight="bold")
    ax.annotate("opposition arm", pl_xy, xytext=(-75, 14), **kw)
    ax.annotate("government arm", left_xy, xytext=(10, 0), **kw)
    ax.annotate("Centrão at the hinge", hinge, xytext=(45, 45),
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7), **kw)
    ax.set_xlabel("spectral axis 1 (Fiedler vector)")
    ax.set_ylabel("spectral axis 2")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title(f"Spectral map of the voting graph (threshold {MAP_THRESHOLD:.2f})")
    ax.legend(loc="upper right", fontsize=7, markerscale=1.3)
    _save(fig, "spectral_map")

    # Party order along the Fiedler vector (used by the heatmap).
    order = (pd.Series(xy[:, 0], index=lc_party).groupby(level=0).median()
             .reindex([p for p in big if p in set(lc_party)]).sort_values().index.tolist())
    order += [p for p in big if p not in order]

    # ------------------------------------------------ fig 4: party heatmap
    k = len(order)
    hm = np.zeros((k, k))
    for i, p in enumerate(order):
        for j, q in enumerate(order):
            block = sim[np.ix_(party == p, party == q)]
            if p == q:
                block = block[np.triu_indices(block.shape[0], k=1)]
            hm[i, j] = np.nanmean(block)
    cohesion = pd.Series(np.diag(hm), index=order)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    im = ax.imshow(hm, cmap=cmap, vmin=np.floor(hm.min() * 20) / 20, vmax=1.0)
    ax.set_xticks(range(k), order, rotation=60, ha="right")
    ax.set_yticks(range(k), order)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(k):  # label only the diagonal (party cohesion)
        ax.text(i, i, f"{hm[i, i]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if hm[i, i] > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("mean agreement rate", color=INK2)
    ax.set_title("Mean agreement between parties (diagonal = cohesion)")
    _save(fig, "party_heatmap")

    # ------------------------------------------------ numbers and tables
    g85 = build_threshold_graph(sim, ids, 0.85)
    comps85 = connected_components(g85)
    top = top_k(degree_centrality(g85), 10)
    dates = pd.to_datetime(votes["data"])
    per_year = dates[~votes["votacao_id"].duplicated()].dt.year.value_counts().sort_index()
    vt = votes["voto"].value_counts()
    q10, q50, q90 = np.percentile(pair[ok], [10, 50, 90])
    s85 = sweep.set_index("t")
    macros = {
        "nRollCalls": f"{votes['votacao_id'].nunique():,}",
        "nVotes": f"{len(votes):,}",
        "nDeputiesAll": f"{len(deps):,}",
        "nDeputiesKept": f"{len(ids):,}",
        "nSwitched": f"{int((deps.loc[ids, 'n_partidos'] > 1).sum())}",
        "firstDate": f"{dates.min():%B %-d, %Y}",
        "lastDate": f"{dates.max():%B %-d, %Y}",
        "participation": f"{100 * m.notna().to_numpy().mean():.0f}",
        "medianVotes": f"{int(m.notna().sum(axis=1).median())}",
        "nPairs": f"{int(ok.sum()):,}",
        "nNanPairs": f"{int((~ok).sum()):,}",
        "simPten": f"{q10:.2f}", "simMedian": f"{q50:.2f}", "simPninety": f"{q90:.2f}",
        "meanSame": f"{pair[ok & same].mean():.2f}",
        "meanCross": f"{pair[ok & ~same].mean():.2f}",
        "chanceHomophily": f"{100 * chance_homophily:.1f}",
        "homophilyEighty": f"{100 * s85.loc[0.8, 'homophily']:.1f}",
        "homophilyNinety": f"{100 * s85.loc[0.9, 'homophily']:.1f}",
        "edgesEightyFive": f"{g85.number_of_edges():,}",
        "densityEightyFive": f"{g85.density():.2f}",
        "compsEightyFive": f"{len(comps85)}",
        "largestEightyFive": f"{len(comps85[0])}",
        "compsNinety": f"{int(s85.loc[0.9, 'components'])}",
        "compsNinetyFive": f"{int(s85.loc[0.95, 'components'])}",
        "largestNinetyFive": f"{int(s85.loc[0.95, 'largest'])}",
        "fiedlerValue": f"{vals[1]:.3f}",
        "thirdEigenvalue": f"{vals[2]:.3f}",
        "mapNodes": f"{len(lc)}",
        "nObstruction": f"{vt.get('Obstrução', 0):,}",
        "nAbstention": f"{vt.get('Abstenção', 0):,}",
        "nArtSeventeen": f"{vt.get('Artigo 17', 0):,}",
        "votesYes": f"{vt.get('Sim', 0):,}",
        "votesNo": f"{vt.get('Não', 0):,}",
        "nBigParties": f"{len(big)}",
    }
    for y, n in per_year.items():
        macros["rollCalls" + {2023: "TwentyThree", 2024: "TwentyFour",
                              2025: "TwentyFive", 2026: "TwentySix"}[int(y)]] = f"{n}"
    (GEN / "numbers.tex").write_text(
        "% Generated by make_figures.py -- do not edit by hand.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()),
        encoding="utf-8",
    )
    (GEN / "top_degree.tex").write_text("".join(
        f"{r} & {_tex_escape(deps.loc[n, 'nome'])} & {deps.loc[n, 'partido']}--{deps.loc[n, 'uf']}"
        f" & {g85.degree(n)} & {c:.3f} \\\\\n" for r, (n, c) in enumerate(top, 1)
    ), encoding="utf-8")
    coh = cohesion.sort_values(ascending=False)
    (GEN / "cohesion.tex").write_text("".join(
        f"{p} & {sizes[p]} & {v:.3f} \\\\\n" for p, v in coh.items()
    ), encoding="utf-8")
    (GEN / "sweep.tex").write_text("".join(
        f"{r.t:.2f} & {r.edges:,} & {r.density:.3f} & {r.components} & {r.largest} & "
        f"{r.isolated} & {100 * r.homophily:.1f}\\% \\\\\n"
        for r in sweep[sweep.t.isin([0.6, 0.7, 0.8, 0.85, 0.9, 0.95])].itertuples()
    ), encoding="utf-8")
    print("party order along the Fiedler vector:", order)
    print("eigenvalues:", np.round(vals[:4], 4))
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in GEN.glob("*")))


if __name__ == "__main__":
    main()
