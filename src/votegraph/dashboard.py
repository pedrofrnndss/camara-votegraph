"""Interactive dashboard: explore the voting graph in the browser.

Run ``votegraph dashboard`` and open http://127.0.0.1:8050. It needs the
``viz`` extra (``pip install -e ".[viz]"``): Dash and Plotly draw the
results, while every number comes from this package's own algorithms.

The page has one row of controls (similarity threshold, node size, a party to
highlight, light/dark theme) that drive everything below it:

* summary tiles: graph size, number of blocs, how well blocs match parties,
  modularity;
* the graph itself, coloured by party group, with a sortable table of every
  deputy's centralities;
* a party x bloc heatmap (question a), party cohesion, and polarization by
  year (question c).

Node positions are a map of voting agreement
(:func:`votegraph.layout.mds_layout`). They do not depend on the threshold,
so deputies stay put while the slider adds or removes edges.

The server binds to 127.0.0.1 with Dash's debug mode off, and Plotly's
"share chart" button, which uploads a figure to Plotly's cloud, is removed.

| Author: Pedro Fernandes
| Date: 2026 December 07
"""

from __future__ import annotations

import ipaddress
import sys
from typing import Any

import numpy as np
import pandas as pd

from votegraph.algorithms import (
    adjusted_rand_index,
    betweenness_centrality,
    connected_components,
    degree_centrality,
    label_propagation,
    membership,
    modularity,
    pagerank,
)
from votegraph.cli import LPA_SEEDS, MIN_BLOC, MIN_COMMON, MIN_VOTES
from votegraph.data import deputy_table, vote_matrix
from votegraph.graph import build_threshold_graph
from votegraph.layout import classical_mds, mds_layout
from votegraph.polarization import polarization_by_year
from votegraph.similarity import similarity_matrix

try:  # optional: only the dashboard needs Plotly and Dash
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - exercised only without the extra
    go = None

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
DEFAULT_THRESHOLD = 0.85
MAX_EDGES = 15_000  # strongest edges drawn; more makes the page sluggish
MIN_PARTY = 8  # parties shown in the heatmap and cohesion chart
MEASURES = {"degree": "Degree", "betweenness": "Betweenness", "pagerank": "PageRank"}

# Scatter-type charts can only tell three hues apart reliably (also under
# colour-vision deficiency), so parties are shown in three groups plus grey.
# Same groups and colours as the figures in Progress Report 2.
GROUPS = [
    ("PL", {"PL"}),
    ("PT, PSOL, PCdoB", {"PT", "PSOL", "PCdoB"}),
    ("Centrão: UNIÃO, PP, PSD, MDB, REPUBLICANOS", {"UNIÃO", "PP", "PSD", "MDB", "REPUBLICANOS"}),
]
OTHER_GROUP = "Other parties"

THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#ffffff", "page": "#f9f9f9", "ink": "#191919", "ink2": "#666666",
        "grid": "#e7e7e7", "axis": "#c2c2c2", "border": "rgba(11,11,11,0.10)",
        "series": ["#257de0", "#f47230", "#00b894"], "other": "#b8b8b8",
        "edge": "rgba(25,25,25,0.035)",
        # sequential blue, near-zero end closest to the surface
        "ramp": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    },
    "dark": {
        "surface": "#191919", "page": "#0b0b0b", "ink": "#efefef", "ink2": "#9c9c9c",
        "grid": "#303030", "axis": "#474747", "border": "rgba(255,255,255,0.10)",
        "series": ["#338ced", "#e76624", "#00a888"], "other": "#5c5c5c",
        "edge": "rgba(239,239,239,0.035)",
        "ramp": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
    },
}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _control_colors(theme: dict) -> dict:
    """CSS variables that Dash 4's controls (slider, radio, dropdown) read."""
    dark = theme["surface"] != "#ffffff"
    tint = "rgba(255,255,255,{})" if dark else "rgba(11,11,11,{})"
    return {
        "--Dash-Text-Primary": theme["ink"], "--Dash-Text-Strong": theme["ink"],
        "--Dash-Text-Weak": theme["ink2"], "--Dash-Text-Disabled": theme["ink2"],
        "--Dash-Stroke-Strong": theme["axis"], "--Dash-Stroke-Weak": theme["border"],
        "--Dash-Fill-Inverse-Strong": theme["surface"],
        "--Dash-Fill-Interactive-Weak": tint.format(0.04),
        "--Dash-Fill-Primary-Hover": tint.format(0.06),
        "--Dash-Fill-Primary-Active": tint.format(0.10),
        "--Dash-Fill-Disabled": tint.format(0.10),
    }


def _ramp_color(ramp: list[str], x: float) -> tuple[float, float, float]:
    """RGB (0-1) of the colour at position ``x`` in [0, 1] along ``ramp``."""
    rgb = [tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)) for h in ramp]
    pos = min(max(x, 0.0), 1.0) * (len(rgb) - 1)
    i = min(int(pos), len(rgb) - 2)
    f = pos - i
    return tuple(a + (b - a) * f for a, b in zip(rgb[i], rgb[i + 1]))


def ink_on(rgb: tuple[float, float, float]) -> str:
    """White or near-black text, whichever contrasts more with ``rgb``.

    Examples
    --------
    >>> ink_on((0.05, 0.24, 0.49)), ink_on((0.8, 0.89, 0.99))
    ('#ffffff', '#0b0b0b')
    """
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    on_white = 1.05 / (lum + 0.05)  # contrast ratio against white text
    on_black = (lum + 0.05) / (0.0033 + 0.05)  # against #0b0b0b (luminance 0.0033)
    return "#ffffff" if on_white >= on_black else "#0b0b0b"


def party_group(party: str) -> str:
    """Name of the colour group a party belongs to.

    Examples
    --------
    >>> party_group("PSOL"), party_group("NOVO")
    ('PT, PSOL, PCdoB', 'Other parties')
    """
    for name, members in GROUPS:
        if party in members:
            return name
    return OTHER_GROUP


# ====================================================================== data
class DashboardData:
    """Everything the dashboard shows, computed once per threshold.

    Parameters
    ----------
    votes : pandas.DataFrame
        Long-format votes from :func:`votegraph.data.load_votes`.
    min_votes, min_common : int
        Filters, as in ``votegraph report``.
    seeds : int
        Label-propagation runs per threshold.
    by_year : bool, default True
        Compute the per-year polarization table (a few seconds).

    Raises
    ------
    ValueError
        If fewer than two deputies pass the filters.
    """

    def __init__(
        self,
        votes: pd.DataFrame,
        min_votes: int = MIN_VOTES,
        min_common: int = MIN_COMMON,
        seeds: int = LPA_SEEDS,
        by_year: bool = True,
    ) -> None:
        m = vote_matrix(votes, min_votes=min_votes)
        self.ids: list = m.index.tolist()
        if len(self.ids) < 2:
            raise ValueError(f"only {len(self.ids)} deputies have >= {min_votes} votes")
        self.seeds = seeds
        self.sim = similarity_matrix(m, "agreement", min_common=min_common)
        self.info = deputy_table(votes).loc[self.ids, ["nome", "partido", "uf", "n_votos"]]
        self.parties: list[str] = self.info["partido"].tolist()
        dates = pd.to_datetime(votes["data"])
        self.period = f"{dates.min():%b %Y} to {dates.max():%b %Y}"
        self.roll_calls = int(votes["votacao_id"].nunique())

        self.pos = self._orient(mds_layout(self.sim, self.ids))
        self.explained = classical_mds(self.sim)[1]  # variance share of each map axis
        self.cohesion = self._cohesion()
        self.years = polarization_by_year(votes, seeds=seeds) if by_year else pd.DataFrame()
        self._cache: dict[float, dict] = {}

    def _orient(self, pos: dict) -> dict:
        """Flip the map's axes: PT on the left, PL on the right, both arms up.

        The sign of each MDS axis is arbitrary. Fixing it keeps the picture
        the same from run to run: government (PT) left, opposition (PL)
        right, and the centre parties, which agree with both, at the bottom.
        """
        xy = np.array([pos[v] for v in self.ids])
        party = np.array(self.parties)
        pt, pl = party == "PT", party == "PL"
        if pt.any() and pl.any():
            if xy[pt, 0].mean() > xy[pl, 0].mean():
                xy[:, 0] *= -1
            if xy[pt | pl, 1].mean() < xy[:, 1].mean():
                xy[:, 1] *= -1
        return {v: (float(x), float(y)) for v, (x, y) in zip(self.ids, xy)}

    def _cohesion(self) -> pd.DataFrame:
        """Mean agreement between members of each party (threshold-free)."""
        party = np.array(self.parties)
        rows = []
        for p, n in pd.Series(party).value_counts().items():
            if n < MIN_PARTY:
                continue
            block = self.sim[np.ix_(party == p, party == p)][np.triu_indices(n, k=1)]
            rows.append({"party": p, "deputies": int(n), "cohesion": float(np.nanmean(block))})
        return pd.DataFrame(rows).sort_values("cohesion", ascending=False, ignore_index=True)

    def at(self, threshold: float) -> dict:
        """Graph, centralities, blocs and scores at ``threshold`` (cached)."""
        t = round(float(threshold), 4)
        if t in self._cache:
            return self._cache[t]
        g = build_threshold_graph(self.sim, self.ids, t)
        comps = connected_components(g)
        runs = [label_propagation(g, seed=s) for s in range(self.seeds)]
        labels = [membership(c) for c in runs]
        aris = [adjusted_rand_index(self.parties, [lab[v] for v in self.ids]) for lab in labels]
        qs = [modularity(g, c, weighted=False) for c in runs]
        by_party: dict[str, list] = {}
        for v, p in zip(self.ids, self.parties):
            by_party.setdefault(p, []).append(v)

        # Blocs of the first run, named by size; small ones pooled.
        blocs = [c for c in runs[0] if len(c) >= MIN_BLOC]
        bloc_of = {v: f"Bloc {i}" for i, c in enumerate(blocs, 1) for v in c}
        bloc_names = [f"Bloc {i}" for i in range(1, len(blocs) + 1)]
        if len(bloc_of) < len(self.ids):
            bloc_names.append("Small or isolated")

        deg, btw, pr = degree_centrality(g), betweenness_centrality(g), pagerank(g)
        n = len(self.ids)
        table = pd.DataFrame({
            "id": self.ids,
            "deputy": self.info["nome"].tolist(),
            "party": self.parties,
            "uf": self.info["uf"].tolist(),
            "votes": self.info["n_votos"].astype(int).tolist(),
            "degree": [deg[v] for v in self.ids],
            "betweenness": [btw[v] for v in self.ids],
            "pagerank": [pr[v] * n for v in self.ids],
            "bloc": [bloc_of.get(v, "Small or isolated") for v in self.ids],
        })
        bloc_counts = [sum(len(c) >= MIN_BLOC for c in r) for r in runs]
        result = {
            "graph": g,
            "table": table,
            "bloc_names": bloc_names,
            "summary": {
                "deputies": n,
                "edges": g.number_of_edges(),
                "components": len(comps),
                "isolated": sum(len(c) == 1 for c in comps),
                "blocs": (min(bloc_counts), max(bloc_counts)),
                "ari": float(np.mean(aris)),
                "q_blocs": float(np.mean(qs)),
                "q_parties": modularity(g, list(by_party.values()), weighted=False),
            },
        }
        self._cache[t] = result
        return result

    def party_bloc_counts(self, threshold: float) -> pd.DataFrame:
        """Deputies of each large party (rows) in each bloc (columns)."""
        res = self.at(threshold)
        table = res["table"]
        big = [p for p, n in table["party"].value_counts().items() if n >= MIN_PARTY]
        counts = pd.crosstab(table["party"], table["bloc"])
        counts = counts.reindex(index=big, columns=res["bloc_names"], fill_value=0)
        return counts


# =================================================================== figures
def _require_plotly() -> None:
    if go is None:  # pragma: no cover
        raise ImportError('the dashboard needs the viz extra: pip install -e ".[viz]"')


def _base_layout(theme: dict, title: str, subtitle: str, height: int) -> dict:
    return {
        "title": {"text": f"{title}<br><span style='font-size:12px;color:{theme['ink2']}'>"
                          f"{subtitle}</span>", "x": 0, "xanchor": "left",
                  "font": {"size": 15, "color": theme["ink"]}},
        "height": height,
        "margin": {"l": 16, "r": 16, "t": 64, "b": 16},
        "paper_bgcolor": theme["surface"],
        "plot_bgcolor": theme["surface"],
        "font": {"family": FONT, "color": theme["ink2"], "size": 12},
        "hoverlabel": {"bgcolor": theme["surface"], "bordercolor": theme["axis"],
                       "font": {"family": FONT, "color": theme["ink"], "size": 12}},
    }


def _axis(theme: dict, **kw) -> dict:
    return {"gridcolor": theme["grid"], "gridwidth": 1, "linecolor": theme["axis"],
            "zeroline": False, "tickfont": {"color": theme["ink2"]},
            "title": {"font": {"color": theme["ink2"]}}, **kw}


def network_figure(data: DashboardData, threshold: float, size_by: str = "degree",
                   highlight: str | None = None, theme_name: str = "light"):
    """The voting graph: one dot per deputy, an edge between deputies who vote alike."""
    _require_plotly()
    theme = THEMES[theme_name]
    res = data.at(threshold)
    g, table = res["graph"], res["table"]

    edges = sorted(g.edges(), key=lambda e: -e[2])[:MAX_EDGES]
    ex, ey = [], []
    for u, v, _ in edges:
        (x0, y0), (x1, y1) = data.pos[u], data.pos[v]
        ex += [x0, x1, None]
        ey += [y0, y1, None]
    fig = go.Figure(go.Scattergl(x=ex, y=ey, mode="lines", hoverinfo="skip", showlegend=False,
                                 line={"width": 0.6, "color": theme["edge"]}))

    values = table[size_by].to_numpy(dtype=float)
    top = values.max() if values.max() > 0 else 1.0
    table = table.assign(size=9 + 15 * np.sqrt(values / top))
    if highlight:
        layers = [(f"{highlight}", table["party"] == highlight, theme["series"][0]),
                  ("Other deputies", table["party"] != highlight, theme["other"])]
        layers = [layers[1], layers[0]]  # grey underneath, highlighted on top
    else:
        group = table["party"].map(party_group)
        layers = [(OTHER_GROUP, group == OTHER_GROUP, theme["other"])] + [
            (name, group == name, theme["series"][i]) for i, (name, _) in enumerate(GROUPS)]
    for name, mask, color in layers:
        sub = table[mask]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=[data.pos[v][0] for v in sub["id"]], y=[data.pos[v][1] for v in sub["id"]],
            mode="markers", name=name,
            marker={"size": sub["size"], "color": color,
                    "line": {"width": 2, "color": theme["surface"]}},
            customdata=sub[["deputy", "party", "uf", "votes", "degree", "betweenness",
                            "pagerank", "bloc"]].to_numpy(),
            hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]}-%{customdata[2]})<br>"
                           "%{customdata[7]} · %{customdata[3]} votes<br>"
                           "<b>%{customdata[4]:.3f}</b> degree<br>"
                           "<b>%{customdata[5]:.3f}</b> betweenness<br>"
                           "<b>%{customdata[6]:.2f}</b> PageRank (1 = average)<extra></extra>"),
        ))
    shown = f"{len(edges):,} strongest of {g.number_of_edges():,} edges" \
        if g.number_of_edges() > len(edges) else f"{g.number_of_edges():,} edges"
    fig.update_layout(
        **_base_layout(theme, "Who votes with whom",
                       f"Edge = agreement ≥ {threshold:.2f} ({shown}); "
                       f"dot size = {MEASURES[size_by].lower()}", 620),
        showlegend=True, hovermode="closest",
        legend={"orientation": "h", "y": -0.02, "x": 0, "font": {"color": theme["ink2"]},
                "itemsizing": "constant"},
        xaxis={"visible": False}, yaxis={"visible": False, "scaleanchor": "x"},
    )
    return fig


def heatmap_figure(data: DashboardData, threshold: float, theme_name: str = "light"):
    """Share of each party's deputies in each bloc (question a)."""
    _require_plotly()
    theme = THEMES[theme_name]
    counts = data.party_bloc_counts(threshold)
    share = counts.div(counts.sum(axis=1), axis=0)
    z = share.where(counts > 0)  # empty cells show the surface
    ramp = theme["ramp"]
    scale = [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=list(counts.columns), y=list(counts.index), zmin=0, zmax=1,
        colorscale=scale, xgap=2, ygap=2, showscale=True,
        colorbar={"title": {"text": "share of<br>party", "font": {"color": theme["ink2"]}},
                  "tickformat": ".0%", "tickfont": {"color": theme["ink2"]},
                  "outlinewidth": 0, "thickness": 10},
        customdata=counts.to_numpy(),
        hovertemplate="<b>%{z:.0%}</b> of %{y} (%{customdata} deputies)<br>%{x}<extra></extra>",
    ))
    # Label only cells holding at least 10% of a party; the text is white or
    # near-black, whichever contrasts more with that cell's colour.
    for i, party in enumerate(counts.index):
        for j, bloc in enumerate(counts.columns):
            if share.iat[i, j] >= 0.10:
                fig.add_annotation(x=bloc, y=party, text=str(int(counts.iat[i, j])),
                                   showarrow=False, font={"size": 11, "color": ink_on(
                                       _ramp_color(ramp, float(share.iat[i, j])))})
    layout = _base_layout(theme, "Do the blocs match the parties?",
                          "Deputies of each party in each label-propagation bloc (seed 0)",
                          104 + 30 * len(counts))
    layout["margin"] = {**layout["margin"], "t": 88}  # room for the bloc names on top
    fig.update_layout(
        **layout,
        xaxis=_axis(theme, side="top", showgrid=False),
        yaxis=_axis(theme, autorange="reversed", showgrid=False),
    )
    return fig


def cohesion_figure(data: DashboardData, theme_name: str = "light"):
    """Mean agreement between members of the same party (dot plot)."""
    _require_plotly()
    theme = THEMES[theme_name]
    c = data.cohesion
    fig = go.Figure(go.Scatter(
        x=c["cohesion"], y=c["party"], mode="markers",
        marker={"size": 10, "color": theme["series"][0],
                "line": {"width": 2, "color": theme["surface"]}},
        customdata=c["deputies"],
        hovertemplate="<b>%{x:.3f}</b> mean agreement<br>%{y} (%{customdata} deputies)"
                      "<extra></extra>",
    ))
    lo = float(np.floor(c["cohesion"].min() * 20) / 20)
    fig.update_layout(
        **_base_layout(theme, "Party cohesion",
                       "How often two deputies of the same party vote the same way",
                       80 + 26 * len(c)),
        showlegend=False,
        xaxis=_axis(theme, range=[lo, 1.0], tickformat=".2f", title_text="mean agreement"),
        yaxis=_axis(theme, autorange="reversed", showgrid=False),
    )
    return fig


def year_figures(data: DashboardData, theme_name: str = "light", density: float = 0.33):
    """Two small charts: PT-PL agreement and modularity, by year (question c)."""
    _require_plotly()
    theme = THEMES[theme_name]
    if data.years.empty:
        y = pd.DataFrame(columns=["year", "pair_agreement", "q_blocs", "q_parties"])
    else:
        y = data.years[data.years["density"] == density]
    marker = {"size": 9, "line": {"width": 2, "color": theme["surface"]}}

    gap = go.Figure(go.Scatter(
        x=y["year"], y=y["pair_agreement"], mode="lines+markers",
        line={"width": 2, "color": theme["series"][0]},
        marker={**marker, "color": theme["series"][0]},
        hovertemplate="<b>%{y:.3f}</b> mean PT-PL agreement<br>%{x}<extra></extra>",
    ))
    gap.update_layout(
        **_base_layout(theme, "Government vs. opposition",
                       "Mean agreement between PT and PL deputies (lower = farther apart)", 300),
        showlegend=False,
        xaxis=_axis(theme, dtick=1, showgrid=False),
        yaxis=_axis(theme, tickformat=".2f", rangemode="tozero"),
    )

    mod = go.Figure()
    for i, (col, name) in enumerate([("q_blocs", "Blocs"), ("q_parties", "Parties")]):
        mod.add_trace(go.Scatter(
            x=y["year"], y=y[col], mode="lines+markers", name=name,
            line={"width": 2, "color": theme["series"][i]},
            marker={**marker, "color": theme["series"][i]},
            hovertemplate=f"<b>%{{y:.3f}}</b> modularity of {name.lower()}<br>%{{x}}"
                          "<extra></extra>",
        ))
        if len(y):  # direct label at the line's end, in text ink
            mod.add_annotation(x=y["year"].iloc[-1], y=y[col].iloc[-1], text=name,
                               xanchor="left", xshift=10, showarrow=False,
                               font={"color": theme["ink2"], "size": 12})
    mod.update_layout(
        **_base_layout(theme, "How sharply the Chamber divides",
                       f"Modularity at equal edge density ({density:.2f}); "
                       "higher = cleaner split", 300),
        showlegend=True,
        legend={"orientation": "h", "y": -0.18, "x": 0, "font": {"color": theme["ink2"]}},
        xaxis=_axis(theme, dtick=1, showgrid=False),
        yaxis=_axis(theme, tickformat=".2f", rangemode="tozero"),
        hovermode="x unified",
    )
    return gap, mod


# ======================================================================= app
def _stat(label: str, value: str, theme: dict, html) -> Any:
    return html.Div([
        html.Div(label, style={"fontSize": "12px", "color": theme["ink2"]}),
        html.Div(value, style={"fontSize": "22px", "fontWeight": 600, "color": theme["ink"]}),
    ], style={"background": theme["surface"], "border": f"1px solid {theme['border']}",
              "borderRadius": "8px", "padding": "10px 14px", "minWidth": "120px"})


def _html_table(df: pd.DataFrame, theme: dict, html) -> Any:
    """A plain table: the accessible twin of a chart."""
    cell = {"padding": "4px 10px", "borderBottom": f"1px solid {theme['grid']}",
            "textAlign": "right", "fontVariantNumeric": "tabular-nums"}
    head = html.Tr([html.Th(str(c), style={**cell, "color": theme["ink2"]}) for c in df.columns])
    body = [html.Tr([html.Td(str(v), style=cell) for v in row]) for row in df.itertuples(index=False)]
    return html.Table([html.Thead(head), html.Tbody(body)],
                      style={"borderCollapse": "collapse", "color": theme["ink"],
                             "fontSize": "12px", "marginTop": "8px"})


CARDS = {"network-card": "1 1 100%", "table-card": "1 1 100%",
         "heatmap-card": "3 1 520px", "cohesion-card": "2 1 320px",
         "gap-card": "1 1 380px", "modularity-card": "1 1 380px"}
CARD = {"borderRadius": "8px", "padding": "8px", "marginBottom": "16px", "minWidth": 0}
# "Share chart" in Plotly's toolbar uploads the figure to Plotly Cloud: never offer it.
GRAPH_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["sendChartToCloud"]}


def render_page(data: DashboardData, threshold: float, size_by: str = "degree",
                highlight: str | None = None, theme_name: str = "light") -> tuple:
    """Everything the page shows for one choice of controls.

    This is the body of the app's only callback, kept separate so it can be
    tested without a browser. The order of the returned values matches the
    callback's outputs.
    """
    from dash import html

    theme = THEMES[theme_name]
    res = data.at(threshold)
    s = res["summary"]
    blocs = s["blocs"][0] if s["blocs"][0] == s["blocs"][1] else f"{s['blocs'][0]}-{s['blocs'][1]}"
    stats = [
        _stat("Deputies", f"{s['deputies']:,}", theme, html),
        _stat("Edges", f"{s['edges']:,}", theme, html),
        _stat("Components", f"{s['components']:,}", theme, html),
        _stat("Blocs", str(blocs), theme, html),
        _stat("Bloc-party match (ARI)", f"{s['ari']:.2f}", theme, html),
        _stat("Modularity of blocs", f"{s['q_blocs']:.2f}", theme, html),
        _stat("Modularity of parties", f"{s['q_parties']:.2f}", theme, html),
    ]
    table = res["table"].drop(columns="id").round({"degree": 3, "betweenness": 3,
                                                   "pagerank": 2})
    columns = [{"name": c.capitalize() if c != "uf" else "UF", "id": c} for c in table.columns]
    counts = data.party_bloc_counts(threshold).reset_index().rename(columns={"party": "Party"})
    coh = data.cohesion.round({"cohesion": 3})
    years = data.years.round(3) if not data.years.empty else data.years
    gap, mod = year_figures(data, theme_name)
    card_style = {**CARD, "background": theme["surface"],
                  "border": f"1px solid {theme['border']}"}
    return (
        {"background": theme["page"], "color": theme["ink"], "fontFamily": FONT,
         "padding": "24px", "minHeight": "100vh", **_control_colors(theme)},
        stats,
        network_figure(data, threshold, size_by, highlight, theme_name),
        table.to_dict("records"), columns, [{"column_id": size_by, "direction": "desc"}],
        {"background": theme["surface"], "color": theme["ink2"], "fontWeight": 600,
         "borderBottom": f"1px solid {theme['axis']}"},
        {"fontFamily": FONT, "fontSize": "12px", "padding": "4px 8px",
         "border": "none", "borderBottom": f"1px solid {theme['grid']}"},
        {"background": theme["surface"], "color": theme["ink"]},
        heatmap_figure(data, threshold, theme_name), _html_table(counts, theme, html),
        cohesion_figure(data, theme_name), _html_table(coh, theme, html),
        gap, mod,
        _html_table(years, theme, html) if not years.empty else "",
        *[{**card_style, "flex": flex} for flex in CARDS.values()],
    )


def create_app(data: DashboardData):
    """Build the Dash app for ``data``.

    Returns
    -------
    dash.Dash
    """
    _require_plotly()
    from dash import Dash, Input, Output, dash_table, dcc, html

    app = Dash(__name__, title="Who really votes together?")
    parties = list(pd.Series(data.parties).value_counts().index)
    label = {"fontSize": "12px", "marginBottom": "4px"}

    controls = html.Div([
        html.Div([html.Div("Similarity threshold", style=label),
                  dcc.Slider(id="threshold", min=THRESHOLDS[0], max=THRESHOLDS[-1], step=0.05,
                             value=DEFAULT_THRESHOLD,
                             marks={t: f"{t:.2f}" for t in THRESHOLDS})],
                 style={"flex": "2 1 320px"}),
        html.Div([html.Div("Dot size", style=label),
                  dcc.RadioItems(id="size-by", value="degree", inline=True,
                                 options=[{"label": f" {v}", "value": k}
                                          for k, v in MEASURES.items()],
                                 inputStyle={"marginLeft": "10px"})],
                 style={"flex": "1 1 260px"}),
        html.Div([html.Div("Highlight a party", style=label),
                  dcc.Dropdown(id="highlight", options=parties, value=None,
                               placeholder="All party groups", clearable=True)],
                 style={"flex": "1 1 200px"}),
        html.Div([html.Div("Theme", style=label),
                  dcc.RadioItems(id="theme", value="light", inline=True,
                                 options=[{"label": " Light", "value": "light"},
                                          {"label": " Dark", "value": "dark"}],
                                 inputStyle={"marginLeft": "10px"})],
                 style={"flex": "0 1 160px"}),
    ], style={"display": "flex", "gap": "24px", "flexWrap": "wrap", "alignItems": "flex-end",
              "marginBottom": "16px"})

    card = CARD
    keep_frame = {"visibility": "visible", "opacity": 0.5}  # hold the old render while loading
    app.layout = html.Div(id="page", children=[
        html.H1("Who really votes together in the Chamber of Deputies?",
                style={"fontSize": "22px", "fontWeight": 600, "margin": "0 0 4px"}),
        html.Div(f"57th Legislature, plenary roll calls {data.period}: {data.roll_calls:,} "
                 f"roll calls, {len(data.ids):,} deputies with at least {MIN_VOTES} votes. "
                 "Position: a map of voting agreement (classical MDS), the same at every "
                 f"threshold; the left-right axis alone holds {data.explained[0]:.0%} of "
                 "the differences between deputies.",
                 id="subtitle", style={"fontSize": "13px", "marginBottom": "16px"}),
        controls,
        dcc.Loading(overlay_style=keep_frame, delay_show=300, children=[
            html.Div(id="stats", style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                                        "marginBottom": "16px"}),
            html.Div([
                html.Div(dcc.Graph(id="network", config=GRAPH_CONFIG),
                         id="network-card", style={**card, "flex": CARDS["network-card"]}),
                html.Div([
                    html.Div("Every deputy (sortable, filterable)", id="table-title",
                             style={"fontSize": "15px", "margin": "8px 8px 4px"}),
                    dash_table.DataTable(id="table", page_size=15, sort_action="native",
                                         filter_action="native",
                                         style_table={"overflowX": "auto"}),
                ], id="table-card", style={**card, "flex": CARDS["table-card"]}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
            html.Div([
                html.Div([dcc.Graph(id="heatmap", config=GRAPH_CONFIG),
                          html.Details([html.Summary("Table"), html.Div(id="heatmap-table")])],
                         id="heatmap-card", style={**card, "flex": CARDS["heatmap-card"]}),
                html.Div([dcc.Graph(id="cohesion", config=GRAPH_CONFIG),
                          html.Details([html.Summary("Table"), html.Div(id="cohesion-table")])],
                         id="cohesion-card", style={**card, "flex": CARDS["cohesion-card"]}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
            html.Div([
                html.Div(dcc.Graph(id="gap", config=GRAPH_CONFIG),
                         id="gap-card", style={**card, "flex": CARDS["gap-card"]}),
                html.Div(dcc.Graph(id="modularity", config=GRAPH_CONFIG),
                         id="modularity-card", style={**card, "flex": CARDS["modularity-card"]}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
            html.Details([html.Summary("Polarization by year: table"),
                          html.Div(id="years-table")], id="years-details"),
        ]),
        html.Div("Data: Dados Abertos da Câmara dos Deputados. Every measure is computed by "
                 "the votegraph package's own algorithms.", id="footer",
                 style={"fontSize": "12px", "marginTop": "16px"}),
    ])

    @app.callback(
        [Output("page", "style"), Output("stats", "children"),
         Output("network", "figure"), Output("table", "data"), Output("table", "columns"),
         Output("table", "sort_by"), Output("table", "style_header"),
         Output("table", "style_cell"), Output("table", "style_data"),
         Output("heatmap", "figure"), Output("heatmap-table", "children"),
         Output("cohesion", "figure"), Output("cohesion-table", "children"),
         Output("gap", "figure"), Output("modularity", "figure"),
         Output("years-table", "children")]
        + [Output(c, "style") for c in CARDS],
        [Input("threshold", "value"), Input("size-by", "value"),
         Input("highlight", "value"), Input("theme", "value")],
    )
    def update(threshold, size_by, highlight, theme_name):
        return render_page(data, threshold, size_by, highlight, theme_name)

    return app


def is_loopback(host: str) -> bool:
    """Whether ``host`` is reachable only from this computer.

    Examples
    --------
    >>> is_loopback("127.0.0.1"), is_loopback("localhost"), is_loopback("0.0.0.0")
    (True, True, False)
    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a host name other than localhost
        return False


def run(votes: pd.DataFrame, host: str = "127.0.0.1", port: int = 8050) -> None:
    """Compute everything and serve the dashboard until interrupted.

    It listens on ``127.0.0.1`` (this computer only) by default, with Dash's
    debug mode off. Any other address prints a warning: Dash's built-in web
    server is meant for local use, not for exposure to a network.
    """
    if not is_loopback(host):
        print(f"Warning: listening on {host} lets other computers on the network open "
              "the dashboard. Dash's built-in server is meant for local use only.",
              file=sys.stderr, flush=True)
    print("Computing (about 10 seconds)...", flush=True)
    app = create_app(DashboardData(votes))
    print(f"Dashboard at http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    app.run(host=host, port=port, debug=False)
