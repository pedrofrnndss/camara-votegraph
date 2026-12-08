"""Command-line interface.

Usage
-----
.. code-block:: bash

    # 1. download (cached; safe to interrupt and re-run)
    votegraph fetch --legislatura 57

    # 2. analyse
    votegraph report --threshold 0.85

    # 3. explore in the browser (needs: pip install -e ".[viz]")
    votegraph dashboard

Run ``votegraph <command> --help`` for all options.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from datetime import date
from pathlib import Path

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
    normalized_mutual_info,
    pagerank,
    top_k,
)
from votegraph.data import deputy_table, fetch_legislature, load_votes, vote_matrix
from votegraph.graph import Graph, build_threshold_graph
from votegraph.polarization import polarization_by_year
from votegraph.similarity import similarity_matrix

RULE = "=" * 72
# Defaults for the analysis. A pair's agreement rate is estimated from the
# roll calls both deputies voted in; near 0.85 its standard error is about
# 0.065 with 30 shared roll calls and 0.036 with 100, so pairs need 100. A
# deputy with fewer than 100 votes could never meet that, hence MIN_VOTES.
MIN_VOTES = 100
MIN_COMMON = 100
# Label propagation is randomized: report it over several seeds. Communities
# smaller than MIN_BLOC (mostly isolated deputies) are not counted as blocs.
LPA_SEEDS = 20
MIN_BLOC = 5
SUB = "-" * 72


def _party_mix(graph: Graph, nodes, k: int = 4) -> str:
    counts = Counter(graph.node_attrs[n].get("partido", "?") for n in nodes)
    top = ", ".join(f"{p} {c}" for p, c in counts.most_common(k))
    rest = len(counts) - k
    return top + (f", +{rest} parties" if rest > 0 else "")


def _communities(graph: Graph, ids: list, parties: list, seeds: int) -> list[dict]:
    """Run label propagation once per seed; score each run against parties.

    Modularity is unweighted, like the other graph measures here: in a
    threshold graph every edge already means "votes alike".
    """
    runs = []
    for seed in range(seeds):
        comms = label_propagation(graph, seed=seed)
        label = membership(comms)
        pred = [label[v] for v in ids]
        runs.append({
            "communities": comms,
            "labels": pred,
            "blocs": sum(len(c) >= MIN_BLOC for c in comms),
            "ari": adjusted_rand_index(parties, pred),
            "nmi": normalized_mutual_info(parties, pred),
            "q": modularity(graph, comms, weighted=False),
        })
    return runs


def _by_party(ids: list, parties: list) -> list[list]:
    groups: dict = {}
    for v, p in zip(ids, parties):
        groups.setdefault(p, []).append(v)
    return list(groups.values())


def _span(values: list[int]) -> str:
    lo, hi = min(values), max(values)
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def _label(graph: Graph, node) -> str:
    a = graph.node_attrs[node]
    return f"{a.get('nome', node)} ({a.get('partido', '?')}-{a.get('uf', '?')})"


def build_report(
    votes: pd.DataFrame,
    threshold: float,
    method: str = "agreement",
    min_votes: int = MIN_VOTES,
    min_common: int = MIN_COMMON,
    top: int = 10,
    by_year: bool = True,
) -> str:
    """Run the analysis and return it as formatted text.

    Parameters
    ----------
    votes : pandas.DataFrame
        Long-format votes from :func:`votegraph.data.load_votes`.
    threshold : float
        Similarity threshold for an edge.
    method : {"agreement", "cosine"}, default "agreement"
    min_votes : int, default 100
        Exclude deputies with fewer roll-call votes.
    min_common : int, default 100
        Minimum shared roll calls for a pair to be comparable.
    top : int, default 10
        Rows in the centrality ranking.
    by_year : bool, default True
        Add the per-year polarization table
        (:func:`votegraph.polarization.polarization_by_year`, which uses its
        own, per-year filters).

    Returns
    -------
    str
        The report.
    """
    deps = deputy_table(votes)
    m = vote_matrix(votes, min_votes=min_votes)
    ids = m.index.tolist()
    if len(ids) < 2:
        raise ValueError(
            f"only {len(ids)} deputies have >= {min_votes} votes; lower --min-votes"
        )
    sim = similarity_matrix(m, method=method, min_common=min_common)
    attrs = deps.loc[ids, ["nome", "partido", "uf"]].to_dict("index")
    g = build_threshold_graph(sim, ids, threshold, node_attrs=attrs)

    out: list[str] = []
    w = out.append
    w(RULE)
    w("WHO REALLY VOTES TOGETHER? - Brazilian Chamber of Deputies")
    w(RULE)
    dates = pd.to_datetime(votes["data"])
    w(f"Period            : {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
    w(f"Roll-call votes   : {votes['votacao_id'].nunique():,}")
    w(f"Individual votes  : {len(votes):,}")
    w(f"Deputies (all)    : {len(deps):,}   kept (>= {min_votes} votes): {len(ids):,}")
    w(f"Similarity        : {method}, pairs need >= {min_common} shared roll calls")
    tri = sim[np.triu_indices_from(sim, k=1)]
    tri = tri[~np.isnan(tri)]
    if tri.size:
        q = np.percentile(tri, [10, 50, 90])
        w(f"Pair similarity   : p10={q[0]:.3f}  median={q[1]:.3f}  p90={q[2]:.3f}")

    w("")
    w(SUB)
    w(f"GRAPH  (edge if similarity >= {threshold})")
    w(SUB)
    w(f"Nodes             : {len(g):,}")
    w(f"Edges             : {g.number_of_edges():,}")
    w(f"Density           : {g.density():.4f}")
    comps = connected_components(g)
    isolated = sum(1 for c in comps if len(c) == 1)
    w(f"Components        : {len(comps):,}  ({isolated} isolated deputies)")
    w("")
    for i, c in enumerate([c for c in comps if len(c) > 1][:5], 1):
        w(f"  #{i}  {len(c):>4} deputies  [{_party_mix(g, c)}]")

    w("")
    w(SUB)
    w(f"TOP {top} BY DEGREE CENTRALITY  (share of colleagues they vote like)")
    w(SUB)
    for rank, (node, c) in enumerate(top_k(degree_centrality(g), top), 1):
        w(f"{rank:>3}. {_label(g, node):<48} {c:.3f}  (deg {g.degree(node)})")

    # Vote counts are shown because deputies with few votes (substitutes,
    # short terms) are compared on few roll calls and can look like bridges.
    w("")
    w(SUB)
    w(f"TOP {top} BY BETWEENNESS  (bridges: on many shortest paths between others)")
    w(SUB)
    for rank, (node, c) in enumerate(top_k(betweenness_centrality(g), top), 1):
        w(f"{rank:>3}. {_label(g, node):<48} {c:.3f}  ({deps.at[node, 'n_votos']} votes)")

    w("")
    w(SUB)
    w(f"TOP {top} BY PAGERANK  (x n: 1.0 = average deputy)")
    w(SUB)
    for rank, (node, x) in enumerate(top_k(pagerank(g), top), 1):
        w(f"{rank:>3}. {_label(g, node):<48} {x * len(g):.3f}  ({deps.at[node, 'n_votos']} votes)")

    parties = [g.node_attrs[v].get("partido", "?") for v in ids]
    runs = _communities(g, ids, parties, LPA_SEEDS)
    blocs = [r["blocs"] for r in runs]
    ari = np.array([r["ari"] for r in runs])
    nmi = np.array([r["nmi"] for r in runs])
    agree = [adjusted_rand_index(a["labels"], b["labels"])
             for i, a in enumerate(runs) for b in runs[i + 1:]]
    w("")
    w(SUB)
    w(f"COMMUNITIES  (label propagation, {LPA_SEEDS} random seeds)")
    w(SUB)
    w(f"Blocs (>= {MIN_BLOC} deputies) : {_span(blocs)} depending on the seed; seed 0:")
    for i, c in enumerate([c for c in runs[0]["communities"] if len(c) >= MIN_BLOC], 1):
        w(f"  #{i}  {len(c):>4} deputies  [{_party_mix(g, c)}]")
    w(f"Match with parties : ARI {ari.mean():.3f} +/- {ari.std():.3f}   "
      f"NMI {nmi.mean():.3f} +/- {nmi.std():.3f}")
    w("                     (1 = blocs are exactly the parties; ARI 0 = chance)")
    if agree:
        w(f"Seed-to-seed ARI   : {np.mean(agree):.3f}  (1 = every seed finds the same blocs)")
    q = np.array([r["q"] for r in runs])
    w(f"Modularity         : blocs {q.mean():.3f} +/- {q.std():.3f}   "
      f"parties {modularity(g, _by_party(ids, parties), weighted=False):.3f}")
    w("                     (0 = chance level; above ~0.3 = sharp division)")

    graph_rows, bloc_rows = [], []
    for t in np.round(np.arange(0.60, 0.96, 0.05), 2):
        gt = build_threshold_graph(sim, ids, float(t))
        ct = connected_components(gt)
        rt = _communities(gt, ids, parties, 5)
        graph_rows.append(f"{t:>9.2f} {gt.number_of_edges():>8,} {gt.density():>8.4f} "
                          f"{len(ct):>6} {len(ct[0]):>8} {sum(len(c) == 1 for c in ct):>9}")
        bloc_rows.append(
            f"{t:>9.2f} {_span([r['blocs'] for r in rt]):>6} "
            f"{np.mean([r['ari'] for r in rt]):>8.3f} {np.mean([r['nmi'] for r in rt]):>8.3f} "
            f"{np.mean([r['q'] for r in rt]):>9.3f} "
            f"{modularity(gt, _by_party(ids, parties), weighted=False):>10.3f}")
    w("")
    w(SUB)
    w("THRESHOLD SWEEP: GRAPH")
    w(SUB)
    w(f"{'threshold':>9} {'edges':>8} {'density':>8} {'comps':>6} {'largest':>8} {'isolated':>9}")
    out.extend(graph_rows)
    w("")
    w(SUB)
    w("THRESHOLD SWEEP: BLOCS AND POLARIZATION  (label propagation, 5 seeds)")
    w(SUB)
    w(f"{'threshold':>9} {'blocs':>6} {'ARI':>8} {'NMI':>8} {'Q blocs':>9} {'Q parties':>10}")
    out.extend(bloc_rows)

    if by_year:
        _year_table(w, polarization_by_year(votes, seeds=LPA_SEEDS))
    w(RULE)
    return "\n".join(out)


def _year_table(w, df: pd.DataFrame) -> None:
    """Print :func:`~votegraph.polarization.polarization_by_year` as a table."""
    w("")
    w(SUB)
    w("POLARIZATION BY YEAR  (agreement; each year at the same edge densities)")
    w(SUB)
    if df.empty:
        w("No year has enough votes.")
        return
    densities = list(dict.fromkeys(df["density"]))
    w(f"{'':>4} {'':>6} {'':>5} {'PT-PL':>6}"
      + "".join(f"{'density ' + format(d, '.2f'):>21}" for d in densities))
    w(f"{'year':>4} {'rolls':>6} {'deps':>5} {'agree':>6}"
      + "".join(f"   {'Q blocs':>9} {'Q party':>8}" for _ in densities))
    for year, g in df.groupby("year", sort=True):
        first = g.iloc[0]
        agree = "-" if np.isnan(first.pair_agreement) else f"{first.pair_agreement:.3f}"
        cells = ""
        for d in densities:
            r = g[g["density"] == d].iloc[0]
            cells += f"   {f'{r.q_blocs:.2f}±{r.q_blocs_sd:.2f}':>9} {r.q_parties:>8.3f}"
        w(f"{year:>4} {int(first.roll_calls):>6} {int(first.deputies):>5} {agree:>6}{cells}")
    w("agree = mean agreement of PT with PL deputies (lower = farther apart)")
    w(f"Q = modularity: how cleanly the camps separate (blocs: {LPA_SEEDS} seeds)")
    w("Per-year filters: >= 50 votes per deputy, >= 50 shared roll calls")


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``votegraph`` console script.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (defaults to ``sys.argv[1:]``).

    Returns
    -------
    int
        Process exit code.
    """
    p = argparse.ArgumentParser(prog="votegraph", description=__doc__.splitlines()[0])
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download roll-call votes from the Câmara API")
    f.add_argument("--legislatura", type=int, default=57)
    f.add_argument("--data", type=Path, default=Path("data"), help="output directory")
    f.add_argument("--start", type=date.fromisoformat)
    f.add_argument("--end", type=date.fromisoformat)
    f.add_argument("--max-votacoes", type=int, help="limit (for quick tests)")
    f.add_argument("--source", choices=["bulk", "api"], default="bulk",
                   help="bulk = yearly CSV dumps (fast); api = one request per vote")
    f.add_argument("--workers", type=int, default=2, help="parallel requests (api source)")
    f.add_argument("--refresh", action="store_true", help="re-download cached bulk files")

    r = sub.add_parser("report", help="print the command-line analysis report")
    r.add_argument("--data", type=Path, default=Path("data"))
    r.add_argument("--threshold", type=float, default=0.85)
    r.add_argument("--method", choices=["agreement", "cosine"], default="agreement")
    r.add_argument("--min-votes", type=int, default=MIN_VOTES,
                   help="drop deputies with fewer roll-call votes (default %(default)s)")
    r.add_argument("--min-common", type=int, default=MIN_COMMON,
                   help="shared roll calls a pair needs to be compared (default %(default)s)")
    r.add_argument("--top", type=int, default=10)

    d = sub.add_parser("dashboard", help="interactive dashboard in the browser (viz extra)")
    d.add_argument("--data", type=Path, default=Path("data"))
    d.add_argument("--host", default="127.0.0.1",
                   help="address to listen on (default: this computer only)")
    d.add_argument("--port", type=int, default=8050)

    args = p.parse_args(argv)
    if args.cmd in ("report", "dashboard") and not (args.data / "votes.csv").exists():
        p.error(f"{args.data}/votes.csv not found; run `votegraph fetch` first")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "fetch":
        def progress(done: int, total: int) -> None:
            if args.source == "bulk" or done % 50 == 0 or done == total:
                unit = "years" if args.source == "bulk" else "votes"
                print(f"\r  {done}/{total} {unit}", end="", file=sys.stderr, flush=True)

        votes, votacoes = fetch_legislature(
            args.legislatura, args.data, source=args.source, start=args.start,
            end=args.end, max_votacoes=args.max_votacoes, workers=args.workers,
            refresh=args.refresh, progress=progress,
        )
        print(f"\nSaved {len(votacoes):,} roll calls / {len(votes):,} votes to {args.data}/")
        return 0

    votes = load_votes(args.data)
    if args.cmd == "dashboard":
        from votegraph.dashboard import run  # imported here: needs the viz extra

        run(votes, host=args.host, port=args.port)
        return 0
    try:
        print(build_report(votes, args.threshold, args.method, args.min_votes,
                           args.min_common, args.top))
    except ValueError as err:
        p.error(str(err))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
