"""Download a legislature's roll calls and shape them into a vote matrix.

Two tidy CSVs are produced by :func:`fetch_legislature`:

``votes.csv``
    Long format, one row per (roll call, deputy): ``votacao_id``, ``data``,
    ``deputado_id``, ``nome``, ``partido`` (party *at the time of the vote*),
    ``uf``, ``voto``.
``votacoes.csv``
    One row per *roll-call* vote (symbolic votes are dropped): ``votacao_id``,
    ``data``, ``descricao``, ``aprovacao``, ``n_votos``.

:func:`vote_matrix` then pivots ``votes.csv`` into a numeric deputy x roll-call
matrix, and :func:`deputy_table` summarises each deputy (modal party etc.).

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from votegraph.api import LEGISLATURES, PLENARIO_ID, CamaraClient

log = logging.getLogger(__name__)

DEFAULT_ENCODING: dict[str, float] = {
    "Sim": 1.0,
    "Não": -1.0,
    "Obstrução": -1.0,  # obstructing is a way of opposing the measure
    "Abstenção": 0.0,
    "Artigo 17": np.nan,  # the Speaker does not vote (Regimento Interno, art. 17)
}
"""How each ``tipoVoto`` maps to a number. Missing keys / absences -> ``NaN``."""


VOTE_COLUMNS = ["votacao_id", "data", "deputado_id", "nome", "partido", "uf", "voto"]
VOTACAO_COLUMNS = ["votacao_id", "data", "descricao", "aprovacao", "n_votos"]


def fetch_legislature(
    legislatura: int,
    out_dir: str | Path = "data",
    client: CamaraClient | None = None,
    source: str = "bulk",
    start: date | None = None,
    end: date | None = None,
    max_votacoes: int | None = None,
    workers: int = 2,
    refresh: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download every plenary roll call of a legislature and save tidy CSVs.

    Parameters
    ----------
    legislatura : int
        Legislature number, e.g. 57 (2023-2027). Must be in
        :data:`votegraph.api.LEGISLATURES` unless ``start``/``end`` are given.
    out_dir : str or pathlib.Path, default ``"data"``
        Where ``votes.csv`` and ``votacoes.csv`` are written. The HTTP cache
        lives in ``out_dir/cache`` unless a ``client`` is passed.
    client : CamaraClient, optional
        Pre-configured client.
    source : {"bulk", "api"}, default "bulk"
        ``"bulk"`` downloads the yearly CSV dumps (two files per year, a few
        minutes in total). ``"api"`` calls ``/votacoes/{id}/votos`` once per
        plenary vote (thousands of requests, rate-limited, ~1 hour cold);
        both read the same official data.
    start, end : datetime.date, optional
        Restrict the period (default: the whole legislature, capped at today).
    max_votacoes : int, optional
        Only look at the first ``max_votacoes`` plenary votes (quick tests).
    workers : int, default 2
        Parallel requests for the per-vote calls (``source="api"`` only).
    refresh : bool, default False
        Re-download bulk files already cached (``source="bulk"`` only); use it
        to pick up new votes in the current year.
    progress : callable, optional
        ``progress(done, total)`` called as work completes.

    Returns
    -------
    votes : pandas.DataFrame
        Long-format individual votes, columns :data:`VOTE_COLUMNS`.
    votacoes : pandas.DataFrame
        Roll calls that had individual votes, columns :data:`VOTACAO_COLUMNS`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = client or CamaraClient(out / "cache")
    if start is None or end is None:
        leg_start, leg_end = LEGISLATURES[legislatura]
        start = start or leg_start
        end = end or min(leg_end, date.today())

    if source == "bulk":
        votes, meta = _fetch_bulk(client, start, end, max_votacoes, refresh, progress)
    elif source == "api":
        votes, meta = _fetch_api(client, start, end, max_votacoes, workers, progress)
    else:
        raise ValueError(f"unknown source {source!r}; use 'bulk' or 'api'")

    counts = votes.groupby("votacao_id").size()
    meta = meta.assign(n_votos=meta["votacao_id"].map(counts).fillna(0).astype(int))
    votacoes = meta.loc[meta["n_votos"] > 0, VOTACAO_COLUMNS].reset_index(drop=True)
    votes = votes[VOTE_COLUMNS].sort_values(["data", "votacao_id", "deputado_id"])

    votes.to_csv(out / "votes.csv", index=False)
    votacoes.to_csv(out / "votacoes.csv", index=False)
    log.info("%d roll calls with %d individual votes saved to %s",
             len(votacoes), len(votes), out)
    return votes.reset_index(drop=True), votacoes


def _fetch_bulk(client, start, end, max_votacoes, refresh, progress):
    """Read the yearly ``votacoes`` / ``votacoesVotos`` CSV dumps."""
    years = list(range(start.year, end.year + 1))
    metas, votes = [], []
    for i, year in enumerate(years):
        # The current year's files keep growing; always refresh them.
        fresh = refresh or year >= date.today().year
        m = pd.read_csv(client.download_bulk("votacoes", year, refresh=fresh),
                        sep=";", encoding="utf-8-sig", dtype=str)
        m = m[(m["idOrgao"] == str(PLENARIO_ID))
              & (m["data"] >= start.isoformat()) & (m["data"] <= end.isoformat())]
        metas.append(m)
        v = pd.read_csv(
            client.download_bulk("votacoesVotos", year, refresh=fresh),
            sep=";", encoding="utf-8-sig", dtype=str,
            usecols=["idVotacao", "voto", "deputado_id", "deputado_nome",
                     "deputado_siglaPartido", "deputado_siglaUf"],
        )
        votes.append(v[v["idVotacao"].isin(set(m["id"]))])
        if progress:
            progress(i + 1, len(years))

    meta = pd.concat(metas, ignore_index=True).sort_values("dataHoraRegistro")
    meta = meta.rename(columns={"id": "votacao_id"})
    meta["aprovacao"] = pd.to_numeric(meta["aprovacao"], errors="coerce")
    v = pd.concat(votes, ignore_index=True).rename(columns={
        "idVotacao": "votacao_id", "deputado_nome": "nome",
        "deputado_siglaPartido": "partido", "deputado_siglaUf": "uf",
    })
    if max_votacoes is not None:
        keep = meta.loc[meta["votacao_id"].isin(set(v["votacao_id"])), "votacao_id"]
        keep = set(keep.iloc[:max_votacoes])
        meta = meta[meta["votacao_id"].isin(keep)]
        v = v[v["votacao_id"].isin(keep)]
    v["deputado_id"] = v["deputado_id"].astype(int)
    v = v.merge(meta[["votacao_id", "data"]], on="votacao_id", how="left")
    return v, meta


def _fetch_api(client, start, end, max_votacoes, workers, progress):
    """Call ``/votacoes/{id}/votos`` for every plenary vote in the period."""
    listed = client.votacoes(start, end)
    if max_votacoes is not None:
        listed = listed[:max_votacoes]
    log.info("%d plenary votes listed between %s and %s", len(listed), start, end)

    done = 0
    lock = threading.Lock()

    def _one(v: dict) -> list[dict]:
        nonlocal done
        rows = [
            {
                "votacao_id": v["id"],
                "data": v["data"],
                "deputado_id": int(r["deputado_"]["id"]),
                "nome": r["deputado_"]["nome"],
                "partido": r["deputado_"]["siglaPartido"],
                "uf": r["deputado_"]["siglaUf"],
                "voto": r["tipoVoto"],
            }
            for r in client.votos(v["id"])
        ]
        with lock:
            done += 1
            if progress:
                progress(done, len(listed))
        return rows

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        per_vote = list(pool.map(_one, listed))

    votes = pd.DataFrame([row for rows in per_vote for row in rows], columns=VOTE_COLUMNS)
    meta = pd.DataFrame(
        [{"votacao_id": v["id"], "data": v["data"], "descricao": v.get("descricao"),
          "aprovacao": v.get("aprovacao")} for v in listed],
        columns=["votacao_id", "data", "descricao", "aprovacao"],
    )
    return votes, meta


def load_votes(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load ``votes.csv`` written by :func:`fetch_legislature`.

    Parameters
    ----------
    data_dir : str or pathlib.Path, default ``"data"``

    Returns
    -------
    pandas.DataFrame
    """
    return pd.read_csv(Path(data_dir) / "votes.csv", dtype={"votacao_id": str})


def vote_matrix(
    votes: pd.DataFrame,
    encoding: Mapping[str, float] = DEFAULT_ENCODING,
    min_votes: int = 0,
) -> pd.DataFrame:
    """Pivot long-format votes into a numeric deputy x roll-call matrix.

    Parameters
    ----------
    votes : pandas.DataFrame
        Needs columns ``deputado_id``, ``votacao_id`` and ``voto``.
    encoding : mapping of str to float, default :data:`DEFAULT_ENCODING`
        Value for each vote type. Unknown types and absences become ``NaN``.
    min_votes : int, default 0
        Drop deputies with fewer than ``min_votes`` non-missing votes (e.g.
        substitutes who sat for only a few weeks).

    Returns
    -------
    pandas.DataFrame
        Index ``deputado_id`` (sorted), columns ``votacao_id``, float values
        in ``encoding`` or ``NaN``.

    Examples
    --------
    >>> df = pd.DataFrame({"deputado_id": [1, 1, 2], "votacao_id": ["a", "b", "a"],
    ...                    "voto": ["Sim", "Não", "Abstenção"]})
    >>> vote_matrix(df)  # doctest: +NORMALIZE_WHITESPACE
    votacao_id    a    b
    deputado_id
    1           1.0 -1.0
    2           0.0  NaN
    """
    v = votes.assign(valor=votes["voto"].map(dict(encoding)).astype(float))
    m = v.pivot_table(index="deputado_id", columns="votacao_id", values="valor",
                      aggfunc="first", dropna=False)
    # pivot_table drops all-NaN columns/rows; reinstate every roll call seen.
    m = m.reindex(columns=sorted(votes["votacao_id"].unique())).sort_index()
    if min_votes:
        m = m[m.notna().sum(axis=1) >= min_votes]
    return m


def deputy_table(votes: pd.DataFrame) -> pd.DataFrame:
    """One row per deputy with name, state, modal party and vote count.

    Deputies sometimes switch parties mid-term; ``partido`` is the party they
    were in for the largest number of their votes, ``partido_ultimo`` the party
    on their most recent vote, and ``n_partidos`` how many they used.

    Parameters
    ----------
    votes : pandas.DataFrame
        Long-format votes (output of :func:`fetch_legislature`).

    Returns
    -------
    pandas.DataFrame
        Indexed by ``deputado_id``.
    """
    v = votes.sort_values("data")
    g = v.groupby("deputado_id")
    return pd.DataFrame(
        {
            "nome": g["nome"].last(),
            "uf": g["uf"].last(),
            "partido": g["partido"].agg(lambda s: s.value_counts().idxmax()),
            "partido_ultimo": g["partido"].last(),
            "n_partidos": g["partido"].nunique(),
            "n_votos": g.size(),
        }
    ).sort_index()
