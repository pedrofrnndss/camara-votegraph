"""Client for the Câmara dos Deputados open-data API (v2) with a disk cache.

API docs: https://dadosabertos.camara.leg.br/swagger/api.html

Quirks this client handles:

* Results are paginated (``links`` with ``rel="next"``); at most 100 items/page.
* ``/votacoes`` rejects date ranges longer than 3 months, so long periods are
  split into chunks (:func:`date_chunks`).
* The server occasionally truncates responses or returns 5xx; requests are
  retried with exponential backoff.
* Symbolic (non roll-call) votes exist in ``/votacoes`` but have an empty
  ``/votos`` list.

Every successful response is cached as JSON under ``cache_dir`` keyed by the
full URL, so re-running an analysis never re-downloads anything.

| Author: Pedro Fernandes
| Date: 2026 December 03
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import requests

BASE_URL = "https://dadosabertos.camara.leg.br/api/v2"
BULK_URL = "https://dadosabertos.camara.leg.br/arquivos"
PLENARIO_ID = 180
"""``idOrgao`` of the Plenary (the only body where every deputy votes)."""

LEGISLATURES: dict[int, tuple[date, date]] = {
    56: (date(2019, 2, 1), date(2023, 1, 31)),
    57: (date(2023, 2, 1), date(2027, 1, 31)),
}
"""Start and end dates of the legislatures studied in this project."""

log = logging.getLogger(__name__)


_VOTACAO_ID = re.compile(r"\d+-\d+")
"""Shape of a Câmara vote id, e.g. ``2349947-42``."""


class _Retryable(Exception):
    """Internal marker for transient failures (5xx, 429, network, bad JSON)."""


def date_chunks(start: date, end: date, months: int = 3) -> Iterator[tuple[date, date]]:
    """Split ``[start, end]`` into consecutive windows of at most ``months`` months.

    Each window runs from day ``d`` to the day before the same day ``months``
    months later, which keeps it within the API's 3-month limit.

    Parameters
    ----------
    start, end : datetime.date
        Inclusive bounds.
    months : int, default 3

    Yields
    ------
    (datetime.date, datetime.date)
        Inclusive ``(chunk_start, chunk_end)`` pairs covering the range.

    Examples
    --------
    >>> [(a.isoformat(), b.isoformat()) for a, b in
    ...  date_chunks(date(2023, 2, 1), date(2023, 8, 15))]
    [('2023-02-01', '2023-04-30'), ('2023-05-01', '2023-07-31'), ('2023-08-01', '2023-08-15')]
    """
    cur = start
    while cur <= end:
        y, m = divmod(cur.month - 1 + months, 12)
        try:
            nxt = cur.replace(year=cur.year + y, month=m + 1)
        except ValueError:  # e.g. 31 Jan + 3 months -> clamp to the 1st of next month
            nxt = date(cur.year + y + (m + 1) // 12, (m + 1) % 12 + 1, 1)
        chunk_end = min(nxt - timedelta(days=1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


class CamaraClient:
    """Cached, retrying HTTP client for the Câmara open-data API.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, default ``"data/cache"``
        Directory for cached JSON responses (created if missing).
    base_url : str, optional
        API root, overridable for testing.
    session : requests.Session, optional
        Injected session (handy for mocking).
    max_retries : int, default 5
        Attempts per request before giving up.
    backoff : float, default 1.0
        Base delay in seconds; attempt ``k`` waits ``backoff * 2**k``.
    delay : float, default 0.1
        Pause after each *network* request, to be polite to the server.
    use_cache : bool, default True
        If ``False``, always hit the network (responses are still written).

    Examples
    --------
    >>> client = CamaraClient("data/cache")            # doctest: +SKIP
    >>> deps = client.deputados(legislatura=57)        # doctest: +SKIP
    >>> votes = client.votos("2349947-42")             # doctest: +SKIP
    """

    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        base_url: str = BASE_URL,
        session: requests.Session | None = None,
        max_retries: int = 5,
        backoff: float = 1.0,
        delay: float = 0.1,
        use_cache: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url.rstrip("/")
        self._shared_session = session
        self._local = threading.local()
        self.max_retries = max_retries
        self.backoff = backoff
        self.delay = delay
        self.use_cache = use_cache
        self._lock = threading.Lock()
        self.network_requests = 0
        """int : Number of requests that actually went to the network."""

    # ------------------------------------------------------------- low level
    @property
    def session(self) -> requests.Session:
        """requests.Session : The injected session, or one per thread.

        ``requests.Session`` is not guaranteed thread-safe, so when no session
        is injected each worker thread lazily gets its own.
        """
        if self._shared_session is not None:
            return self._shared_session
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers["Accept"] = "application/json"
        return self._local.session

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode()).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def get_json(self, url: str) -> dict[str, Any]:
        """GET ``url`` and return its decoded JSON body, using the cache.

        Parameters
        ----------
        url : str
            Absolute URL, including the query string. The exact string is the
            cache key, so callers should build URLs deterministically.

        Returns
        -------
        dict
            Parsed JSON response.

        Raises
        ------
        requests.HTTPError
            For 4xx responses (not retried) or after exhausting retries.
        """
        path = self._cache_path(url)
        if self.use_cache and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["body"]

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                body = self._fetch_once(url)
            except _Retryable as err:
                last_err = err.__cause__ or err
                wait = self.backoff * 2**attempt
                log.warning("GET %s failed (%s); retry %d in %.1fs",
                            url, last_err, attempt + 1, wait)
                time.sleep(wait)
                continue
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"url": url, "body": body}, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(path)  # atomic rename: never a half-written cache file
            if self.delay:
                time.sleep(self.delay)
            return body
        raise requests.HTTPError(f"giving up on {url} after {self.max_retries} attempts: {last_err}")

    def _fetch_once(self, url: str) -> dict[str, Any]:
        """One network attempt. Raises :class:`_Retryable` for transient failures."""
        try:
            # Connection errors and truncated chunked bodies surface here.
            resp = self.session.get(url, timeout=60)
        except requests.RequestException as err:
            raise _Retryable from err
        with self._lock:
            self.network_requests += 1
        if resp.status_code == 429:  # rate limited: honour Retry-After if given
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                time.sleep(min(int(retry_after), 60))
        if 400 <= resp.status_code < 500 and resp.status_code != 429:
            resp.raise_for_status()  # client error: retrying won't help
        try:
            resp.raise_for_status()  # 5xx / 429
            return resp.json()  # invalid JSON (truncated body) -> retry
        except (requests.HTTPError, ValueError) as err:
            raise _Retryable from err

    def get_paginated(self, path: str, params: dict[str, Any] | None = None) -> list[dict]:
        """Fetch every page of a list endpoint and concatenate ``dados``.

        Parameters
        ----------
        path : str
            Endpoint path such as ``"/deputados"``.
        params : dict, optional
            Query parameters; ``itens`` defaults to 100 (the API maximum).

        Returns
        -------
        list of dict
            All records across pages.
        """
        params = {"itens": 100, **(params or {})}
        query = urlencode(sorted(params.items()))
        url: str | None = f"{self.base_url}{path}?{query}"
        out: list[dict] = []
        seen: set[str] = set()
        while url:
            # Only follow pagination links that stay on the API we started
            # from, and never revisit a page (a repeated link would otherwise
            # loop forever, served instantly from the cache).
            if not self._same_origin(url):
                raise ValueError(f"refusing to follow pagination link off the API: {url}")
            if url in seen:
                log.warning("pagination loop detected at %s; stopping", url)
                break
            seen.add(url)
            body = self.get_json(url)
            out.extend(body.get("dados", []))
            url = next((ln.get("href") for ln in body.get("links", [])
                        if ln.get("rel") == "next"), None)
        return out

    def _same_origin(self, url: str) -> bool:
        """Return ``True`` if ``url`` has the same scheme and host as the API."""
        a, b = urlsplit(url), urlsplit(self.base_url)
        return (a.scheme, a.netloc) == (b.scheme, b.netloc)

    # ------------------------------------------------------------ endpoints
    def deputados(self, legislatura: int) -> list[dict]:
        """List every deputy who held a seat during ``legislatura``.

        Includes substitutes (*suplentes*) who served only part of the term.

        Parameters
        ----------
        legislatura : int
            Legislature number (e.g. 57 for 2023-2027).

        Returns
        -------
        list of dict
            Records with ``id``, ``nome``, ``siglaPartido``, ``siglaUf``, ...
        """
        return self.get_paginated(
            "/deputados", {"idLegislatura": legislatura, "ordem": "ASC", "ordenarPor": "nome"}
        )

    def votacoes(self, start: date, end: date, orgao: int = PLENARIO_ID) -> list[dict]:
        """List votes held by ``orgao`` between ``start`` and ``end`` (inclusive).

        Parameters
        ----------
        start, end : datetime.date
            Period of interest; split internally into 3-month chunks.
        orgao : int, default :data:`PLENARIO_ID`

        Returns
        -------
        list of dict
            Vote metadata (``id``, ``data``, ``descricao``, ``aprovacao``...),
            de-duplicated by ``id``. Includes symbolic votes.
        """
        seen: dict[str, dict] = {}
        for a, b in date_chunks(start, end):
            for v in self.get_paginated(
                "/votacoes",
                {
                    "idOrgao": orgao,
                    "dataInicio": a.isoformat(),
                    "dataFim": b.isoformat(),
                    "ordem": "ASC",
                    "ordenarPor": "dataHoraRegistro",
                },
            ):
                seen.setdefault(v["id"], v)
        return list(seen.values())

    def votos(self, votacao_id: str) -> list[dict]:
        """Return the individual votes cast in one roll call.

        Parameters
        ----------
        votacao_id : str
            Vote id such as ``"2349947-42"``.

        Returns
        -------
        list of dict
            One record per deputy with ``tipoVoto`` (``"Sim"``, ``"Não"``,
            ``"Abstenção"``, ``"Obstrução"``, ``"Artigo 17"``) and a nested
            ``deputado_`` record. Empty for symbolic votes.
        """
        if not _VOTACAO_ID.fullmatch(str(votacao_id)):
            raise ValueError(f"malformed votacao id {votacao_id!r} (expected e.g. '2349947-42')")
        return self.get_json(f"{self.base_url}/votacoes/{votacao_id}/votos").get("dados", [])

    # ------------------------------------------------------------ bulk files
    def download_bulk(self, kind: str, year: int, refresh: bool = False) -> Path:
        """Download one of the Câmara's yearly bulk CSV files (cached on disk).

        The bulk files hold the same data as the API but cost one request per
        year instead of one per roll call, which avoids the API's rate limit.

        Parameters
        ----------
        kind : {"votacoes", "votacoesVotos"}
            ``"votacoes"`` = vote metadata (incl. ``siglaOrgao``);
            ``"votacoesVotos"`` = every individual vote.
        year : int
        refresh : bool, default False
            Re-download even if cached (use for the still-running current year).

        Returns
        -------
        pathlib.Path
            Path of the local CSV file.
        """
        if kind not in ("votacoes", "votacoesVotos"):
            raise ValueError(f"unknown bulk file kind {kind!r}")
        year = int(year)  # also guarantees nothing odd ends up in the path/URL
        if not 1900 <= year <= 2100:
            raise ValueError(f"implausible year {year}")
        url = f"{BULK_URL}/{kind}/csv/{kind}-{year}.csv"
        dest = self.cache_dir / "bulk" / f"{kind}-{year}.csv"
        if dest.exists() and self.use_cache and not refresh:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        part.unlink(missing_ok=True)
        # The server tends to drop long transfers part-way, so resume with an
        # HTTP Range request. Only attempts that make *no* progress count
        # towards ``max_retries``.
        failures = 0
        total: int | None = None
        while total is None or part.stat().st_size < total:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                with self.session.get(url, stream=True, timeout=120, headers=headers) as resp:
                    with self._lock:
                        self.network_requests += 1
                    resp.raise_for_status()
                    if have and resp.status_code != 206:  # Range ignored: restart
                        have = 0
                    if resp.status_code == 206:
                        total = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
                    else:
                        total = int(resp.headers.get("Content-Length", 0)) or None
                    with open(part, "ab" if have else "wb") as fh:
                        for chunk in resp.iter_content(1 << 20):
                            fh.write(chunk)
                if total is None:  # no length advertised: trust a clean finish
                    break
                if part.stat().st_size <= have:
                    raise requests.ConnectionError("stream ended without new data")
            except requests.RequestException as err:
                progressed = part.exists() and part.stat().st_size > have
                failures = 0 if progressed else failures + 1
                if failures >= self.max_retries:
                    raise requests.HTTPError(f"giving up on {url}: {err}") from err
                wait = self.backoff * 2**failures if not progressed else 0
                log.warning("download %s interrupted at %.1f MB (%s); resuming",
                            url, part.stat().st_size / 1e6 if part.exists() else 0, err)
                time.sleep(wait)
        part.replace(dest)
        return dest
