"""API client: caching, pagination, retries and date chunking (no network)."""

from __future__ import annotations

from datetime import date

import pytest
import requests

from votegraph.api import CamaraClient, date_chunks


class FakeResponse:
    def __init__(self, status=200, body=None, bad_json=False):
        self.status_code = status
        self._body = body
        self._bad_json = bad_json
        self.headers = {}

    def json(self):
        if self._bad_json:
            raise ValueError("truncated")
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)


class FakeSession:
    """Returns queued responses per URL and records every call."""

    def __init__(self, routes):
        self.routes = {k: list(v) for k, v in routes.items()}
        self.calls = []
        self.headers = {}

    def get(self, url, timeout=None):
        self.calls.append(url)
        queue = self.routes[url]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def make_client(tmp_path, routes, **kw):
    return CamaraClient(tmp_path, base_url="http://x", session=FakeSession(routes),
                        backoff=0, delay=0, **kw)


def test_cache_hit_avoids_network(tmp_path):
    c = make_client(tmp_path, {"http://x/a": [FakeResponse(body={"dados": [1]})]})
    assert c.get_json("http://x/a") == {"dados": [1]}
    assert c.get_json("http://x/a") == {"dados": [1]}
    assert c.session.calls == ["http://x/a"] and c.network_requests == 1
    # A fresh client on the same directory also reads from disk.
    c2 = make_client(tmp_path, {})
    assert c2.get_json("http://x/a") == {"dados": [1]}


def test_retries_transient_failures(tmp_path):
    url = "http://x/flaky"
    c = make_client(tmp_path, {url: [FakeResponse(503), FakeResponse(bad_json=True),
                                     FakeResponse(429), FakeResponse(body={"ok": 1})]})
    assert c.get_json(url) == {"ok": 1}
    assert len(c.session.calls) == 4


def test_gives_up_after_max_retries(tmp_path):
    c = make_client(tmp_path, {"http://x/down": [FakeResponse(500)]}, max_retries=3)
    with pytest.raises(requests.HTTPError, match="giving up"):
        c.get_json("http://x/down")
    assert len(c.session.calls) == 3


def test_client_errors_are_not_retried(tmp_path):
    c = make_client(tmp_path, {"http://x/bad": [FakeResponse(400)]})
    with pytest.raises(requests.HTTPError):
        c.get_json("http://x/bad")
    assert len(c.session.calls) == 1


def test_pagination_follows_next_links(tmp_path):
    p1 = "http://x/deputados?idLegislatura=57&itens=100&ordem=ASC&ordenarPor=nome"
    p2 = "http://x/deputados?pagina=2"
    c = make_client(tmp_path, {
        p1: [FakeResponse(body={"dados": [{"id": 1}], "links": [{"rel": "next", "href": p2}]})],
        p2: [FakeResponse(body={"dados": [{"id": 2}], "links": [{"rel": "self", "href": p2}]})],
    })
    assert [d["id"] for d in c.deputados(57)] == [1, 2]


def test_votos_returns_empty_for_symbolic_votes(tmp_path):
    c = make_client(tmp_path, {"http://x/votacoes/9-1/votos": [FakeResponse(body={"dados": []})]})
    assert c.votos("9-1") == []


@pytest.mark.parametrize("start,end", [
    (date(2023, 2, 1), date(2027, 1, 31)),
    (date(2023, 11, 30), date(2024, 6, 1)),
    (date(2024, 1, 31), date(2024, 1, 31)),
])
def test_date_chunks_cover_range_without_gaps(start, end):
    chunks = list(date_chunks(start, end))
    assert chunks[0][0] == start and chunks[-1][1] == end
    for (a, b), (c, _) in zip(chunks, chunks[1:]):
        assert (c - b).days == 1
    for a, b in chunks:
        assert a <= b and (b - a).days <= 92  # API limit: 3 months


# ------------------------------------------------------------ bulk files
class StreamResponse:
    """Streams ``data[start:]`` but breaks the connection after ``cut`` bytes."""

    def __init__(self, data, start, cut):
        self.data, self.start, self.cut = data, start, cut
        self.status_code = 206 if start else 200
        self.headers = ({"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"}
                        if start else {"Content-Length": str(len(data))})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        chunk = self.data[self.start:self.start + self.cut]
        yield chunk
        if self.start + self.cut < len(self.data):
            raise requests.exceptions.ChunkedEncodingError("connection broken")


class FlakyFileSession:
    def __init__(self, data, cut):
        self.data, self.cut, self.ranges = data, cut, []
        self.headers = {}

    def get(self, url, stream=False, timeout=None, headers=None):
        start = int(headers["Range"][6:-1]) if headers and "Range" in headers else 0
        self.ranges.append(start)
        return StreamResponse(self.data, start, self.cut)


def test_bulk_download_resumes_after_dropped_connections(tmp_path):
    data = bytes(range(256)) * 40  # 10 KB, delivered 3 KB at a time
    sess = FlakyFileSession(data, cut=3000)
    c = CamaraClient(tmp_path, session=sess, backoff=0, delay=0, max_retries=2)
    path = c.download_bulk("votacoes", 2023)
    assert path.read_bytes() == data
    assert sess.ranges == [0, 3000, 6000, 9000]  # progress never counts as failure
    # Cached afterwards.
    c.download_bulk("votacoes", 2023)
    assert len(sess.ranges) == 4


def test_bulk_download_rejects_unknown_kind(tmp_path):
    with pytest.raises(ValueError):
        CamaraClient(tmp_path).download_bulk("deputados", 2023)


# ------------------------------------------------------- input hardening
def test_pagination_refuses_links_to_other_hosts(tmp_path):
    p1 = "http://x/deputados?idLegislatura=57&itens=100&ordem=ASC&ordenarPor=nome"
    evil = "http://evil.example/steal"
    c = make_client(tmp_path, {
        p1: [FakeResponse(body={"dados": [], "links": [{"rel": "next", "href": evil}]})],
    })
    with pytest.raises(ValueError, match="refusing"):
        c.deputados(57)
    assert evil not in c.session.calls


def test_pagination_stops_on_repeated_page(tmp_path):
    p1 = "http://x/deputados?idLegislatura=57&itens=100&ordem=ASC&ordenarPor=nome"
    c = make_client(tmp_path, {
        p1: [FakeResponse(body={"dados": [{"id": 1}], "links": [{"rel": "next", "href": p1}]})],
    })
    assert [d["id"] for d in c.deputados(57)] == [1]  # terminates, no infinite loop


def test_query_parameters_are_url_encoded(tmp_path):
    url = "http://x/votacoes?a=1+2%262&itens=100"
    c = make_client(tmp_path, {url: [FakeResponse(body={"dados": [{"ok": 1}]})]})
    assert c.get_paginated("/votacoes", {"a": "1 2&2"}) == [{"ok": 1}]


@pytest.mark.parametrize("bad", ["../../etc/passwd", "123", "1-2/../x", "1-2?x=1", ""])
def test_votos_rejects_malformed_ids(tmp_path, bad):
    c = make_client(tmp_path, {})
    with pytest.raises(ValueError, match="malformed"):
        c.votos(bad)
    assert c.session.calls == []


@pytest.mark.parametrize("bad", ["../x", "2023/../../x", 99999])
def test_bulk_download_rejects_bad_years(tmp_path, bad):
    with pytest.raises(ValueError):
        CamaraClient(tmp_path).download_bulk("votacoes", bad)
