"""A build's network requests, retried in place (T-1979): a reset connection, a timeout, a 429 or a
5xx waits and asks again, so a server's bad minute costs a build seconds rather than the whole row
(Australia's run rebuilt 8 rows when the World Bank reset 9 builds asking at once). Also the
country inputs a run fetches once before its builds (`country_inputs`), so its builds find them
cached.

    python pipeline/netget.py <ISO2>...      fill the country inputs' caches
"""
import json
import os
import sys
import time
import zipfile
from contextlib import contextmanager
from contextvars import ContextVar

import requests

# What every script tells an outside site about itself: no project, person or contact. Not requests' bare default,
# which Overpass answers with 406 or a false 429.
UA = {"User-Agent": "python-requests (open data download)"}
WAITS = (5, 20, 60, 120, 240)  # seconds before each further try: about 7.5 minutes in all
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
# QLever's public copy: query.wikidata.org refuses our scripts (403)
WIKIDATA = "https://qlever.dev/api/wikidata"
WIKIDATA_SOURCE = "https://www.wikidata.org"  # what a source list names, whichever server answered
# Wikidata's own server knows these by itself; QLever must be told
WIKIDATA_PREFIXES = "".join(f"PREFIX {name}: <{iri}>\n" for name, iri in (
    ("wd", "http://www.wikidata.org/entity/"),
    ("wdt", "http://www.wikidata.org/prop/direct/"),
    ("p", "http://www.wikidata.org/prop/"),
    ("ps", "http://www.wikidata.org/prop/statement/"),
    ("pq", "http://www.wikidata.org/prop/qualifier/"),
    ("pqv", "http://www.wikidata.org/prop/qualifier/value/"),
    ("rdfs", "http://www.w3.org/2000/01/rdf-schema#"),
    ("wikibase", "http://wikiba.se/ontology#"),
    ("xsd", "http://www.w3.org/2001/XMLSchema#")))


_offline_zone = ContextVar("offline_zone", default=None)


@contextmanager
def cached_only(city):
    token = _offline_zone.set(city)
    try:
        yield
    finally:
        _offline_zone.reset(token)


def require_download(source, path=None, prepare=None):
    city = _offline_zone.get()
    if city is None:
        return
    message = f"{city}: missing {path or 'input'} from {source} (size unknown offline). Wait for approval before downloading."
    if prepare:
        module = prepare.split(".", 1)[0]
        message += f' From trainworld/pipeline run python -c "import {module}; {prepare}"'
    raise SystemExit(message)


def request(url, method="get", waits=None, ok=(), *, cache_path=None, prepare=None, **kw):
    """requests.<method>(url, **kw), retried after each wait in `waits` (WAITS) on a connection error, a
    timeout or a status in RETRY_STATUS; statuses in `ok` (a 404 that means "none") come back as
    they are. Any other error status raises at once, the last failure after the last wait."""
    require_download(url, cache_path, prepare)
    kw.setdefault("headers", UA)
    kw.setdefault("timeout", 120)
    for n, wait in enumerate(tuple(WAITS if waits is None else waits) + (None,)):
        try:
            r = requests.request(method, url, **kw)
            if r.status_code in ok:
                return r
            if r.status_code not in RETRY_STATUS or wait is None:
                r.raise_for_status()
                return r
            why = f"status {r.status_code}"
        except requests.RequestException as x:
            # an error status raised above is final unless it is one to retry
            resp = getattr(x, "response", None)
            if wait is None or (resp is not None and resp.status_code not in RETRY_STATUS):
                raise
            why = f"{type(x).__name__}"
        print(f"  {url[:120]}: {why}; try {n + 2} in {wait} s", flush=True)
        time.sleep(wait)


def wikidata(query, **kw):
    """The rows (results.bindings) of a SPARQL query about Wikidata; `kw` as `request`'s."""
    headers = {**UA, "Accept": "application/sparql-results+json"}
    r = request(WIKIDATA, method="post", data={"query": WIKIDATA_PREFIXES + query}, headers=headers, **kw)
    return r.json()["results"]["bindings"]


def settle(tmp, path, url):
    """tmp, downloaded from url, in place as path; if another process got there first and Windows will not
    replace a file it has open, theirs stays. An empty file, or a .zip that is not one (a server's outage or
    bot-check page, sent as a 200), is deleted and stops the build: once in place every later build reads it."""
    if os.path.getsize(tmp) == 0 or (path.endswith(".zip") and not zipfile.is_zipfile(tmp)):
        os.remove(tmp)
        raise SystemExit(f"{url}: the server sent an empty or broken file, so nothing was saved. It may be down, or "
                         f"checking for bots: try again later, or fetch it in a browser into {path}")
    try:
        os.replace(tmp, path)
    except OSError:
        if not os.path.exists(path):
            raise
        os.remove(tmp)
    return path


def cached_json(url, path, **kw):
    """`path`, fetched from `url` (a JSON answer) first if it is not on disk; written whole or not
    at all, since builds at once read and fetch the same file."""
    if not os.path.exists(path):
        data = request(url, cache_path=path, prepare=f"netget.cached_json({url!r}, {str(path)!r})", **kw).json()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        settle(tmp, path, url)
    return path


def country_inputs(iso2s):
    """Every national figure a planned row's build fetches, cached once for each country: the World
    Bank's employment and age shares, tertiary enrolment, vulnerable and farm employment and rural people.
    Returns {iso2: error} for those that failed after their retries; a build then asks again itself."""
    import plan_config
    import tier0
    failed = {}
    for iso2 in iso2s:
        for name, fn in (("worldbank", tier0.worldbank), ("tertiary_share", tier0.tertiary_share),
                         ("vulnerable_share", plan_config.vulnerable_share), ("farm_share", plan_config.farm_share),
                         ("rural_share", plan_config.rural_share)):
            try:
                fn(iso2)
            except Exception as x:  # noqa: BLE001
                failed[iso2] = f"{name}: {type(x).__name__} {x}"[:300]
    return failed


if __name__ == "__main__":
    bad = country_inputs(sys.argv[1:])
    for k, v in bad.items():
        print(f"{k}: {v}")
    sys.exit(1 if bad else 0)
