"""Attractions for the game's attractions purpose (T-263 stage 2, notes/T-263.md, docs/demand-rules.md M31).

Writes app/src/game/attractions.json from Wikidata through QLever (qlever.dev; query.wikidata.org
rate-limits and times out on queries this size). An attraction is an item that is an instance of
one of `KINDS` (or a subclass) or of a `DIRECT` class, with coordinates, and is none of `NOT` (nor,
for stations and airports, `NOT_WITH_SUBCLASSES`, a subclass of one, unless it is a museum).
It is a candidate with a visitor figure or `MIN_SITELINKS` sitelinks (Wikipedia editions; T-6922). Its visitors a year are its latest visitor figure (P1174) where it has one, else its share of a
budget (T-1766, `budget`): the outings of the people living within `POP_KM` of it (GHSL, 1 km
world grid) and its country's tourists, shared by Wikipedia page views, one place's share of
the residents' outings topping out near `SHARE_HALF` (T-1905). A lake, hill, island or
reserve that Wikidata also gives a class under "tourist attraction" (West Lake, Huangshan) counts in
spite of its nature class. Kept at
`MIN_VISITORS` or more. Where one attraction lies inside another
(P276 location or P361 part of: the Louvre Museum in the Louvre Palace) or two sit within `SAME_M`
of each other, only the larger is kept: they draw the same visitors. A place that Wikidata or OSM says is gone,
shut, never built or a government office is left out (`gone_ids`), and so is a bank or an uncounted wreck out
at sea (`out_at_sea`). A place whose Wikidata point is out in the water is moved to where its visitors go (`SPOTS`).
Famous mountains, lakes, parks and the like come from a rule of their own (`famous_nature`), on top of the rest.
Output: {"rows": [[qid, name, lon, lat, visitors a year, source, icon], ...]}, source 0 a visitor
figure, 1 the estimate, 2 an OSM place; icon one of `ICONS`; rows with a figure first, each part by visitors,
largest first. Wikidata rows without an English article append a fallback Wikipedia language or null
for no article. Names are the English label, else the multilingual one, else the label most languages share.

Run from the maps root (`--fetch` asks QLever again; otherwise its last answers, kept in
data/built/attractions/wikidata.json, gone.json and nature.json, are reused unless the query changed; page views and the World Bank's
tables are kept in data/built/attractions/views/, and only what is missing there is asked for):
    venv/Scripts/python.exe trainworld/pipeline/attractions_json.py [--fetch] [--report] [--no-osm] [--out <path>] [--views <file>]
`--out` writes the rows there instead of app/src/game/attractions.json. `--views` reads a copy of the page view file
(PV_DUMP) from disk. `--no-osm` reads no OSM places file: no OSM rows, and government offices stay in, since only
OSM's tag tells them.
"""

import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import attractions_osm as aosm  # noqa: E402
import built_dirs  # noqa: E402
import hotel_rooms  # noqa: E402
from netget import UA  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "src" / "game" / "attractions.json"
# The costly answers (Wikidata, people near each place) sit with the page views: a tree's own artifacts folder is
# neither shared nor writable by a worker.
CACHE = ROOT / built_dirs.ATTRACTIONS / "wikidata.json"
EP = "https://qlever.dev/api/wikidata"

MIN_SITELINKS = 5
MIN_VISITORS = 100_000
SAME_M = 100.0
POP_KM = 25
POP_TIF = ROOT / "data" / "raw" / "worldplan" / "GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.tif"
POP_CACHE = ROOT / built_dirs.ATTRACTIONS / "pop25.json"
# Figures for 2020 and 2021 are the pandemic's: an older figure is taken over them.
PANDEMIC = {2020, 2021}

# A place that is nothing else counts only within aosm.REACH_M of a pack's homes or jobs: most are banks out at sea (Dogger Bank), which would
# take a share of their country's tourists and draw nobody.
SHOALS = {"Q28337": "shoal", "Q217101": "spit", "Q498274": "tombolo"}
# With its subclasses (fetch_gone). Only divers go to a wreck this far from every home and job.
SHIPWRECK = "Q852190"
# Wrecks that stay: aground and seen from the shore.
ASHORE = {
    "Q3841717": "MV Panagiotis, on Navagio beach",
    "Q117086872": "Demetrios II, at Paphos",
    "Q5277621": "the Dimitrios, at Gytheio",
    "Q2877353": "SS Oakburn and Bos 400, near Cape Town",
}
# Further than this from every home and job is out in the water.
OFFSHORE_M = 600.0
# With their subclasses.
KINDS = {
    "Q33506": "museum", "Q43501": "zoo", "Q2281788": "aquarium", "Q194195": "amusement park",
    "Q2416723": "theme park", "Q740326": "water park", "Q167346": "botanical garden",
    "Q148319": "planetarium", "Q44539": "temple", "Q5393308": "Buddhist temple",
    "Q845945": "Shinto shrine", "Q842402": "Hindu temple", "Q16970": "church", "Q2977": "cathedral",
    "Q163687": "basilica", "Q32815": "mosque", "Q34627": "synagogue", "Q23413": "castle",
    "Q16560": "palace", "Q57821": "fortification", "Q1440300": "observation tower",
    "Q4989906": "monument", "Q179700": "statue", "Q839954": "archaeological site",
    # T-2666: places people travel to see that the first list missed (Niagara Falls, Son Doong,
    # Pamukkale, the Sydney Opera House, the London Eye); a show cave is a subclass of cave
    "Q34038": "waterfall", "Q35509": "cave", "Q177380": "hot spring", "Q153562": "opera house",
    "Q202570": "Ferris wheel",
    # a wat is not under Buddhist temple in Wikidata
    "Q427287": "wat", "Q13016741": "Khmer temple", "Q21177212": "Khmer temple",
    # Landforms people travel to stand in front of. Not cape, cliff, valley, bay, peninsula or forest: those are
    # mostly articles about geography.
    "Q25391": "dune", "Q150784": "canyon", "Q83471": "geyser", "Q954501": "natural arch",
    "Q631305": "rock formation", **SHOALS,
}
# T-2666: a casino counts even when it is also a hotel (the Las Vegas resorts, Marina Bay Sands),
# unless Wikidata has it demolished or closed (the Stardust, the Riviera).
CASINO = {"Q133215": "casino"}
# Direct class only: the subclasses of tourist attraction run to rides and trails, of tower and
# skyscraper to masts and office blocks.
DIRECT = {"Q570116": "tourist attraction", "Q12518": "tower", "Q11303": "skyscraper"}
# A tower or skyscraper counts only with a visitor figure: it is an attraction for its observation
# deck, and the figure counts the deck's visitors.
NEEDS_FIGURE = {"Q12518", "Q11303"}
# Presidential palaces and headquarters (not royal residences, which open) are open to few: counted only where
# Wikidata has a figure (the White House's tours), never estimated from editions (Zhongnanhai).
RESTRICTED = {"Q2114972": "presidential palace", "Q7540126": "headquarters"}
# Never an attraction, whatever else it is: places people pass through or live in, parks and
# nature (parks draw social trips already, T-196), stadiums and arenas (events, a later stage),
# and buildings whose visitors are their users.
NOT = {
    "Q486972": "human settlement", "Q515": "city", "Q1549591": "big city", "Q5119": "capital",
    "Q123705": "neighbourhood", "Q15243209": "historic district", "Q174782": "square",
    "Q79007": "street", "Q12280": "bridge", "Q158438": "arch bridge", "Q12570": "suspension bridge",
    "Q22698": "park", "Q22746": "urban park", "Q46169": "national park", "Q473972": "protected area",
    "Q8502": "mountain", "Q40080": "beach", "Q23442": "island", "Q4022": "river", "Q23397": "lake",
    "Q483110": "stadium", "Q641226": "arena", "Q1076486": "sports venue", "Q55488": "railway station",
    "Q928830": "metro station", "Q1248784": "airport", "Q3918": "university", "Q7075": "library",
    "Q16917": "hospital", "Q27686": "hotel", "Q11315": "shopping centre", "Q31374": "shopping mall",
    "Q1021645": "office building", "Q1137809": "courthouse", "Q39614": "cemetery",
}
# Of those, an office building with a visitor figure counts (the figure is its observation deck's:
# the Empire State Building), and a stadium or arena that is an archaeological site (the
# Colosseum).
NOT_UNLESS_FIGURE = {"Q1021645"}
NOT_UNLESS_RUIN = {"Q483110", "Q641226", "Q1076486"}
RUIN = "Q839954"
NOT_UNLESS_CASINO = {"Q27686"}
# and a park or protected land that is also one of the kinds (Park Güell's museum, Carlsbad Caverns): people go there for the museum, zoo or cave (T-6922)
NOT_UNLESS_KIND = {"Q22698", "Q22746", "Q46169", "Q473972"}
# Found by reading the largest: figures that count passers-by, and places whose visitors another
# row counts already (the resort beside its parks, a statue inside its monument). Left out.
LEFT_OUT = {
    "Q71719": "Hollywood Walk of Fame: passers-by",
    "Q206521": "Disneyland Paris, the resort: its two parks are rows of their own",
    "Q9202": "Statue of Liberty: the Statue of Liberty National Monument counts its visitors",
    "Q3618777": "Antiquarium in Pompeii: its figure is the whole site's, a row of its own",
    "Q910180": "Mausoleum of the First Qin Emperor: one ticket with the Terracotta Army, which counts them",
    "Q11482253": "Statue of Peace, Seoul: a statue on a pavement, passers-by",
    "Q151952": "Venus de Milo: in the Louvre, which counts its visitors (its location is a Louvre department, not listed)",
    "Q2943": "Sistine Chapel: in the Vatican Museums, which count its visitors (it is part of the Apostolic Palace, not listed)",
    # gone, and Wikidata has no sign of it (T-6986)
    "Q586568": "Church of the Holy Apostles, Istanbul: pulled down in 1461, the Fatih Mosque stands there",
    "Q2008622": "Oatlands Palace: demolished in the 1650s",
    "Q812569": "Baynard's Castle: burnt in 1666; its remains are underground",
    "Q7662965": "Syonan Jinja, Singapore: destroyed in 1945",
    "Q940892": "Guaira Falls: under the Itaipu reservoir",
    "Q28059934": "Shiv Smarak: not built, the state halted the work in January 2019 and no opening date is set",
    # famous nature (T-8634)
    "Q216894": "Mount Arafat: its pilgrims are in the mosques' counts",
    "Q1142729": "Bulgarian Black Sea coast: a whole coast",
    "Q121327032": "Kabul synagogue: shut, its last keeper left in 2021",
    "Q11543654": "Karafuto Shrine: gone, remains only",
    "Q2838250": "Women's prison of Barcelona: gone",
    "Q5052441": "Cathedral of the Immaculate Conception, Burlington: shut in 2018",
    "Q128123107": "2024 Olympic cauldron: in Paris only in summer, for the last time in 2027",
    "Q20182311": "Boulay-Moselle synagogue: shut in 2023",
    "Q65063750": "Prudnik Castle: destroyed, its tower has under 10,000 visitors a year",
    "Q1960702": "Marapi: climbing shut for good in January 2025",
    "Q818475": "Taal Volcano: its point is on the island, which nobody may enter",
    "Q7237726": "Prahladpuri Temple, Multan: in ruins since 1992, not rebuilt",
    "Q1137542": "Fuji-Hakone-Izu National Park: Mount Fuji is a row of its own, and this one's point is about 80 km from it, in Izu",
}
# Wikidata's point is out in the water: where visitors go instead, (lon, lat, the sight).
SPOTS = {
    "Q4921017": (120.68029, 31.31143, "Jinji Lake, Suzhou: its scenic area's park on the west shore"),
    "Q2470528": (119.0333, 29.6020, "Qiandao Lake: the lake town"),
    "Q3595346": (79.84188, 10.81825, "Nagore Dargah: the shrine itself"),
    "Q12603151": (128.87855, 35.23527, "Suro Tomb: in Gimhae"),
    "Q839287": (117.27015, 34.68471, "Nansi Lake: the Weishan Lake visitor centre at the boat pier"),
    "Q835789": (124.42243, 45.20767, "Chagan Lake: the fishing museum in its tourist area"),
}
# A figure above this is a whole institution's (the Smithsonian's 30M) or a slip (281M for the
# Royal Ontario Museum): the place is sized by the budget instead, which stops here too. The largest
# single places are about 20M a year (the Forbidden City, the Grand Palace).
MAX_FIGURE = 25_000_000
# Links (location, part of) join two attractions only this close: the Udvar-Hazy Center is part
# of the National Air and Space Museum 40 km away, and draws its own visitors.
LINK_M = 500.0

# Labels read: English and multilingual first; for a place with neither, the label most of these
# languages share (in Europe and the Americas the place's own name, elsewhere a romanised one).
LANGS = ", ".join(f'"{x}"' for x in "en mul fr de es it pt nl pl sv cs ru tr id vi ja zh ko ar hi".split())

# A lake, hill, island or reserve that Wikidata also gives a class under "tourist attraction" (West
# Lake, Huangshan, a show cave) is an attraction in spite of its nature class, which is in NOT. The
# parks stay out (social trips draw them, T-196).
TOURIST = "Q570116"
SCENIC = {"Q23397": "lake", "Q8502": "mountain", "Q23442": "island", "Q4022": "river", "Q40080": "beach",
          "Q473972": "protected area", "Q46169": "national park", "Q131681": "reservoir", "Q54050": "hill"}

# Famous nature (T-8634, `famous_nature`), with its subclasses, from NATURE_EDITIONS Wikipedia editions.
NATURE_EDITIONS = 20
MOUNTAIN, NATIONAL_PARK, BAY, ISLAND, VALLEY = "Q8502", "Q46169", "Q39594", "Q23442", "Q39816"
NATURE = {MOUNTAIN: "mountain", NATIONAL_PARK: "national park", "Q23397": "lake", BAY: "bay", "Q150784": "canyon", VALLEY: "valley",
          "Q1139493": "inselberg", "Q40080": "beach", "Q45776": "fjord", "Q35666": "glacier",
          "Q631305": "rock formation"}
# Hotels all over them already stand for these. A mountain in one of them still counts, but not an island that is a mountain.
REGIONS = {ISLAND: "island", "Q33837": "archipelago", "Q46831": "mountain range", "Q8514": "desert", "Q4421": "forest"}
BUILT = {"Q486972": "human settlement", "Q44782": "port", "Q811979": "architectural structure"}
# Nobody stands at a park's own point, which is out in the wild: its visitors go to another sight or its hotels.
PARKS = {NATIONAL_PARK: "national park", "Q473972": "protected area"}
# Sights of KINDS that can take a famous sight's visitors, when as famous themselves (Yosemite Falls).
ALSO_SIGHTS = {"Q34038", "Q35509", "Q177380"}
WORLD_HERITAGE = "Q9259"

# The map's icon of a place (T-7064), the last column of its row: the first group here that one of its kinds,
# direct classes or OSM tag (tourism=*, historic=*) falls in, "other" where none does.
ICONS = {
    "mosque": {"Q32815"},
    "church": {"Q16970", "Q2977", "Q163687"},
    "synagogue": {"Q34627"},
    "temple": {"Q44539", "Q5393308", "Q845945", "Q842402", "Q427287", "Q13016741", "Q21177212"},
    "casino": {"Q133215"},
    "amusement": {"Q194195", "Q2416723", "Q740326", "Q43501", "Q2281788", "theme_park", "zoo", "aquarium"},
    "theatre": {"Q153562"},
    "tower": {"Q1440300", "Q202570", "Q12518", "Q11303"},
    "castle": {"Q23413", "Q16560", "Q57821", "castle", "fort"},
    "ruins": {"Q839954", "archaeological_site"},
    "museum": {"Q33506", "Q148319", "museum"},
    "monument": {"Q4989906", "Q179700"},
    "nature": {"Q34038", "Q35509", "Q177380", "Q167346", "Q25391", "Q150784", "Q83471", "Q954501", *SHOALS, *SCENIC, *NATURE},
    "other": set(),
}


def icon(kinds):
    return next((g for g, ks in ICONS.items() if kinds & ks), "other")


PREFIX = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""


def run(query):
    body = urllib.parse.urlencode({"query": PREFIX + query}).encode()
    req = urllib.request.Request(EP, data=body, headers={**UA, "Accept": "application/sparql-results+json", "Content-Type": "application/x-www-form-urlencoded"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            print(f"(429, waiting {60 * (attempt + 1)} s)", end=" ", flush=True)
            time.sleep(60 * (attempt + 1))
    out = []
    for b in data["results"]["bindings"]:
        row = {k: v["value"] for k, v in b.items()}
        for k, v in b.items():
            if "xml:lang" in v:
                row[k + "_lang"] = v["xml:lang"]
        out.append(row)
    return out


def qid(uri):
    return uri.rsplit("/", 1)[-1]


PATTERN = f"""{{ VALUES ?k {{ {" ".join("wd:" + k for k in KINDS)} }} ?s wdt:P31/wdt:P279* ?k }}
  UNION {{ VALUES ?k {{ {" ".join("wd:" + k for k in DIRECT)} }} ?s wdt:P31 ?k }}
  UNION {{ VALUES ?k {{ {" ".join("wd:" + k for k in CASINO)} }} ?s wdt:P31/wdt:P279* ?k . FILTER NOT EXISTS {{ ?s wdt:P576 ?gone }} }}
  UNION {{ ?s wdt:P31 ?k . ?k wdt:P279+ wd:{TOURIST} . VALUES ?n {{ {" ".join("wd:" + n for n in SCENIC)} }} ?s wdt:P31/wdt:P279* ?n }}
  ?s wdt:P625 ?g ; wikibase:sitelinks ?sl .
  FILTER(?sl >= {MIN_SITELINKS} || EXISTS {{ ?s wdt:P1174 ?any }})"""


def figures_query(pattern):
    return f"SELECT DISTINCT ?s ?v ?t ?r WHERE {{ {pattern} ?s p:P1174 ?st . ?st ps:P1174 ?v ; wikibase:rank ?r . OPTIONAL {{ ?st pq:P585 ?t }} }}"


def countries_query(pattern):
    return f"SELECT DISTINCT ?s ?cc WHERE {{ {pattern} ?s wdt:P17 ?c . ?c wdt:P297 ?cc }}"


def labels_query(ids):
    return f"SELECT ?s ?l WHERE {{ VALUES ?s {{ {' '.join('wd:' + s for s in ids)} }} ?s rdfs:label ?l FILTER(LANG(?l) IN ({LANGS})) }}"


def fetch(raw):
    """Asks for each part `raw` lacks, keeping the answers after each. Answers kept for another PATTERN
    are not reused."""
    if raw.get("pattern") != PATTERN:
        raw.clear()
        raw["pattern"] = PATTERN
    for name, query in [
        ("items", f"SELECT DISTINCT ?s ?k ?g ?sl WHERE {{ {PATTERN} }}"),
        ("classes", f"SELECT DISTINCT ?s ?c WHERE {{ {PATTERN} ?s wdt:P31 ?c }}"),
        ("figures", figures_query(PATTERN)),
        ("links", f"SELECT DISTINCT ?s ?o WHERE {{ {PATTERN} {{ ?s wdt:P276 ?o }} UNION {{ ?s wdt:P361 ?o }} }}"),
        ("countries", countries_query(PATTERN)),
    ]:
        if name in raw:
            continue
        print(f"{name}...", end=" ", flush=True)
        raw[name] = run(query)
        print(len(raw[name]), flush=True)
        keep(raw)
    # the labels by batches of items: asked for all at once QLever answers 429
    ids = sorted({qid(r["s"]) for r in raw["items"]})
    raw.setdefault("labels", [])
    raw.setdefault("labelled", 0)
    for at in range(raw["labelled"], len(ids), LABEL_BATCH):
        print(f"labels {at}...", end=" ", flush=True)
        rows = run(labels_query(ids[at : at + LABEL_BATCH]))
        print(len(rows), flush=True)
        raw["labels"] += rows
        raw["labelled"] = at + LABEL_BATCH
        keep(raw)
    # T-2896 (4): the items' classes' superclasses among NOT and the kinds, so a subclass of a NOT
    # class (dead-end railway station under railway station: Moscow Kiyevsky) is left out too
    classes = sorted({qid(r["c"]) for r in raw["classes"]})
    raw.setdefault("ancestors", [])
    raw.setdefault("ancestored", 0)
    tops = " ".join("wd:" + k for k in NOT.keys() | KINDS.keys() | CASINO.keys() | DIRECT.keys())
    for at in range(raw["ancestored"], len(classes), LABEL_BATCH):
        print(f"superclasses {at}...", end=" ", flush=True)
        values = " ".join("wd:" + c for c in classes[at : at + LABEL_BATCH])
        rows = run(f"SELECT DISTINCT ?c ?n WHERE {{ VALUES ?c {{ {values} }} VALUES ?n {{ {tops} }} ?c wdt:P279+ ?n }}")
        print(len(rows), flush=True)
        raw["ancestors"] += rows
        raw["ancestored"] = at + LABEL_BATCH
        keep(raw)
    return raw


# What says a place can't be visited (gone_ids): Wikidata's dissolved (P576) and official closing (P3999) dates and
# state of use (P5817), kept apart from CACHE so they can be asked for without asking the rest again.
GONE_CACHE = ROOT / built_dirs.ATTRACTIONS / "gone.json"
RUINS = "Q109607"
GONE_STATES = {"Q56556915": "demolished or destroyed"}
# These take out only a BUSINESS, which nobody visits once it is shut: ruined castles, Alcatraz and the Berlin Wall
# have them too.
CLOSED_STATES = {"Q104664889": "permanently closed", "Q63065035": "abandoned", "Q55570340": "closed to the public",
                 "Q56651571": "out of service"}
BUSINESS = {"Q33506", "Q43501", "Q2281788", "Q194195", "Q2416723", "Q740326", "Q148319", "Q133215", "Q153562", "Q202570",
            "Q1440300"}
# Not "under construction": Legoland Shanghai has it and is open.
PROPOSED_STATES = {"Q811683": "proposed building or structure"}
DESTROYED = "Q19860854"  # the class "destroyed building or structure"
# Found by reading the largest left out as gone: a closed prison or camp that is now a museum or memorial, and
# places that stand, with a closing sign and nothing gone_ids would spare them for.
STILL_STANDING = {
    "Q1142661": "Alcatraz", "Q850268": "Tuol Sleng", "Q1359941": "Hoa Lo Prison", "Q152802": "Buchenwald",
    "Q190497": "Ulucanlar Prison Museum", "Q968028": "Tomb of the Virgin Mary", "Q425622": "St. Nicholas Church, Hamburg",
    "Q856262": "Bibi-Heybat Mosque", "Q471946": "Shakespeare's New Place", "Q12072724": "West Somerset Railway",
    "Q10986155": "Horsens Statsfaengsel",
}


def ask_kept(path, pattern, fresh, queries):
    """The answers to `queries` [(name, query)] kept in `path`, asking for those it lacks; all of them when `fresh` or
    when it was kept for another pattern."""
    have = {} if fresh or not path.exists() else json.loads(path.read_text(encoding="utf-8"))
    if have.get("pattern") != pattern:
        have = {"pattern": pattern}
    for name, query in queries:
        if name in have:
            continue
        print(f"{name}...", end=" ", flush=True)
        have[name] = run(query)
        print(len(have[name]), flush=True)
        path.write_text(json.dumps(have), encoding="utf-8")
    return have


def fetch_gone(fresh):
    return ask_kept(GONE_CACHE, PATTERN, fresh, [
        ("dissolved", f"SELECT DISTINCT ?s ?p ?t WHERE {{ {PATTERN} VALUES ?p {{ wdt:P576 wdt:P3999 }} ?s ?p ?t }}"),
        ("state", f'SELECT DISTINCT ?s ?u ?l WHERE {{ {PATTERN} ?s wdt:P5817 ?u OPTIONAL {{ ?u rdfs:label ?l FILTER(LANG(?l) = "en") }} }}'),
        ("wrecks", f"SELECT ?s WHERE {{ ?s wdt:P279* wd:{SHIPWRECK} }}"),
        ("standing", f"""SELECT DISTINCT ?s WHERE {{ {PATTERN}
  {{ ?s wdt:P576|wdt:P3999 ?t }} UNION {{ ?s wdt:P31 wd:{DESTROYED} }} UNION {{ VALUES ?u {{ {" ".join("wd:" + u for u in CLOSED_STATES)} }} ?s wdt:P5817 ?u }}
  {{ ?s wdt:P31/wdt:P279* wd:{RUINS} }} UNION {{ ?s wdt:P1435 ?h }} }}"""),
    ])


NATURE_CACHE = ROOT / built_dirs.ATTRACTIONS / "nature.json"
NATURE_PATTERN = f"""VALUES ?n {{ {" ".join("wd:" + k for k in NATURE)} }} ?s wdt:P31/wdt:P279* ?n ; wdt:P625 ?g ; wikibase:sitelinks ?sl .
  FILTER(?sl >= {NATURE_EDITIONS})"""
NATURE_CLASSES = " ".join("wd:" + k for k in (*{**NATURE, **REGIONS, **BUILT, **PARKS}, RUIN))


def fetch_nature(fresh):
    pattern = f"{NATURE_PATTERN} {NATURE_CLASSES}"
    have = ask_kept(NATURE_CACHE, pattern, fresh, [
        ("items", f"SELECT DISTINCT ?s ?k ?g ?sl WHERE {{ {{ SELECT DISTINCT ?s ?g ?sl WHERE {{ {NATURE_PATTERN} }} }} VALUES ?k {{ {NATURE_CLASSES} }} ?s wdt:P31/wdt:P279* ?k }}"),
        ("heritage", f"SELECT DISTINCT ?s WHERE {{ {NATURE_PATTERN} ?s wdt:P1435 wd:{WORLD_HERITAGE} }}"),
        ("figures", figures_query(NATURE_PATTERN)),
        ("countries", countries_query(NATURE_PATTERN)),
        # normalized to metres: some heights are in feet
        ("heights", "PREFIX psn: <http://www.wikidata.org/prop/statement/value-normalized/> "
                    f"SELECT DISTINCT ?s ?h WHERE {{ {NATURE_PATTERN} ?s p:P2044/psn:P2044/wikibase:quantityAmount ?h }}"),
    ])
    # by id: QLever fails on the pattern joined with every label
    return ask_kept(NATURE_CACHE, pattern, False, [("labels", labels_query(sorted({qid(r["s"]) for r in have["items"]})))])


def gone_ids(have, by, offices):
    """{place: the sign that it can't be visited}, for the places with one and nothing to say they are visited all the
    same. An end date is also a closed prison's, a castle's last lord's, a church's earlier building's (Alcatraz, Osaka
    Castle, Hagia Sophia), so a place that ended, was destroyed or closed stays if it is a ruin or archaeological site
    (Pompeii, the Old Summer Palace), has a heritage designation (P1435), or a visitor figure (from after the date,
    where there is one); a date in a year to come is no sign yet. An official closing date (P3999) is a sign for a
    BUSINESS only: on a church it is mostly the year a state shut it. None of that opens a government office (the Istana
    is a listed monument): only a museum in it does. `offices`: the Q-ids OSM tags as one."""
    standing = {qid(r["s"]) for r in have["standing"]} | STILL_STANDING.keys()
    states, ended = {}, {}
    for r in have["state"]:
        states.setdefault(qid(r["s"]), set()).add(qid(r["u"]))
    for r in have["dissolved"]:
        if year_of(r["t"]) <= time.localtime().tm_year:
            ended.setdefault(qid(r["s"]), []).append((qid(r["p"]), year_of(r["t"])))
    out = {}
    for s, it in by.items():
        state = states.get(s, set())
        ends = [y for p, y in ended.get(s, ()) if p == "P576" or it["kinds"] & BUSINESS]
        stands = s in standing or RUIN in it["kinds"]
        counted = figure(it["figs"])[0] is not None
        signs = {
            "demolished": state & GONE_STATES.keys(),
            "end or closing date": not stands and any(all(year_of(f.get("t")) <= y for f in it["figs"]) for y in ends),
            "destroyed": not (stands or counted) and DESTROYED in it["classes"],
            "closed business": not (stands or counted) and state & CLOSED_STATES.keys() and it["kinds"] & BUSINESS,
            "proposed": state & PROPOSED_STATES.keys(),
            "government office": s in offices and MUSEUM not in it["kinds"],
        }
        if sign := next((k for k, hit in signs.items() if hit), None):
            out[s] = sign
    return out


# The NOT classes whose subclasses are left out too: places people pass through. Every subclass of
# the others was tried (T-2896) and took out real places by the hundred: national monuments under
# protected area, ancient cities under human settlement, botanical gardens, abbeys once hospitals.
NOT_WITH_SUBCLASSES = {"Q55488", "Q928830", "Q1248784"}
# A museum in an old station building stays (Hong Kong Railway Museum, Skopje's city museum).
MUSEUM = "Q33506"


def not_classes(raw):
    """{class: (the NOT classes it is, those among NOT_WITH_SUBCLASSES it falls under)}, and the set
    of classes that are or fall under MUSEUM. A class under one of the kinds too inherits none: the
    kinds' subclasses are what the query looks for."""
    up = {}
    for r in raw.get("ancestors", []):
        up.setdefault(qid(r["c"]), set()).add(qid(r["n"]))
    wanted = KINDS.keys() | CASINO.keys() | DIRECT.keys()
    out, museums = {}, set()
    for c in {qid(r["c"]) for r in raw["classes"]}:
        anc = up.get(c, set())
        if c == MUSEUM or MUSEUM in anc:
            museums.add(c)
        own = {c} & NOT.keys()
        inherited = set() if anc & wanted or c in wanted else anc & NOT_WITH_SUBCLASSES
        if own or inherited:
            out[c] = (own, inherited)
    return out, museums


LABEL_BATCH = 2000

# Page views (T-1766): each place's article in English and in its country's own languages, kept
# in data/built/attractions/views/ (hours to fetch: a wipe of data/work must not lose them).
PV_DIR = ROOT / built_dirs.ATTRACTIONS / "views"
PV_DUMP = "https://dumps.wikimedia.org/other/pageview_complete/monthly/2026/2026-09/pageviews-202609-user.bz2"
PV_COPY = None  # --views' copy of it on disk
# A country's own Wikipedia editions; English for every place besides.
LANG_OF = {
    "CN": "zh", "TW": "zh", "HK": "zh", "MO": "zh", "SG": "zh", "JP": "ja", "KR": "ko", "KP": "ko", "VN": "vi", "TH": "th",
    "ID": "id", "MY": "ms", "PH": "tl", "KH": "km", "LA": "lo", "MM": "my", "IN": "hi", "PK": "ur", "BD": "bn", "NP": "ne",
    "LK": "si", "IR": "fa", "AF": "fa", "TR": "tr", "IL": "he", "GR": "el", "CY": "el", "RU": "ru", "BY": "ru", "KZ": "ru",
    "UA": "uk", "PL": "pl", "CZ": "cs", "SK": "sk", "HU": "hu", "RO": "ro", "MD": "ro", "BG": "bg", "RS": "sr", "HR": "hr",
    "BA": "sh", "ME": "sr", "SI": "sl", "MK": "mk", "AL": "sq", "XK": "sq", "LT": "lt", "LV": "lv", "EE": "et", "FI": "fi",
    "SE": "sv", "NO": "no", "DK": "da", "IS": "is", "DE": "de", "AT": "de", "CH": "de", "LI": "de", "LU": "fr", "NL": "nl",
    "BE": "nl fr", "FR": "fr", "MC": "fr", "IT": "it", "SM": "it", "VA": "it", "MT": "mt", "ES": "es", "AD": "ca", "PT": "pt",
    "BR": "pt", "AO": "pt", "MZ": "pt", "MX": "es", "AR": "es", "CL": "es", "CO": "es", "PE": "es", "VE": "es", "EC": "es",
    "BO": "es", "PY": "es", "UY": "es", "CU": "es", "DO": "es", "GT": "es", "HN": "es", "SV": "es", "NI": "es", "CR": "es",
    "PA": "es", "PR": "es", "EG": "ar", "SA": "ar", "AE": "ar", "QA": "ar", "KW": "ar", "BH": "ar", "OM": "ar", "YE": "ar",
    "JO": "ar", "LB": "ar", "SY": "ar", "IQ": "ar", "LY": "ar", "TN": "ar fr", "DZ": "ar fr", "MA": "ar fr", "SD": "ar",
    "GE": "ka", "AM": "hy", "AZ": "az", "UZ": "uz", "MN": "mn", "ET": "am", "SN": "fr", "CI": "fr", "CM": "fr", "CD": "fr",
    "MG": "fr", "HT": "fr",
}


def sitelinks(ids):
    """Article titles by wiki (the English one and every LANG_OF one) for each item, kept in
    PV_DIR/sitelinks.json."""
    path = PV_DIR / "sitelinks.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"done": [], "by": {}}
    done = set(have["done"])
    todo = [s for s in ids if s not in done]
    wikis = sorted({"en", *(w for v in LANG_OF.values() for w in v.split())})
    parts = " ".join(f"<https://{w}.wikipedia.org/>" for w in wikis)
    for at in range(0, len(todo), LABEL_BATCH):
        batch = todo[at : at + LABEL_BATCH]
        print(f"sitelinks {at}/{len(todo)}...", end=" ", flush=True)
        values = " ".join("wd:" + s for s in batch)
        rows = run(f"""PREFIX schema: <http://schema.org/>
SELECT ?s ?w ?t WHERE {{ VALUES ?s {{ {values} }} VALUES ?w {{ {parts} }} ?a schema:about ?s ; schema:isPartOf ?w ; schema:name ?t }}""")
        print(len(rows), flush=True)
        for r in rows:
            have["by"].setdefault(qid(r["s"]), {})[r["w"].split("//")[1].split(".")[0]] = r["t"]
        have["done"] += batch
        PV_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(have, ensure_ascii=False), encoding="utf-8")
        time.sleep(3)
    return have["by"]


def views_copy(path):
    """--views' file, refused unless it bears PV_DUMP's own name: another month's dump, or the spider or automated one,
    would be saved as these views for good."""
    path, name = pathlib.Path(path), PV_DUMP.rsplit("/", 1)[-1]
    if path.name != name or not path.is_file():
        raise SystemExit(f"--views needs the file named {name}; {path} is not it.")
    return path


def dump_bytes():
    """The compressed page view dump, piece by piece: PV_COPY's once where there is one, else the download's, going on
    from where a dropped line left it."""
    if PV_COPY:
        with PV_COPY.open("rb") as f:
            while chunk := f.read(1 << 20):
                yield chunk
        return
    at = 0
    while True:
        req = urllib.request.Request(PV_DUMP, headers={**UA, "Range": f"bytes={at}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                while chunk := r.read(1 << 20):
                    at += len(chunk)
                    yield chunk
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if 400 <= getattr(e, "code", 0) < 500:
                raise SystemExit(f"{PV_DUMP} was refused ({e}). Download it by hand and pass it with --views <file>.")
            print(f"  ({e}; going on from {at:,})", flush=True)
            time.sleep(10)


def pageviews(articles):
    """Views a year of each (wiki, title): a month's user views from Wikimedia's monthly
    pageview dump (PV_DUMP, about 6 GB, read as it downloads and never kept) times 12. The API
    allows a client that names no contact 10 requests a minute and about 10 titles a request, so
    13,000 places would take hours. Kept in PV_DIR/pageviews.json as "wiki:title"; a title the
    month never saw is 0; a run asks the dump again only for articles missing there."""
    import bz2

    path = PV_DIR / "pageviews.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    want = {f"{w}.wikipedia {t.replace(' ', '_')}".encode(): f"{w}:{t}" for w, t in articles if f"{w}:{t}" not in have}
    if not want:
        return have
    wikis = {k.split(b" ")[0] for k in want}
    source = PV_COPY or PV_DUMP
    print(f"page views of {len(want)} articles from {source}...", flush=True)
    got = dict.fromkeys(want.values(), 0)
    dec, at, tail, t0 = bz2.BZ2Decompressor(), 0, b"", time.time()
    try:
        for chunk in dump_bytes():
            at += len(chunk)
            lines = (tail + dec.decompress(chunk)).split(b"\n")
            tail = lines.pop()
            for line in lines:
                p = line.split(b" ")
                if len(p) == 6 and p[0] in wikis and (k := p[0] + b" " + p[1]) in want:
                    got[want[k]] += int(p[4])
            if at % (500 << 20) < (1 << 20):
                print(f"  {at / 1e9:.1f} GB, {time.time() - t0:.0f} s", flush=True)
            if dec.eof:
                break
    except OSError as e:
        raise SystemExit(f"{source} could not be read ({e}). No page views were saved.")
    if not dec.eof:
        raise SystemExit(f"{source} is empty or cut off. No page views were saved.")
    if PV_COPY and not any(got.values()):
        raise SystemExit(f"{source} has none of the {len(want)} articles asked for, so it is not the page view dump. No page views were saved.")
    have.update({k: v * 12 for k, v in got.items()})
    PV_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(have, ensure_ascii=False), encoding="utf-8")
    return have


WB_API = "https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&per_page=20000&date={year}"


def world_bank(ind, year):
    """A World Bank indicator by ISO2 country for one year, kept in PV_DIR/<ind>-<year>.json."""
    path = PV_DIR / f"{ind}-{year}.json"
    if not path.exists():
        req = urllib.request.Request(WB_API.format(ind=ind, year=year), headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)[1]
        PV_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({d["country"]["id"]: d["value"] for d in data if d["value"] is not None}), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def keep(raw):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(raw), encoding="utf-8")
    time.sleep(3)


def point(wkt):
    """Longitude and latitude, or None for a point on another globe or none at all."""
    if wkt.startswith("<") or "(" not in wkt or ")" not in wkt:
        return None
    lon, lat = wkt[wkt.index("(") + 1 : wkt.index(")")].split()[:2]
    return float(lon), float(lat)


def year_of(t):
    try:
        return int(t.lstrip("+")[:4])
    except (AttributeError, ValueError):
        return 0


def figure(rows):
    """The latest visitor figure, a dated one outside the pandemic years first; ties to the
    largest. Deprecated statements are skipped."""
    rows = [r for r in rows if not r.get("r", "").endswith("DeprecatedRank") and not r["v"].startswith("http")]
    if not rows:
        return None, 0
    best = max(rows, key=lambda r: (year_of(r.get("t")) not in PANDEMIC | {0}, year_of(r.get("t")), float(r["v"])))
    return float(best["v"]), year_of(best.get("t"))


def name_of(labels):
    if "en" in labels:
        return labels["en"]
    if "mul" in labels:
        return labels["mul"]
    count = {}
    for v in labels.values():
        count[v] = count.get(v, 0) + 1
    return max(count, key=lambda v: (count[v], -len(v))) if count else None


def metres(a, b):
    return aosm.metres(a["lon"], a["lat"], b["lon"], b["lat"])


def people_within(points):
    """People within POP_KM of each (lon, lat), from the 1 km GHSL world grid; a circle in the
    grid's own metres (Mollweide, equal-area: distances are right to a few percent in the
    populated latitudes). Answers are kept in POP_CACHE by rounded position."""
    cache = json.loads(POP_CACHE.read_text(encoding="utf-8")) if POP_CACHE.exists() else {}
    key = lambda p: f"{p[0]:.4f},{p[1]:.4f}"
    todo = sorted({key(p): p for p in points if key(p) not in cache}.items())
    if todo:
        import numpy as np
        import pyproj
        import rasterio
        from rasterio.windows import Window

        print(f"people near {len(todo)} places...", end=" ", flush=True)
        to_grid = pyproj.Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
        with rasterio.open(POP_TIF) as ds:
            cell = abs(ds.transform.a)
            h = int(POP_KM * 1000 / cell) + 1
            yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
            inside = np.hypot(xx, yy) * cell <= POP_KM * 1000
            for k, (lon, lat) in todo:
                col, row = ~ds.transform * to_grid.transform(lon, lat)
                w = ds.read(1, window=Window(int(col) - h, int(row) - h, 2 * h + 1, 2 * h + 1), boundless=True, fill_value=0)
                cache[k] = float(w[inside & (w > 0)].sum())
        POP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        POP_CACHE.write_text(json.dumps(cache), encoding="utf-8")
        print("done", flush=True)
    return [cache[key(p)] for p in points]


# Visits from a budget (T-1766, notes/T-1766.md). Each place's visits a year are its share of two
# pools by its page views (English and its country's own editions): the outings of the people
# within POP_KM (OUTINGS each a year, shared among the places within POP_KM of the place and
# UNLISTED views' worth of places not on the list, by views to LOCAL_POWER, one place's share topping
# out near SHARE_HALF), and its country's tourists (international arrivals plus DOMESTIC trips a
# resident a year, each seeing SEEN listed places, shared among the country's places by views to
# TOURIST_POWER beside UNLISTED_T views a resident of places not on the list, T-7070). A country's
# tourists see its own places: one world pool sent Italy's, France's and Britain's far more visits
# than their own tourists make (Rome 169M a year) and Saudi Arabia's pilgrims to the world's places.
# A trip sees more listed places where more are listed for each trip (Italy's, Britain's): SEEN times the
# country's listed weight per trip against the world's, to SEEN_POWER (0 would be a fixed SEEN a trip, 1 one
# world pool again). Global constants, set against the places with a Wikidata figure (check(),
# notes/T-7070.md); arrivals and people by country are the World Bank's.
OUTINGS = 6.0
DOMESTIC = 1.0
SEEN = 2.0
SEEN_POWER = 0.5
UNLISTED_T = 1.0
# Page views of a place with no article in English or its country's languages: this many a
# Wikipedia edition that writes about it.
VIEWS_PER_EDITION = 300
# Views of the most famous (the Eiffel Tower's 2M a year) run far ahead of their visitors, so
# tourists follow a low power; in town the best known draws more than its views' share.
TOURIST_POWER = 0.4
LOCAL_POWER = 1.3
# Views a year of the places not on the list, for each person living near: a city with few places
# listed (Luoyang, Shanghai) does not pour all its people's outings into them.
UNLISTED = 0.03
# A place's share s of its residents' outings counts as s / (1 + s / SHARE_HALF), so it tops out near
# SHARE_HALF (T-1905): against the Wikidata figures the budget ran x0.7 where s is under 2% and x3
# (a tenth of places x10) where it is over 30%, the lone listed place of a town (Okazaki Castle 7.7M
# against the park's 1.5M) or of a city that lists few (Nagoya Castle 10.8M against 2.2M). China's
# places, which read low on views (Wikipedia is blocked there), fall from x0.43 to x0.2 of their
# figures: their few listed places had made up for it (notes/T-1905.md).
SHARE_HALF = 0.05
# Residents' outings times this where the country's own people hardly read Wikipedia, so views understate
# visits (T-1935; Anita 2026-11-02: per-country attraction factors are fine): mainland China blocks
# it (its 18 figures sat at a median x0.19 of the budget), South Korea reads Namuwiki (7 figures,
# x0.30; Gyeongbokgung's 6.9M a year, 2025, held it to 2.5). Not the tourists: a country's are its
# arrivals and people however its places are read. An
# observation tower is not scaled: its views come from abroad and its lifts hold its visitors (the
# Oriental Pearl Tower about 3.4M a year, its 100 millionth in its 30th year).
COUNTRY_SCALE = {"CN": 5.0, "KR": 2.5}
OBSERVATION_TOWER = "Q1440300"
# Not scaled either (T-2666): a big wheel's cabins and an opera house's seats hold their visitors
# (the Guangzhou Opera House came to 19.6M and the Star of Nanchang to 8.1M with the x5).
NOT_SCALED = {OBSERVATION_TOWER, "Q202570", "Q153562"}
# Hong Kong and Macau, which Wikidata puts in CN, by lon/lat box: they read Wikipedia freely (HK's figures
# x0.4-0.7) and have arrivals of their own.
NOT_MAINLAND = {"HK": (113.82, 22.13, 114.45, 22.57), "MO": (113.52, 22.10, 113.61, 22.22)}
ARRIVALS_YEAR = 2019
# Not in the World Bank's tables (UNWTO 2019; the Ministry of the Interior's population).
NOT_IN_WB = {"TW": (11_864_000, 23_603_000)}
# City-states whose visitors stay across the border share their neighbour's tourists (Monaco's are the Riviera's).
POOL_OF = {"SM": "IT", "MC": "FR"}

# Visitors a year by a count Wikidata lacks (a ceiling where a row says so), past MAX_FIGURE (T-7070). The two holy mosques: the General
# Authority for the Care of the Grand Mosque and the Prophet's Mosque counts worshippers a month (Masjid al-Haram
# 26-35M a month outside Ramadan, Jumada al-Awwal 1447 25,987,679, Muharram 27,531,599, Ramadan 1446 75,573,928;
# the Prophet's Mosque Jumada al-Awwal 1447 23,296,185, Muharram 21,576,200, Rajab 25,074,929), about 1M and
# 750,000 a day. Each prayer is counted and people stay between prayers: half is taken as visits (Anita 12-18).
# The third value: whether the row is spared AREA_MAX (Anita 12-18: Mecca and Medina are; their pilgrims come
# from far away). Mount Siguniang and Mesa Verde are spared too: few people live near, so the limit would cut their
# counts to a fraction.
FIGURES = {
    "Q428858": (182_500_000, 2025, True), "Q486080": (137_000_000, 2025, True),
    # Natural sights and others Wikidata has no count for. Chinese and Vietnamese counts are visits, and some stop before
    # the year's end.
    "Q216059": (8_000_000, 2025, False),  # Mount Tai, over 8M visits: Dazhong News
    "Q2410894": (7_609_800, 2025, False),  # Sayram Lake, visits to 17 December: Xinhua
    "Q120314": (7_274_400, 2025, False),  # Mount Wutai, visits: Huanqiu
    "Q4111": (6_028_000, 2025, False),  # Jiuzhaigou, visits to 24 October: Science and Technology Daily
    "Q3861073": (5_500_000, 2024, False),  # Tianmen Mountain, over 5.5M visits: Hunan Daily
    "Q134927": (4_749_700, 2023, False),  # Mount Emei, visits: broker reports on the operator
    "Q3895620": (3_815_500, 2024, False),  # Zhangjiajie, buyers of the park bus ticket: the operator's annual report
    "Q190128": (3_400_000, 2025, False),  # Ha Long Bay, about 3.4M visits: Bao Moi
    "Q622616": (2_880_100, 2025, False),  # Mount Lu, ticket buyers: China News
    "Q832362": (2_565_466, 2026, True),  # Mount Siguniang, visitors to 19 December: Sichuan Daily's Chuanguan News
    "Q83497": (1_905_649, 2025, False),  # Mount Rushmore, visits: KRDO
    "Q23513": (893_000, 2025, False),  # Phong Nha-Ke Bang, visits: the park board in Dau Tu
    "Q1466242": (654_786, 2024, False),  # Ranthambore, visitors 2023-24: Deccan Herald
    "Q192017": (525_000, 2024, False),  # Monument Valley, nearly 525,000 visitors: Navajo Nation Parks in the Spokesman-Review
    "Q237128": (463_130, 2025, True),  # Mesa Verde, visits: National Park Service, KSJD
    "Q16466024": (299_831, 2025, False),  # Annapurna, foreigners in the conservation area: ACAP
    "Q1480481": (255_000, 2025, False),  # Kanha, visitors: Free Press Journal
    "Q40729": (199_125, 2025, False),  # Wadi Rum, visitors to November: Ministry of Tourism in Jordan News
    "Q665110": (166_300, 2025, False),  # Bandipur, visitors: News Karnataka
    "Q1973199": (150_000, 2011, False),  # Timna, about 150,000 visitors a year: Israel21c
    "Q2749982": (110_000, 2026, False),  # Sao Cristovao palace, over 110,000 from 21 June to October: Diario do Rio
    "Q39739": (106_000, 2026, False),  # Aconcagua park, over 106,000 in the season 2025-26: Diario Uno
    # under MIN_VISITORS, so these leave the list
    "Q750251": (96_927, 2024, False),  # Chapada dos Veadeiros, visitors: ICMBio in Mais Goias
    "Q917369": (66_000, 2025, False),  # Huascaran park, visitors July 2024 to July 2025: a ministry official in RPP
    "Q1131821": (51_169, 2025, False),  # Coudenberg, visitors: BX1
    "Q503433": (40_000, 2024, False),  # Toubkal, about 40,000 visitors, the year a guess: US National Park Service
    # parks and treks by the high peaks, and remote Nepal: under MIN_VISITORS, so these leave the list
    "Q829688": (66_000, 2025, False),  # Alpamayo, no more than all of Huascaran park, July 2024 to July 2025: a ministry official in RPP
    "Q2211959": (55_979, 2024, False),  # Sagarmatha park, visitors in 11 months of 2023-24: the park
    "Q4351267": (42_230, 2025, False),  # Langtang park, visitors in 11 months of 2024-25: the park office in eKantipur
    "Q2120180": (19_457, 2025, False),  # Rara Lake, visitors 2024-25: Kathmandu Post
    "Q1112110": (10_000, 2018, False),  # Roopkund, about 10,000 trekkers a summer: Indiahikes' own estimate
    "Q3236458": (4_000, 2025, False),  # Shey Phoksundo park, 19,537 visitors in five years: the park in the Kathmandu Post
    "Q935435": (8_481, 2022, False),  # Lauca park, visits: Chile's tourism office
    "Q964013": (2_118, 2025, False),  # Makalu Barun park, foreigners: Nepal Tourism Statistics 2025 in Travel Nepal Today
    # these two stay listed
    "Q3123431": (346_644, 2025, False),  # Shivapuri Nagarjun park, visitors 2024-25: Nepal's national parks department
    "Q1075023": (249_956, 2025, False),  # Chitwan park, visitors 2024-25: Nepal's national parks department; the park office says 231,329
    # mountains and parks that page views sized far too high
    "Q572801": (280_000, 2024, False),  # Mount Washington, road and railway (state sign) and on foot (historical marker), the year a guess
    "Q548153": (750_000, 2016, False),  # Periyar park, over 700,000 visitors: Deccan Herald, Deccan Chronicle
    "Q2720864": (291_000, 2025, False),  # Pench park, its two sides in 2024-25 and 2023, the second side taken to be Maharashtra's: The Hitavada
    "Q548489": (270_000, 2026, False),  # Ijen, a ceiling and no count: the 12 busiest days' 8,952 held all year, beritajatim
    "Q665399": (146_000, 2024, False),  # Arjuno-Welirang, a ceiling and no count: the quota of about 400 climbers a day, Antara, all year
    "Q377485": (140_000, 2026, False),  # Mount Sinai, no count: 290-390 climbers on reported days all year, Egypt Today as quoted in search results
    # under MIN_VISITORS, so these leave the list
    "Q657225": (20_000, 2025, False),  # Mount Elbert, 15,000-20,000 hiker days: Colorado Fourteeners Initiative in the Gazette
    "Q626809": (20_000, 2026, False),  # Mount Arayat, "20,000+" on a park listing with no source, the year a guess
    "Q1451": (11_000, 2025, False),  # Mount Pinatubo, over 500 a week in a season of five months: Philstar
    "Q390831": (4_100, 2025, False),  # Agastya Mala, a ceiling and no count: 100 a day in a 41-day season, the year a guess; 70 for 29 days in 2026 (Onmanorama)
    "Q572865": (1_200, 2018, False),  # Misti, about 100 climbers a month: Sernanp in Andina
}


def game_editions():
    source = (ROOT / "app/src/i18n/intl.ts").read_text(encoding="utf-8")
    langs, _ = json.JSONDecoder().raw_decode(source.split("export const LANGS = ", 1)[1])
    return [lang.split("-")[0] for lang in langs]


def article_column(cc, links, editions):
    if "en" in links:
        return []
    # sitelinks queries only Wikipedia editions. Keep a last resort even outside the game languages.
    return [next((w for w in LANG_OF.get(cc, "").split() + editions if w in links), min(links, default=None))]


def views_of(todo):
    """Each place's page views a year: English and its country's own editions summed."""
    links = sitelinks(sorted({it["id"] for it in todo}))
    editions = game_editions()
    for it in todo:
        it["article"] = article_column(it["cc"], links.get(it["id"], {}), editions)
    arts = {it["id"]: [(w, links[it["id"]][w]) for w in {"en", *LANG_OF.get(it["cc"], "").split()} if w in links.get(it["id"], {})] for it in todo}
    pv = pageviews([a for v in arts.values() for a in v])
    for it in todo:
        it["pv"] = sum(pv.get(f"{w}:{t}", 0) for w, t in arts[it["id"]]) or VIEWS_PER_EDITION * max(it["sl"], 1)


def countries():
    """International arrivals and people by ISO2 country."""
    arrivals, people = world_bank("ST.INT.ARVL", ARRIVALS_YEAR), world_bank("SP.POP.TOTL", ARRIVALS_YEAR)
    for cc, (a, p) in NOT_IN_WB.items():
        arrivals.setdefault(cc, a)
        people.setdefault(cc, p)
    return arrivals, people


def pools(todo, people):
    """Sets each place's "pool", the country whose tourists it shares: its own, NOT_MAINLAND's where it lies in
    one, a neighbour's by POOL_OF; a place with no country in `people` (none in Wikidata, the Vatican, Western Sahara,
    the Soviet Union) takes the nearest place's."""
    import numpy as np

    for it in todo:
        cc = next((cc for cc, (w, s, e, n) in NOT_MAINLAND.items() if w <= it["lon"] <= e and s <= it["lat"] <= n), it["cc"])
        it["pool"] = POOL_OF.get(cc, cc)
    known = [it for it in todo if it["pool"] in people]
    lon, lat = np.array([it["lon"] for it in known]), np.array([it["lat"] for it in known])
    for it in todo:
        if it["pool"] not in people:
            d = ((lon - it["lon"]) * math.cos(math.radians(it["lat"]))) ** 2 + (lat - it["lat"]) ** 2
            it["pool"] = known[int(np.argmin(d))]["pool"]


def budget(todo):
    """Sets each place's "est", its visits a year from the two pools."""
    arrivals, people = countries()
    pools(todo, people)
    # residents: the views of the places within POP_KM
    cell = POP_KM * 1000.0
    grid = aosm.Grid(cell)
    for it in todo:
        grid.add(it["lon"], it["lat"], it)
    for it in todo:
        near = sum(o["pv"] ** LOCAL_POWER for o in grid.near(it["lon"], it["lat"], cell))
        share = it["pv"] ** LOCAL_POWER / (near + (UNLISTED * it["pop"]) ** LOCAL_POWER)
        it["local"] = OUTINGS * it["pop"] * share / (1 + share / SHARE_HALF)
    # tourists: the country's, by views to TOURIST_POWER
    weight = {}
    for it in todo:
        it["scale"] = 1.0 if it["kinds"] & NOT_SCALED else COUNTRY_SCALE.get(it["pool"], 1.0)
        it["tw"] = (it["scale"] * it["pv"]) ** TOURIST_POWER
        weight[it["pool"]] = weight.get(it["pool"], 0.0) + it["tw"]
    trips = {cc: (arrivals.get(cc) or 0) + DOMESTIC * (people.get(cc) or 0) for cc in weight}
    per_trip = sum(weight.values()) / sum(trips.values())
    for it in todo:
        cc = it["pool"]
        seen = SEEN * (weight[cc] / trips[cc] / per_trip) ** SEEN_POWER
        it["tourist"] = seen * trips[cc] * it["tw"] / (weight[cc] + (UNLISTED_T * (people.get(cc) or 0)) ** TOURIST_POWER)
        it["est"] = min(it["scale"] * it["local"] + it["tourist"], MAX_FIGURE)


# OSM-only places (T-2667, pipeline/attractions_osm.py): the tourism and historic places near a pack that Wikidata
# does not list. They have no article to count page views of, so a place stands for OSM_VIEWS_PER_NAME views a year
# for each language it has a name in (name:xx tags, name and name:en counting as two where they are), up to
# OSM_MAX_NAMES. 4,000 is not a measured figure: at VIEWS_PER_EDITION (300) a name, as a place with no article is
# given, none of the 3,877 places in Guangdong, Guangxi and Yunnan reached 100,000 (the largest 75,000), since a name
# tag is a far smaller sign of fame than an article; at 3,000 (10 editions, the Wikidata gate) India sits at 0.49
# visits a resident, under the 0.5 the task asks, and the packs with no attraction at 21.9%; 4,000 gets both. They
# share the outings of the people near them with the places Wikidata lists and have no share of the world's
# tourists (nobody travels for a place named in one language). Wikidata's places are sized without them, so they
# move by nothing.
OSM_VIEWS_PER_NAME = 4000
OSM_MAX_NAMES = 4
OSM_MAX = 2_000_000
OSM_GRID_KM = 5
OSM_SNAP = 0.05


def osm_names(p):
    return max(1, min(p["tags"].get("langs", 0), OSM_MAX_NAMES))


def osm_views(p):
    """Page views a year a place stands for."""
    return OSM_VIEWS_PER_NAME * osm_names(p)


def osm_dedupe(places):
    """Of two OSM places within SAME_OSM_M (a museum drawn as a building and as a point), the one with more
    languages, a Wikidata tag, an English name; then the first by id."""
    rank = lambda p: (-osm_names(p), "wikidata" not in p["tags"], "name:en" not in p["tags"], p["t"] != "w", p["id"])
    grid, out = aosm.Grid(SAME_M), []
    for p in sorted(places, key=rank):
        if any(True for _ in grid.near(p["lon"], p["lat"], SAME_M)):
            continue
        grid.add(p["lon"], p["lat"], p)
        out.append(p)
    return out


def osm_budget(places, todo):
    """Sets each OSM place's "est": the residents' pool as budget() shares it, by a disc of OSM_GRID_KM squares
    (a place's neighbours within about POP_KM) that holds Wikidata's candidates and the OSM places."""
    import numpy as np
    import pandas as pd

    lon = np.array([p["lon"] for p in places] + [it["lon"] for it in todo])
    lat = np.array([p["lat"] for p in places] + [it["lat"] for it in todo])
    w = np.array([osm_views(p) ** LOCAL_POWER for p in places] + [it["pv"] ** LOCAL_POWER for it in todo])
    cell = OSM_GRID_KM * 1000.0
    gx, gy = aosm.cell_of(lon, lat, cell)
    n = aosm.columns(cell)
    key = lambda x, y: (x % n) * 1_000_000 + (y + 100000)
    sums = pd.Series(w).groupby(key(gx, gy)).sum()
    r = POP_KM // OSM_GRID_KM
    # a column's width in rows' heights at each point's latitude: the disc is r rows tall and wider in columns
    wide = aosm.column_m(lat, cell) / cell
    rx = int(aosm.reach(lat, cell, POP_KM * 1000.0).max())
    near = np.zeros(len(gx))
    for dx in range(-rx, rx + 1):
        col = np.flatnonzero(np.abs(dx) * wide <= r)
        for dy in range(-r, r + 1):
            at = col[(dx * wide[col]) ** 2 + dy * dy <= r * r]
            if len(at):
                near[at] += sums.reindex(key(gx[at] + dx, gy[at] + dy)).fillna(0).to_numpy()
    snap = [(round(p["lon"] / OSM_SNAP) * OSM_SNAP, round(p["lat"] / OSM_SNAP) * OSM_SNAP) for p in places]
    pops = people_within(snap)
    for i, p in enumerate(places):
        p["pop"], p["pv"] = pops[i], osm_views(p)
        share = w[i] / (near[i] + (UNLISTED * p["pop"]) ** LOCAL_POWER)
        p["est"] = p["v"] = min(OUTINGS * p["pop"] * share / (1 + share / SHARE_HALF), OSM_MAX)


def osm_rows(places, todo):
    """The OSM-only places kept at MIN_VISITORS, largest first, and how many there were to choose from."""
    places = osm_dedupe(places)
    osm_budget(places, todo)
    rows = [p for p in places if p["est"] >= MIN_VISITORS]
    rows.sort(key=lambda p: (-p["est"], p["id"]))
    return rows, len(places)


# A famous natural sight's visitors are shared among the hotels within HOTEL_KM, a nearer hotel taking more, and each
# hotel's share goes to the nearest sight of the group that people live or work by, or stays at the hotels where there is
# none (M31a; how the constants were picked: notes/T-8634-plan.md).
HOTEL_KM = 25
# A hotel's weight falls from its rooms to this part of them at HOTEL_KM.
FAR_HOTEL = 0.02
# An uncounted sight's visits a year at most, for each hotel room past what the people there explain: page views alone
# send millions to remote peaks (Cho Oyu, Mount Kailash).
ROOM_VISITS = 2000.0
# Hotel rooms a resident, for a country whose hotels were not read (hotel_rooms.rates).
USUAL_ROOMS = 0.01
# An uncounted sight this high draws climbers and trekkers, tens of thousands a year where they are counted.
CLIMB_M = 6000.0
# People and jobs within aosm.AROUND_M of a sight that takes visitors: the Grand Canyon's would land at Phantom Ranch on the
# canyon floor, and Fuji's on the summit.
SIGHT_PEOPLE = 100


def is_famous(it, heritage):
    """Whether a place of fetch_nature counts as famous nature, by its classes (`kinds`) and the World Heritage ids."""
    k = it["kinds"]
    if NATIONAL_PARK in k:
        return True
    if k & NATURE.keys() == {VALLEY} and it["id"] not in FIGURES:  # a region people live in, which its hotels already stand for
        return False
    if k & BUILT.keys() or ISLAND in k or (BAY in k and it["id"] not in heritage):
        return False
    return MOUNTAIN in k or not k & REGIONS.keys()


def nature_places(raw, no_more, hotels):
    """The famous natural sights with a hotel within HOTEL_KM, whose numbers in `hotels` are in "hotels"."""
    import numpy as np

    heritage = {qid(r["s"]) for r in raw["heritage"]}
    high = {qid(r["s"]) for r in raw["heights"] if float(r["h"]) >= CLIMB_M}
    out = [it for it in places_of(raw).values() if is_famous(it, heritage) and it["id"] not in LEFT_OUT and it["id"] not in no_more]
    tree = aosm.tree_of(aosm.metres_xyz(hotels[:, 0], hotels[:, 1]))
    at = aosm.metres_xyz([it["lon"] for it in out], [it["lat"] for it in out])
    for it, near in zip(out, tree.query_ball_point(at, HOTEL_KM * 1000.0)):
        it["hotels"] = np.array(near, int)
        it["fig"], it["year"] = counted(it)
        it["name"] = name_of(it["labels"])
        it["climb"] = it["id"] in high
    return [it for it in out if len(it["hotels"]) and it["name"]]


def famous_nature(nature, listed, todo, hotels, usual, cells):
    """The rows famous nature adds or grows, and its groups, each the most read sight with every one within HOTEL_KM of it
    in "members": one visit, so one total. `listed`: the ids the list counts already, where a ruin stays what it is (Qumran, a
    park too); one it doesn't count is nature like the rest (Lake Bled). `todo`: the other candidates, which keep their own figures. `hotels`: [lon, lat,
    rooms], those near homes or jobs. `usual`: hotel rooms a resident by country."""
    import numpy as np

    nature = [it for it in nature if RUIN not in it["kinds"] or it["id"] not in listed]
    grid, heads, ids = aosm.Grid(HOTEL_KM * 1000.0), [], {it["id"] for it in nature}
    for it in sorted(nature, key=lambda it: (-it["pv"], it["id"])):
        near = list(grid.near(it["lon"], it["lat"], HOTEL_KM * 1000.0))
        if near:
            max(near, key=lambda h: h["pv"])["members"].append(it)
        else:
            it["members"], it["also"] = [it], []
            heads.append(it)
            grid.add(it["lon"], it["lat"], it)
    also = [it for it in todo if it["kinds"] & ALSO_SIGHTS and it["sl"] >= NATURE_EDITIONS and it["id"] not in ids]
    for it in also:
        for h in grid.near(it["lon"], it["lat"], HOTEL_KM * 1000.0):
            h["also"].append(it)
    sights = nature + also
    people = dict(zip((it["id"] for it in sights), aosm.people_near(cells, [it["lon"] for it in sights], [it["lat"] for it in sights])))
    # on copies: nature takes its part of each country's tourists, and the others' figures stay as they were
    lead = {h["id"] for h in heads}
    budget([dict(it) for it in todo if it["id"] not in lead] + heads)
    rows = {}

    def give(h, it, lon, lat, share):
        row = rows.setdefault(it["id"], {**it, "lon": lon, "lat": lat, "v": 0.0, "src": 1})
        row["v"] += share * h["total"]
        row["src"] = min(row["src"], h["src"])
        h["at"].append((it["id"], it["name"] if lon == it["lon"] and lat == it["lat"] else "its hotels", share))

    for h in heads:
        figs = [it["fig"] for it in h["members"] if it["fig"] is not None]
        near = hotels[h["hotels"]]
        h["rooms"] = float(near[:, 2].sum())
        h["limit"] = 0.0 if h.get("climb") else ROOM_VISITS * max(0.0, h["rooms"] - usual.get(h["pool"], USUAL_ROOMS) * h["pop"])
        h["total"], h["src"], h["at"] = (max(figs), 0, []) if figs else (min(h["est"], h["limit"]), 1, [])
        at = aosm.metres_xyz(near[:, 0], near[:, 1])
        weight = near[:, 2] * np.maximum(FAR_HOTEL, 1 - np.linalg.norm(at - aosm.metres_xyz(h["lon"], h["lat"]), axis=1) / (HOTEL_KM * 1000.0))
        spots = [it for it in h["members"] + h["also"] if people[it["id"]] >= SIGHT_PEOPLE and not it["kinds"] & PARKS.keys()]
        if spots:
            to = aosm.metres_xyz([it["lon"] for it in spots], [it["lat"] for it in spots])
            nearest = np.argmin(np.linalg.norm(at[:, None] - to[None], axis=2), axis=1)
            for it, w in zip(spots, np.bincount(nearest, weight, minlength=len(spots))):
                if w > 0:
                    give(h, it, it["lon"], it["lat"], float(w / weight.sum()))
        else:
            town = int(np.argmax([weight[q].sum() for q in aosm.tree_of(at).query_ball_point(at, aosm.AROUND_M)]))
            give(h, h, float(near[town, 0]), float(near[town, 1]), 1.0)
    return list(rows.values()), heads


def places_of(raw):
    """{id: place} of an answer's items, with its figures, countries, labels and, where asked for, classes and links."""
    by = {}
    for r in raw["items"]:
        s = qid(r["s"])
        if s not in by:
            if not (at := point(r["g"])):
                continue
            lon, lat = SPOTS.get(s, at)[:2]
            by[s] = {"id": s, "lon": lon, "lat": lat, "sl": int(r["sl"]), "kinds": set(), "classes": set(), "figs": [], "labels": {}, "links": set(), "cc": ""}
        by[s]["kinds"].add(qid(r["k"]))
    for key, field in (("classes", "c"), ("links", "o")):
        for r in raw.get(key, ()):
            if (s := qid(r["s"])) in by:
                by[s][key].add(qid(r[field]))
    for r in raw["figures"]:
        if (s := qid(r["s"])) in by:
            by[s]["figs"].append(r)
    for r in raw["countries"]:
        if (s := qid(r["s"])) in by:
            by[s]["cc"] = by[s]["cc"] or r["cc"]
    for r in raw["labels"]:
        if (s := qid(r["s"])) in by:
            by[s]["labels"].setdefault(r.get("l_lang", ""), r["l"])
    return by


def counted(it):
    """A place's visitors a year by count and the count's year, FIGURES' first, or (None, 0)."""
    v, year = figure(it["figs"])
    if v is not None and v > MAX_FIGURE:
        v, year = None, 0
    return FIGURES.get(it["id"], (v, year))[:2]


def rank(it):
    """A place with a figure keeps its row against an estimated neighbour of any size."""
    return it["src"], -it["v"]


def out_at_sea(it, v, wrecks, cells):
    """Whether a place is a bank, or a wreck with no visitor figure `v`, too far from homes and jobs to be visited."""
    if it["kinds"] <= SHOALS.keys():
        reach = aosm.REACH_M
    elif v is None and it["classes"] & wrecks and it["id"] not in ASHORE:
        reach = OFFSHORE_M
    else:
        return False
    return aosm.nearest(cells, it["lon"], it["lat"])[1] > reach


def build(raw, gone_raw, nature_raw):
    import numpy as np

    by = places_of(raw)
    # The candidate rule, on figure() so that a deprecated figure (the query's `wdt` skips only some) is none.
    by = {s: it for s, it in by.items() if figure(it["figs"])[0] is not None or it["sl"] >= MIN_SITELINKS}
    kept, dropped = [], {"not": [], "gone": [], "sea": [], "figure": 0, "small": 0, "unnamed": 0}
    todo = []
    nots, museums = not_classes(raw)
    osm_places, osm_dropped, offices = [], {}, set()
    if "--no-osm" not in sys.argv:
        osm_places, osm_dropped, offices = aosm.osm_places(set(by), [(it["lon"], it["lat"]) for it in by.values()])
    no_more = gone_ids(gone_raw, by, offices)
    cells = aosm.pack_cells()
    wrecks = {qid(r["s"]) for r in gone_raw["wrecks"]}
    for it in by.values():
        v, year = counted(it)
        museum = bool(it["classes"] & museums)
        it["not"] = bad = set().union(*(nots[c][0] | (set() if museum else nots[c][1]) for c in it["classes"] if c in nots))
        if v is not None:
            bad -= NOT_UNLESS_FIGURE
        if RUIN in it["kinds"]:
            bad -= NOT_UNLESS_RUIN
        if it["kinds"] & CASINO.keys():
            bad -= NOT_UNLESS_CASINO
        if it["kinds"] & KINDS.keys():
            bad -= NOT_UNLESS_KIND
        # an open place Wikidata also gives a tourist-attraction class is one in spite of its own
        it["open"] = not it["kinds"] & (KINDS.keys() | DIRECT.keys() | CASINO.keys())
        if it["open"]:
            # only a place whose own class is a scenic one: a scenic byway is tagged too, and is a road
            if not it["classes"] & SCENIC.keys():
                continue
            bad -= SCENIC.keys()
        if bad or it["id"] in LEFT_OUT:
            dropped["not"].append(it)
            continue
        if it["id"] in no_more:
            it["sign"] = no_more[it["id"]]
            dropped["gone"].append(it)
            continue
        if out_at_sea(it, v, wrecks, cells):
            dropped["sea"].append(it)
            continue
        if v is None and (it["kinds"] <= NEEDS_FIGURE or it["classes"] & RESTRICTED.keys()):
            dropped["figure"] += 1
            continue
        it["fig"], it["year"] = v, year
        todo.append(it)
    rooms = hotel_rooms.read()
    hotels = np.array(rooms["cells"], float)
    hotels = hotels[aosm.people_near(cells, hotels[:, 0], hotels[:, 1]) > 0]
    nature = nature_places(nature_raw, no_more, hotels)
    # visitors: the figure, else the budget's estimate. Nature's views are asked for with the rest: one pass of the dump
    both = todo + nature
    for it, pop in zip(both, people_within([(it["lon"], it["lat"]) for it in both])):
        it["pop"] = pop
    views_of(both)
    budget(todo)
    for it in todo:
        it["v"], it["src"] = (it["fig"], 0) if it["fig"] is not None else (it["est"], 1)
    for it in todo:
        it["name"] = name_of(it["labels"])
        if it["v"] < MIN_VISITORS:
            dropped["small"] += 1
            continue
        if not it["name"]:
            dropped["unnamed"] += 1
            continue
        kept.append(it)
    # one of a pair that lies in the other, or within SAME_M of it: the larger stays
    kept.sort(key=lambda it: (*rank(it), it["id"]))
    ids = {it["id"]: it for it in kept}
    gone = set()
    for it in kept:
        if it["id"] in gone:
            continue
        for o in it["links"]:
            if o in ids and o not in gone and rank(ids[o]) >= rank(it) and metres(it, ids[o]) < LINK_M:
                gone.add(o)
    for it in kept:
        if any(o in ids and rank(ids[o]) < rank(it) and metres(it, ids[o]) < LINK_M for o in it["links"]):
            gone.add(it["id"])
    # nearby pairs, the larger (earlier) placed first
    grid = aosm.Grid(SAME_M)
    for it in kept:
        if it["id"] in gone:
            continue
        if any(True for _ in grid.near(it["lon"], it["lat"], SAME_M)):
            gone.add(it["id"])
            continue
        grid.add(it["lon"], it["lat"], it)
    merged = [it for it in kept if it["id"] in gone]
    final = [it for it in kept if it["id"] not in gone]
    osm, osm_seen = osm_rows(osm_places, todo) if osm_places else ([], 0)
    area_limit(final + osm)
    dropped["limited"] = [it for it in final + osm if it["v"] < MIN_VISITORS]
    final = sorted((it for it in final if it["v"] >= MIN_VISITORS), key=lambda it: (*rank(it), it["id"]))
    osm = sorted((p for p in osm if p["v"] >= MIN_VISITORS), key=lambda p: (-p["v"], p["id"]))
    dropped["osm"] = (osm, osm_dropped, osm_seen)
    grown, heads = famous_nature(nature, {it["id"] for it in final + merged}, todo, hotels, {c: r["usual"] for c, r in rooms["countries"].items()}, cells)
    dropped["nature"] = (with_nature(final, grown, heads), heads)
    return final, dropped, merged


def with_nature(listed, rows, heads):
    """The list with famous nature's rows of MIN_VISITORS or more in it. A group is one visit: a sight given a share keeps
    the larger of it and its own figure, and the group's other members leave, their visitors being counted where the
    group's go. They stay where the group is too small for the list, or none of those places is in it."""
    own = {it["id"]: it["v"] for it in listed}
    new = {it["id"]: it for it in rows if it["v"] >= MIN_VISITORS and it["v"] > own.get(it["id"], 0.0)}
    out = set(new)
    for h in heads:
        to = {s for s, _, _ in h["at"]}
        if h["total"] >= MIN_VISITORS and to & (own.keys() | new.keys()):
            out |= {it["id"] for it in h["members"]} - to
    return sorted([it for it in listed if it["id"] not in out] + list(new.values()), key=lambda it: (*rank(it), it["id"]))


# Attraction visits a year per resident within POP_KM at most (Anita 12-18: attractions never really over 10% of
# the city trips panel): Rome's panel read 25% at 54 visits a resident (12-18), so 10% is about 21.
AREA_MAX = 21.0


def area_visits(places):
    """Visits a year per resident within POP_KM of each place: all places' "v" within POP_KM over its "pop"."""
    cell = POP_KM * 1000.0
    grid = aosm.Grid(cell)
    for p in places:
        grid.add(p["lon"], p["lat"], p)
    return [sum(o["v"] for o in grid.near(p["lon"], p["lat"], cell)) / max(p["pop"], 1.0) for p in places]


def area_limit(places):
    """Scales each place's "v" down by AREA_MAX over its area's visits per resident where that is over AREA_MAX, but
    for a FIGURES row spared it; the visits before are kept in "v0" and the area's figure in "area"."""
    for p, a in zip(places, area_visits(places)):
        p["v0"], p["area"] = p["v"], a
        if not FIGURES.get(p["id"], (0, 0, False))[2]:
            p["v"] *= min(1.0, AREA_MAX / a)


def main():
    global PV_COPY
    out_path = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else OUT
    if "--views" in sys.argv:
        PV_COPY = views_copy(sys.argv[sys.argv.index("--views") + 1])
    raw = {} if "--fetch" in sys.argv or not CACHE.exists() else json.loads(CACHE.read_text(encoding="utf-8"))
    raw = fetch(raw)
    rows, dropped, merged = build(raw, fetch_gone("--fetch" in sys.argv), fetch_nature("--fetch" in sys.argv))
    osm, osm_dropped, osm_seen = dropped["osm"]
    wikidata, _ = dropped["nature"]
    out = {"rows": [[int(it["id"][1:]), it["name"], round(it["lon"], 5), round(it["lat"], 5), int(round(it["v"])), it["src"], icon(it["kinds"] | it["classes"]), *it["article"]] for it in wikidata]
           + [[-(2 * it["id"] + (it["t"] == "w")), it["name"], round(it["lon"], 5), round(it["lat"], 5), int(round(it["v"])), 2, icon({it["kind"]})] for it in osm]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(wikidata)} Wikidata attractions ({sum(1 for it in wikidata if it['src'] == 0)} by visitor figure; {len(rows)} before famous nature) and {len(osm)} OSM ones, {out_path.stat().st_size / 1e6:.2f} MB")
    print(f"OSM: {osm_seen} places left after {osm_dropped}, {len(osm)} at {MIN_VISITORS:,} or more")
    print(f"dropped: {len(dropped['not'])} of a class never counted, {len(dropped['gone'])} gone, shut or an office, {len(dropped['sea'])} shoals and wrecks away from homes and jobs, {dropped['figure']} towers with no figure, {dropped['small']} under {MIN_VISITORS:,}, {dropped['unnamed']} unnamed; {len(merged)} inside or beside a larger one; {len(dropped['limited'])} under {MIN_VISITORS:,} after the area limit")
    if "--report" in sys.argv:
        report(rows, dropped, merged)
        nature_report(rows, *dropped["nature"])


LAKES = {"Q23397", "Q131681"}  # lake, reservoir
# A lake with this many visits a day whose point is out in the water is named by the report, for SPOTS.
LAKE_LOOK_UP = 1000


def offshore_lakes(places, cells):
    return [it for it in places if (it["kinds"] | it["classes"]) & LAKES and it["v"] >= 365 * LAKE_LOOK_UP
            and it["id"] not in SPOTS and aosm.nearest(cells, it["lon"], it["lat"])[1] > OFFSHORE_M]


# A group the report asks to look up: uncounted, over this many visits with under this many hotel rooms within HOTEL_KM.
LOOK_UP_VISITS, LOOK_UP_ROOMS = 1_000_000, 2000


def nature_report(before, after, heads):
    """Famous nature, which the report above leaves out: what it changes in the list, its groups by total and where each
    one's visitors go, and the estimates against the counts."""
    heads = sorted((h for h in heads if h["total"] >= MIN_VISITORS), key=lambda h: -h["total"])
    own, now = ({it["id"]: it["v"] for it in places} for places in (before, after))
    left = sorted((it for it in before if it["id"] not in now), key=lambda it: -it["v"])
    added = {}
    for sign, places in ((1, after), (-1, before)):
        for it in places:
            added[it["cc"]] = added.get(it["cc"], 0.0) + sign * it["v"]
    print(f"\nfamous nature: {len(heads)} groups at {MIN_VISITORS:,} or more, {sum(h['src'] == 0 for h in heads)} counted; {len(now.keys() - own.keys())} new rows, "
          f"{sum(own[s] < now[s] for s in own.keys() & now.keys())} that grow; {sum(added.values()) / 1e6:.0f}M visits a year on top of {sum(own.values()) / 1e6:,.0f}M")
    print("added by country, M: " + ", ".join(f"{cc or '--'} {v / 1e6:.1f}" for cc, v in sorted(added.items(), key=lambda kv: -kv[1])[:30]))
    print(f"listed sights that leave, their group's visitors being elsewhere: {len(left)}, {sum(it['v'] for it in left) / 1e6:.1f}M; "
          + ", ".join(f"{it['name']} {it['v'] / 1e6:.2f}M" for it in left[:40]))
    r = sorted((math.log(h["est"] / h["total"]), math.log(max(min(h["est"], h["limit"]), 1.0) / h["total"])) for h in heads if h["src"] == 0)
    for k, what in enumerate(("before the room limit", "with it")):
        x = sorted(p[k] for p in r)
        if x:
            print(f"estimate against {len(x)} counts, {what}: median x{math.exp(x[len(x) // 2]):.2f}, {100 * sum(abs(v) < math.log(3) for v in x) / len(x):.0f}% within 3x")
    print(f"by total (c counted, ? to look up: uncounted, over {LOOK_UP_VISITS:,} with under {LOOK_UP_ROOMS:,} rooms):")
    for h in heads:
        mark = "c" if h["src"] == 0 else "?" if h["total"] > LOOK_UP_VISITS and h["rooms"] < LOOK_UP_ROOMS else " "
        to = ", ".join(f"{name} {100 * share:.0f}%" for _, name, share in sorted(h["at"], key=lambda a: -a[2]))
        print(f"  {h['id']:>11} {h['cc']:2} {h['total'] / 1e6:6.2f}M{mark} rooms {h['rooms']:7,.0f}  {h['name']} -> {to}")


def osm_report(rows, osm):
    """What the OSM places change, by country and for the cities T-2667 names: people in packs with no attraction
    within reach, attractions a million people, visits a resident, with and without the OSM places."""
    import attractions_osm as O

    wd = [(it["lon"], it["lat"], it["v"]) for it in rows]
    ox = [(it["lon"], it["lat"], it["est"]) for it in osm]
    people, n0, v0, ids, cc = O.coverage(wd)
    _, n1, v1, _, _ = O.coverage(wd + ox)
    tot = people.sum()
    print(f"\nbuilt people {tot / 1e9:.2f}B; share in packs with no attraction: {100 * people[n0 == 0].sum() / tot:.1f}% with Wikidata only, {100 * people[n1 == 0].sum() / tot:.1f}% with the OSM places")
    print("country: people M | attractions/M (Wikidata -> with OSM) | visits a resident (Wikidata -> with OSM) | % people in packs with none (-> with OSM)")
    by = {}
    for c in sorted(set(cc.tolist())):
        m = cc == c
        by[c] = (people[m].sum(), n0[m].sum(), n1[m].sum(), v0[m].sum(), v1[m].sum(), people[m & (n0 == 0)].sum(), people[m & (n1 == 0)].sum())
    for c, (p, a0, a1, w0, w1, z0, z1) in sorted(by.items(), key=lambda kv: -kv[1][0])[:40]:
        if p > 0:
            print(f"  {c or '--':3} {p / 1e6:7.0f} | {1e6 * a0 / p:6.2f} -> {1e6 * a1 / p:6.2f} | {w0 / p:5.2f} -> {w1 / p:5.2f} | {100 * z0 / p:3.0f}% -> {100 * z1 / p:3.0f}%")
    boxes = {"Shenzhen": (113.8, 22.4, 114.4, 22.85), "Kunming": (102.5, 24.85, 102.95, 25.2), "Guilin": (110.1, 25.15, 110.5, 25.4),
             "Rio": (-43.8, -23.1, -43.0, -22.7), "Las Vegas": (-115.4, 35.95, -114.9, 36.35), "Rome": (12.35, 41.8, 12.6, 42.0), "Kyoto": (135.65, 34.9, 135.85, 35.1)}
    for city, (w, s, e, n) in boxes.items():
        a = [it for it in rows if w <= it["lon"] <= e and s <= it["lat"] <= n]
        b = [it for it in osm if w <= it["lon"] <= e and s <= it["lat"] <= n]
        print(f"  {city}: {len(a)} Wikidata, {len(b)} OSM ({sum(it['est'] for it in b) / 1e6:.1f}M a year; largest {', '.join(it['name'] + ' ' + format(it['est'] / 1e6, '.2f') + 'M' for it in b[:3])})")
    print("largest OSM places:")
    for it in osm[:20]:
        print(f"  {it['est'] / 1e6:5.2f}M {it['kind']:18} langs {it['tags'].get('langs', 0)} {it['name']}")


def check(rows):
    """The budget against Wikidata's figures, where a place has one."""
    figs = [it for it in rows if it["src"] == 0 and it["id"] not in FIGURES]
    r = sorted(math.log(it["est"] / it["fig"]) for it in figs)
    w3, w2 = sum(abs(x) < math.log(3) for x in r), sum(abs(x) < math.log(2) for x in r)
    print(f"budget against {len(r)} figures: {w3} ({100 * w3 / len(r):.0f}%) within 3x, {w2} ({100 * w2 / len(r):.0f}%) within 2x, median x{math.exp(r[len(r) // 2]):.2f}, quartiles x{math.exp(r[len(r) // 4]):.2f}-x{math.exp(r[3 * len(r) // 4]):.2f}")
    by = {}
    for it in figs:
        by.setdefault(it["cc"], []).append(math.log(it["est"] / it["fig"]))
    print("  by country (figures, median budget/figure): " + ", ".join(f"{c or '--'} {len(v)} x{math.exp(sorted(v)[len(v) // 2]):.2f}" for c, v in sorted(by.items(), key=lambda kv: -len(kv[1]))[:16]))
    print(f"  visits in the file: {sum(it['v'] for it in rows) / 1e9:.2f} billion a year ({sum(it['v'] for it in rows if it['src']) / 1e9:.2f} estimated)")
    # by Q-id: Wikidata's English labels change (Kinkaku-ji is now "Kinkaku-ji Temple")
    places = {"Q221716": "Kiyomizu-dera", "Q502371": "West Lake", "Q1070228": "Lingyin Temple", "Q270983": "Kinkaku-ji",
              "Q714828": "Fushimi Inari-taisha", "Q460367": "Tōdai-ji", "Q615183": "Sensō-ji", "Q287165": "Meiji Shrine",
              "Q19675": "Louvre", "Q243": "Eiffel Tower", "Q2981": "Notre-Dame de Paris", "Q80290": "Forbidden City",
              "Q160236": "Metropolitan Museum of Art", "Q873769": "Grand Palace", "Q9141": "Taj Mahal", "Q10285": "Colosseum",
              "Q1013445": "Okazaki Castle", "Q648629": "Nagoya Castle", "Q79961": "Christ the Redeemer"}
    at = {it["id"]: it for it in rows}
    for q, n in places.items():
        if q in at:
            it = at[q]
            fig = "-" if it["fig"] is None else f"{it['fig'] / 1e6:.1f}M"
            print(f"  {n}: {it['v'] / 1e6:.1f}M in the file, budget {it['est'] / 1e6:.1f}M (residents {it['local'] / 1e6:.1f}M, tourists {it['tourist'] / 1e6:.1f}M), figure {fig}, views {it['pv'] / 1e3:.0f}k")
        else:
            print(f"  {n}: not in the file")


def areas(places, order, n, min_pop=0):
    """The first n places by `order`, none within POP_KM of an earlier one: (place, the largest place within POP_KM,
    visits within POP_KM before and after the area limit)."""
    cell = POP_KM * 1000.0
    grid, picked = aosm.Grid(cell), []
    for p in places:
        grid.add(p["lon"], p["lat"], p)
    for p in sorted(places, key=order):
        if len(picked) == n:
            break
        if p["pop"] < min_pop or any(metres(p, q[0]) < cell for q in picked):
            continue
        near = list(grid.near(p["lon"], p["lat"], cell))
        top = max(near, key=lambda o: o["v0"])
        if all(q[1] is not top for q in picked):
            picked.append((p, top, sum(o["v0"] for o in near), sum(o["v"] for o in near)))
    return picked


# Areas the report lists are towns and cities: below this many people within POP_KM a lone sight leads
AREA_REPORT_POP = 100_000


def area_report(places):
    """Attraction visits per resident within POP_KM: the 20 areas with the most, and the 15 the limit takes most off."""
    def line(p, top, a, b):
        pop = max(p["pop"], 1.0)
        return f"  {top['name']} ({top['cc'] or '--'}): {a / 1e6:.1f}M -> {b / 1e6:.1f}M a year, {pop / 1e6:.2f}M residents, {a / pop:.0f} -> {b / pop:.0f} a resident"

    print(f"\nareas with the most attraction visits a resident within {POP_KM} km (at least {AREA_REPORT_POP:,} people; before -> after the {AREA_MAX:.0f} limit), named by their largest place:")
    for picked in areas(places, lambda p: -p["area"], 20, AREA_REPORT_POP):
        print(line(*picked))
    cut = sum(p["v0"] - p["v"] for p in places)
    print(f"the limit takes off {cut / 1e6:.0f}M of {sum(p['v0'] for p in places) / 1e6:.0f}M visits a year; where it takes most:")
    for picked in areas(places, lambda p: p["v"] - p["v0"], 15):
        print(line(*picked))
    figs = sorted((p for p in places if p.get("src") == 0 and p["v"] < p["v0"]), key=lambda p: p["v"] - p["v0"])
    print(f"figure rows it scales: {len(figs)}; most: " + ", ".join(f"{p['name']} {p['v0'] / 1e6:.1f}M -> {p['v'] / 1e6:.1f}M" for p in figs[:8]))


def report(rows, dropped, merged):
    sys.stdout.reconfigure(encoding="utf-8")
    # the budget against every count, the rows the area limit left under MIN_VISITORS too
    check(rows + [it for it in dropped["limited"] if "fig" in it])
    area_report(rows + dropped["osm"][0] + dropped["limited"])
    osm_report(rows, dropped["osm"][0])
    boxes = {"New York": (40.5, 40.95, -74.3, -73.7), "London": (51.3, 51.7, -0.5, 0.3), "Tokyo": (35.5, 35.85, 139.55, 139.95),
             "Shanghai": (30.9, 31.45, 121.2, 121.8), "Paris": (48.75, 48.95, 2.2, 2.5), "Kyoto": (34.9, 35.1, 135.65, 135.85), "Hangzhou": (30.1, 30.4, 120.0, 120.3),
             "Nara": (34.65, 34.72, 135.78, 135.87), "Leeds": (53.70, 53.90, -1.70, -1.40), "Bangkok": (13.6, 13.95, 100.35, 100.75), "Pittsburgh": (40.35, 40.55, -80.1, -79.85),
             "Bruges": (51.17, 51.24, 3.17, 3.28), "Luoyang": (34.55, 34.75, 112.3, 112.6), "Rome": (41.8, 42.0, 12.35, 12.6),
             "Istanbul": (40.95, 41.15, 28.85, 29.1), "Venice": (45.40, 45.47, 12.28, 12.38), "Macau": (22.10, 22.22, 113.52, 113.61),
             "Mecca": (21.35, 21.48, 39.75, 39.9), "Medina": (24.4, 24.55, 39.55, 39.7),
             "Tottori": (35.45, 35.6, 134.1, 134.35), "Singapore": (1.2, 1.48, 103.6, 104.05)}
    print("\ncity boxes (attractions, visits a day on average, largest):")
    for city, (la0, la1, lo0, lo1) in boxes.items():
        inside = [it for it in rows if la0 <= it["lat"] <= la1 and lo0 <= it["lon"] <= lo1]
        top = ", ".join(f"{it['name']} {it['v'] / 1e6:.1f}M{'' if it['src'] == 0 else ' (est)'}" for it in inside[:8])
        print(f"  {city}: {len(inside)}, {sum(it['v'] for it in inside) / 1e6:.1f}M a year, {sum(it['v'] for it in inside) / 365:,.0f} a day; {top}")
    print("\nlargest:")
    for it in rows[:120]:
        print(f"  {it['id']:>11} {it['cc']:2} {it['v'] / 1e6:6.2f}M {'fig ' + str(it['year']) if it['src'] == 0 else 'sl  ' + str(it['sl']):>9}  {it['name']}")
    by_cc = {}
    for it in rows:
        c = by_cc.setdefault(it["cc"], [0, 0, 0.0])
        c[0] += 1
        c[1] += it["src"] == 0
        c[2] += it["v"]
    print("\nby country (attractions, with a figure, visitors a year M):")
    for cc in sorted(by_cc, key=lambda c: -by_cc[c][2])[:30]:
        n, f, v = by_cc[cc]
        print(f"  {cc or '--'} {n:6} {f:5} {v / 1e6:8.1f}")
    print("\nby kind (a place can have several), largest:")
    for k, name in {**KINDS, **CASINO, **DIRECT}.items():
        some = sorted((it for it in rows if k in it["kinds"]), key=lambda it: -it["v"])
        print(f"  {name}: {len(some)}, {sum(it['v'] for it in some) / 1e6:.1f}M; " + ", ".join(f"{it['name']} {it['v'] / 1e6:.2f}M" for it in some[:30]))
    print("\nleft out as gone, shut, an office or away from homes and jobs, by sign, most Wikipedia editions first:")
    signs = {}
    for it in dropped["gone"]:
        signs.setdefault(it["sign"], []).append(it)
    for sign, some in {**signs, "shoal or wreck away from homes and jobs": dropped["sea"]}.items():
        some = sorted(some, key=lambda it: -it["sl"])
        print(f"  {sign}: {len(some)}; " + ", ".join(f"{name_of(it['labels'])} ({it['id']})" for it in some[:30]))
    print(f"\nlakes with {LAKE_LOOK_UP:,} or more visits a day out in the water (look up, for SPOTS): "
          + ", ".join(f"{it['name']} ({it['id']})" for it in offshore_lakes(dropped["nature"][0], aosm.pack_cells())))
    print("\nlargest dropped by class:")
    for it in sorted(dropped["not"], key=lambda it: -it["sl"])[:25]:
        print(f"  {it['id']:>11} sl {it['sl']:4} {name_of(it['labels'])} {sorted(NOT[c] for c in it['not'])}")
    print("\nlargest merged away:")
    for it in merged[:25]:
        print(f"  {it['id']:>11} {it['v'] / 1e6:6.2f}M {it['name']}")


if __name__ == "__main__":
    main()
