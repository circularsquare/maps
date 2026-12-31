"""Write optional station and line translations beside finished real networks.

python pipeline/real_names.py [city ...]  (all shipped cities by default)
"""
import json
import math
import pickle
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readsave
import realconfig
import reallabels
import realnet
import shared_lock

LOCAL = {"jp": "ja", "kr": "ko", "ru": "ru", "cn": "zh-Hans", "tw": "zh-TW", "hk": "zh-TW", "eg": "ar"}
EXPRESS = {"ja": "急行", "ko": "급행", "ru": "экспресс", "zh-Hans": "快车", "zh-TW": "快車", "ar": "سريع"}
HAN = r"㐀-鿿"
SCRIPT = {"ja": f"[ぁ-ヿ{HAN}]", "ko": "[가-힣]", "ru": "[А-яЁё]", "ar": "[ء-ي]",
          "zh-Hans": f"[{HAN}]", "zh-TW": f"[{HAN}]"}
CODE = re.compile(r"[A-Z\d;]+")
BRACKETS = re.compile(r"\([^)]*\)|（[^）]*）|\[[^]]*\]|〈[^〉]*〉")
DIRECTION = re.compile(
    r"\s*[(（\[〈]\s*(?:up|down|(?:(?:north|south)(?:[ -]?(?:east|west))?|east|west)[ -]?bound|"
    r"上り|下り|[東东西南北]行き?|상행|하행|[동서남북]행|[上下]行|[東东西南北]向|"
    r"на (?:север|юг|восток|запад)|شمالاً|جنوباً|شرقاً|غرباً)\s*[)）\]〉]", re.I)
# Full saved line names take precedence. For station names and line components the map wins.
NAMES = shared_lock.read_json(Path(__file__).with_suffix(".json"))


def folded_name(name):
    return reallabels.fold(name).replace(" ", "").replace("_", "")


def key(name):
    name = BRACKETS.sub("", name)
    name = reallabels.unplatformed(name) if "駅" in name else name
    name = re.sub(r"(?<=.)駅(?=前?$)", "", name)
    return folded_name(name).replace("ヶ", "ケ").replace("ヵ", "カ")


def in_script(name, lang):
    return reallabels.latin(name) if lang == "en" else bool(re.search(SCRIPT[lang], name))


def translation(tags, lang, cc, *, allow_codes=True):
    tagged = tags.get("name:" + lang, "").strip()
    if tagged:
        return tagged
    name = tags.get("name", "").strip()
    if lang != LOCAL.get(cc) or not in_script(name, lang):
        return ""
    # Operator initials, platform numbers and terminal codes belong to the local name.
    plain = re.sub(rf"^JR(?=[{HAN}])|(?<=\s)[IVX]+$|T\d+", "", name) if allow_codes else name
    if not any("LATIN" in unicodedata.name(c, "") for c in plain):
        return name
    label = tags.get("name:en", "").strip()
    # A code can be the only difference between two stations.
    if CODE.fullmatch(label):
        return ""
    english = folded_name(label)
    if not english:
        return ""
    # Match on folded text but slice the original so local qualifiers survive.
    for i in range(1, len(name)):
        if name[i - 1].isalnum() and name[i].isalnum():
            continue
        left, right = name[:i], name[i:]
        for part, local in ((left, right), (right, left)):
            if folded_name(part) != english:
                continue
            local = local.strip(" \t\n\u00a0\u3000/／|｜:：‐‑–—-")
            if not in_script(local, lang) or re.search(r"[()（）\[\]]", BRACKETS.sub("", local)):
                continue
            if all(c.isspace() or c.isdigit() or unicodedata.category(c).startswith("P")
                   or in_script(c, lang) for c in local):
                return local
    return ""


def station_key(node):
    return node["name"], round(node["x"] * 1000), round(node["y"] * 1000)


def match_stations(nodes, stops, cc, langs):
    # The save uses world Mercator. Scale the search radius by latitude for ground metres.
    radius = realnet.R_EARTH
    by_name = defaultdict(list)
    for i, node in enumerate(nodes):
        if node.get("name"):
            by_name[key(node["name"])].append(i)
    if not by_name:
        return {}, {}
    xs = [node["x"] for node in nodes if node.get("name")]
    left, right = min(xs), max(xs)
    near = defaultdict(list)
    for sid, (tags, lon, lat) in stops.items():
        if not tags.get("name") and not tags.get("name:en"):
            continue
        x = radius * math.radians(lon)
        scale = math.cos(math.radians(lat))
        if max(left - x, x - right) * scale > realconfig.PLACE_M:
            continue
        aliases = {reallabels.pick_name(tags, cc), tags.get("name:en", ""), tags.get("name", "")}
        for k in {key(s) for s in aliases if s}:
            if not k or k not in by_name:
                continue
            y = radius * math.asinh(math.tan(math.radians(lat)))
            for i in by_name[k]:
                node = nodes[i]
                distance = math.hypot(node["x"] - x, node["y"] - y) * scale
                if distance <= realconfig.PLACE_M:
                    # Prefer the station's own spelling to a nearby qualified or platform name.
                    loose = cc == "jp" and in_script(node["name"], "ja") and node["name"] not in aliases
                    near[i].append((loose, distance, sid))
    names = {}
    called = defaultdict(set)
    for i, candidates in near.items():
        name = nodes[i]["name"]
        found = {}
        names[i] = found
        wanted = [lang for lang in langs if not in_script(name, lang)]
        candidates.sort()
        for _, _, sid in candidates:
            called[sid].add(i)
        for lang in wanted:
            # Prefer a direct translation to inferring that Latin letters are part of a local name.
            value = next((v for codes in (False, True) for _, _, sid in candidates
                          if (v := translation(stops[sid][0], lang, cc, allow_codes=codes))), "")
            if value:
                found[lang] = reallabels.unplatformed(value, keep_eki=True)
    return names, called


def route_stops(members):
    marked = [sid for ty, sid, role in members if ty == "n" and role.startswith(("stop", "platform"))]
    return marked, [sid for ty, sid, role in members if ty == "n" and not role]


def route_index(rels, called):
    routes = defaultdict(dict)
    # A master supplies a name, but a single service must meet the stop threshold.
    masters = defaultdict(list)
    for rid, (tags, members) in rels.items():
        if tags.get("type") == "route_master" or (
                tags.get("type") == "route" and members and all(ty == "r" for ty, _, _ in members)):
            for ty, route, _ in members:
                if ty == "r":
                    masters[route].append(tags)
    for rid, (tags, members) in rels.items():
        if tags.get("type") == "route":
            marked, unmarked = route_stops(members)
            for sid in marked or unmarked:
                for i in called.get(sid, ()):
                    routes[i][rid] = bool(marked), (*masters.get(rid, ()), tags)
    return routes


@cache
def numbered(lang):
    path = Path(realnet.ROOT, "app/src/i18n/messages", lang + ".json")
    return shared_lock.read_json(path)["lineActions.defaultName"]


def services(ids, routes):
    counts = Counter(rid for i in ids for rid in routes[i])
    return [(rid, count) for rid, count in counts.most_common() if count * 4 >= len(ids)]


def route_choices(label, ids, routes, cc):
    candidates = {rid: entry for i in ids for rid, entry in routes[i].items()}
    wanted = key(label)
    choices = []
    for rid, count in services(ids, routes):
        marked, entries = candidates[rid]
        for tags in entries:
            route = reallabels.line_name(tags, cc)
            names = (route, tags.get("name", ""), tags.get("name:en", ""))
            aliases = {key(n) for n in names}
            if wanted and any(n.endswith(wanted) for n in aliases):
                exact = BRACKETS.search(label) and any(reallabels.ARROW.sub(" - ", n) == label for n in names)
                rank = 3 if exact else 2 if wanted in aliases else 1
            elif wanted and wanted in (key(tags.get("ref", "")), key(route.replace(" Subway Line ", " Line "))):
                rank = 0
            else:
                continue
            choices.append(((marked, rank, count), rid, tags))
    return sorted(choices, key=lambda item: item[0], reverse=True)


def route_names(label, ids, routes, cc, langs):
    if match := re.fullmatch(r"Line (\d+)", label):
        return {lang: numbered(lang).format(n=match[1]) for lang in langs}
    if not label or CODE.fullmatch(label):
        return {}
    choices = route_choices(label, ids, routes, cc)
    result = {}
    for lang in langs:
        if in_script(label, lang):
            continue
        value = next((v for _, _, tags in choices if (v := translation(tags, lang, cc))), "")
        # reallabels.line_name also picks a Latin spelling, losing the chosen script.
        prefix, sep, rest = value.partition(": ")
        if sep:
            value = prefix if any(c.isdigit() for c in prefix) else rest
        value = reallabels.ARROW.sub(" - ", value)
        if not BRACKETS.search(label):
            value = re.sub(r"\s*[(（][^()（）]* - [^()（）]*[)）]$", "", value)
        if value and value != label:
            result[lang] = value
    return result


def clipped_ends(first, last, ids, routes, rels, stops, cc, langs):
    # A clipped service can still be named for stops outside the save.
    for rid, _ in services(ids, routes):
        pair = {}
        marked, unmarked = route_stops(rels[rid][1])
        for sid in unmarked + marked:
            if sid in stops:
                tags = stops[sid][0]
                pair[reallabels.pick_name(tags, cc)] = tags
        if first in pair and last in pair:
            for lang in langs:
                if (a := translation(pair[first], lang, cc)) and (b := translation(pair[last], lang, cc)):
                    yield lang, f"{a} - {b}"


def line_names(line, nodes, stations, routes, cc, langs, rels=None, stops=None):
    name = line["name"]
    body = re.sub(r"\s*（\d+）$", "", name)
    suffix = name[len(body):]
    label = body.removesuffix(" express")
    ids = set(line["stops"])
    ends = []
    first, sep, last = label.rpartition(" - ")
    head = first if sep else label
    for i in sorted(line["stops"], key=lambda i: -len(nodes[i].get("name", ""))):
        station = nodes[i].get("name")
        if station and (head == station or head.endswith(" " + station)):
            if sep:
                end = next((j for j in reversed(line["stops"]) if nodes[j].get("name") == last), None)
                if end is None:
                    break
                ends = [(i, station), (end, last)]
            else:
                ends = [(i, station)]
            label = head[:-len(station)].rstrip()
            break
    labels = route_names(label, ids, routes, cc, langs)
    if sep and not ends and rels and stops:
        for lang, pair in clipped_ends(first, last, ids, routes, rels, stops, cc, langs):
            labels.setdefault(lang, pair)
    result = {}
    settings = NAMES.get(cc, {})
    for lang in langs:
        value = labels.get(lang, "")
        # A pair of destinations cannot supply the line label before another pair.
        if not value or (ends and " - " in value and " - " not in label):
            value = settings.get(label, {}).get(lang, value)
        parts = [value or label]
        if ends:
            parts.append(" - ".join(stations.get(i, {}).get(lang, old) for i, old in ends))
        if body.endswith(" express"):
            parts.append(EXPRESS.get(lang, "express"))
        value = " ".join(filter(None, parts)) + suffix
        value = settings.get(name, {}).get(lang, value)
        clean = DIRECTION.sub("", value)
        if in_script(clean, lang):
            value = clean
        if value != name:
            result[lang] = value
    return result


def station_rows(nodes, stations):
    return [[*station_key(nodes[i]), names] for i, names in sorted(stations.items()) if names]


def build(save, stops, rels, cc):
    langs = sorted({"en", "ja", "ko", LOCAL.get(cc)} - {None})
    nodes = save["nodes"]
    stations, called = match_stations(nodes, stops, cc, langs)
    for i, node in enumerate(nodes):
        for lang, value in NAMES.get(cc, {}).get(node.get("name"), {}).items():
            if lang in langs and not in_script(node["name"], lang):
                stations.setdefault(i, {}).setdefault(lang, value)
    named = sum(bool(node.get("name")) for node in nodes)
    counts = Counter(lang for names in stations.values() for lang in names)
    langs = [lang for lang in langs if lang in ("en", LOCAL.get(cc)) or counts[lang] >= 0.8 * named]
    stations = {i: {lang: name for lang, name in names.items() if lang in langs} for i, names in stations.items()}
    routes = route_index(rels, called)
    lines = []
    for i, line in enumerate(save["lines"]):
        if names := line_names(line, nodes, stations, routes, cc, langs, rels, stops):
            lines.append([i, line["name"], names])
    return {"stations": station_rows(nodes, stations), "lines": lines}


def write(city, save, out):
    cc = realnet.REGION[city]

    def load(name):
        with Path(realconfig.NORI_PROC, cc, name + ".pkl").open("rb") as f:
            return pickle.load(f)

    network = readsave.read(save)
    data = build(network, load("stops"), load("rels"), cc)
    path = Path(out, city + ".names.json")
    shared_lock.write_atomic(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
    print(f"{city}: {len(data['stations'])} stations, {len(data['lines'])} lines -> {path}", flush=True)
    report_missing(city, network, data, cc)


def report_missing(city, network, data, cc):
    for kind, items, identity in (
        ("stations", network["nodes"], lambda i, n: station_key(n)),
        ("lines", network["lines"], lambda i, n: (i, n["name"])),
    ):
        rows = {tuple(k): names for *k, names in data[kind]}
        for lang in dict.fromkeys(("en", LOCAL.get(cc, "en"))):
            missing = set()
            for i, item in enumerate(items):
                if not (name := item.get("name")):
                    continue
                shown = rows.get(identity(i, item), {}).get(lang, name)
                if CODE.fullmatch(shown) or re.fullmatch(r"[mr]\d+", shown):
                    continue
                if not in_script(shown.replace("μ", ""), lang):
                    missing.add(name)
            if missing:
                print(f"{city} missing {lang} {kind}: {', '.join(sorted(missing))}")


def copy_checked(city, src, save):
    source = Path(src, city + ".names.json")
    target = Path(save).with_name(source.name)
    if not source.exists():
        print(f"{city}: no {source.name} to copy")
        target.unlink(missing_ok=True)
        return
    raw = shared_lock.read_bytes(source)
    data = json.loads(raw)
    network = readsave.read(save)
    stations = {station_key(n) for n in network["nodes"] if n.get("name")}
    for name, x, y, _ in data["stations"]:
        if (name, x, y) not in stations:
            raise ValueError(f"{city}: missing station {name} at {x}, {y}")
    for i, name, _ in data["lines"]:
        if not 0 <= i < len(network["lines"]) or network["lines"][i]["name"] != name:
            raise ValueError(f"{city}: missing line {i} {name}")
    shared_lock.write_atomic(target, raw)


if __name__ == "__main__":
    folder = Path(realnet.PACKS, "real")
    for city in sys.argv[1:] or realnet.SHIPPED:
        if city not in realnet.SHIPPED:
            sys.exit(f"{city} is not a shipped real network")
        write(city, folder / (city + ".save"), folder)
