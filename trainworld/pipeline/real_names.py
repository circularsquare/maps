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
import realauto
import realnet
import shared_lock

LOCAL = {"jp": "ja", "kr": "ko", "ru": "ru", "cn": "zh-Hans", "tw": "zh-TW", "hk": "zh-TW", "eg": "ar"}
EXPRESS = {"ja": "急行", "ko": "급행", "ru": "экспресс", "zh-Hans": "快车", "zh-TW": "快車", "ar": "سريع"}
HAN = r"㐀-鿿"
SCRIPT = {"ja": f"[ぁ-ヿ{HAN}]", "ko": "[가-힣]", "ru": "[А-яЁё]", "ar": "[ء-ي]",
          "zh-Hans": f"[{HAN}]", "zh-TW": f"[{HAN}]"}
CODE = re.compile(r"[A-Z\d;]+")
BRACKETS = re.compile(r"\([^)]*\)|（[^）]*）|\[[^]]*\]")


def folded_name(name):
    return realauto.fold(name).replace(" ", "").replace("_", "")


def key(name):
    return folded_name(BRACKETS.sub("", name))


def in_script(name, lang):
    return realauto.latin(name) if lang == "en" else bool(re.search(SCRIPT[lang], name))


def translation(tags, lang, cc):
    tagged = tags.get("name:" + lang, "").strip()
    if tagged:
        return tagged
    name = tags.get("name", "").strip()
    if lang != LOCAL.get(cc) or not in_script(name, lang):
        return ""
    if not any("LATIN" in unicodedata.name(c, "") for c in name):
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
    near = defaultdict(list)
    for sid, (tags, lon, lat) in stops.items():
        if not tags.get("name") and not tags.get("name:en"):
            continue
        aliases = {realauto.pick_name(tags, cc), tags.get("name:en", ""), tags.get("name", "")}
        for k in {key(s) for s in aliases if s}:
            if not k or k not in by_name:
                continue
            x = radius * math.radians(lon)
            y = radius * math.asinh(math.tan(math.radians(lat)))
            for i in by_name[k]:
                node = nodes[i]
                distance = math.hypot(node["x"] - x, node["y"] - y) * math.cos(math.radians(lat))
                if distance <= realauto.PLACE_M:
                    near[i].append((distance, sid))
    names = {}
    called = defaultdict(set)
    for i, candidates in near.items():
        name = nodes[i]["name"]
        found = {}
        names[i] = found
        wanted = [lang for lang in langs if not in_script(name, lang)]
        for _, sid in sorted(candidates):
            called[sid].add(i)
            for lang in wanted:
                if lang not in found and (value := translation(stops[sid][0], lang, cc)):
                    found[lang] = realauto.unplatformed(value)
    return names, called


def route_index(rels, called):
    routes = defaultdict(dict)
    # A master supplies a name, but a single service must meet the stop threshold.
    masters = defaultdict(list)
    for rid, (tags, members) in rels.items():
        if tags.get("type") == "route_master":
            for ty, route, _ in members:
                if ty == "r":
                    masters[route].append(tags)
    for rid, (tags, members) in rels.items():
        if tags.get("type") == "route":
            for ty, sid, role in members:
                if ty == "n" and role.startswith(("stop", "platform")):
                    for i in called.get(sid, ()):
                        routes[i][rid] = (*masters.get(rid, ()), tags)
    return routes


@cache
def numbered(lang):
    path = Path(realnet.ROOT, "app/src/i18n/messages", lang + ".json")
    return shared_lock.read_json(path)["lineActions.defaultName"]


def route_names(label, ids, routes, cc, langs):
    if match := re.fullmatch(r"Line (\d+)", label):
        return {lang: numbered(lang).format(n=match[1]) for lang in langs}
    if not label or CODE.fullmatch(label):
        return {}
    counts = Counter()
    candidates = {}
    for i in ids:
        counts.update(routes[i].keys())
        candidates.update(routes[i])
    wanted = key(label)
    best = (False, 0)
    chosen = {}
    for rid, count in counts.items():
        if count * 4 < len(ids):
            continue
        for tags in candidates[rid]:
            aliases = {key(n) for n in (realauto.line_name(tags, cc), tags.get("name", ""), tags.get("name:en", ""))}
            rank = (wanted in aliases, count)
            if rank > best and wanted and any(n.endswith(wanted) for n in aliases):
                best, chosen = rank, tags
    result = {}
    for lang in langs:
        if in_script(label, lang):
            continue
        value = translation(chosen, lang, cc)
        # realauto.line_name also picks a Latin spelling, losing the chosen script.
        prefix, sep, rest = value.partition(": ")
        if sep:
            value = prefix if any(c.isdigit() for c in prefix) else rest
        value = realauto.ARROW.sub(" - ", value)
        if not BRACKETS.search(label):
            value = re.sub(r"\s*[(（][^()（）]* - [^()（）]*[)）]$", "", value)
        if value and value != label:
            result[lang] = value
    return result


def line_names(line, nodes, stations, routes, cc, langs):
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
    result = {}
    for lang in langs:
        parts = [labels.get(lang, label)]
        if ends:
            parts.append(" - ".join(stations.get(i, {}).get(lang, old) for i, old in ends))
        if body.endswith(" express"):
            parts.append(EXPRESS.get(lang, "express"))
        value = " ".join(filter(None, parts)) + suffix
        if value != name:
            result[lang] = value
    return result


def station_rows(nodes, stations):
    return [[*station_key(nodes[i]), names] for i, names in sorted(stations.items()) if names]


def build(save, stops, rels, cc):
    langs = sorted({"en", "ja", "ko", LOCAL.get(cc)} - {None})
    nodes = save["nodes"]
    stations, called = match_stations(nodes, stops, cc, langs)
    named = sum(bool(node.get("name")) for node in nodes)
    counts = Counter(lang for names in stations.values() for lang in names)
    langs = [lang for lang in langs if lang in ("en", LOCAL.get(cc)) or counts[lang] >= 0.8 * named]
    stations = {i: {lang: name for lang, name in names.items() if lang in langs} for i, names in stations.items()}
    routes = route_index(rels, called)
    lines = []
    for i, line in enumerate(save["lines"]):
        if names := line_names(line, nodes, stations, routes, cc, langs):
            lines.append([i, line["name"], names])
    return {"stations": station_rows(nodes, stations), "lines": lines}


def write(city, save, out):
    cc = realnet.REGION[city]

    def load(name):
        with Path(realauto.NORI_PROC, cc, name + ".pkl").open("rb") as f:
            return pickle.load(f)

    data = build(readsave.read(save), load("stops"), load("rels"), cc)
    path = Path(out, city + ".names.json")
    shared_lock.write_atomic(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
    print(f"{city}: {len(data['stations'])} stations, {len(data['lines'])} lines -> {path}", flush=True)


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
