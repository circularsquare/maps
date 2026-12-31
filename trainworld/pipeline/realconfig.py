"""Shared settings, paths and line keys for automatic real networks."""
import json
import math
import os
from functools import cache

import checkout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAPS = str(checkout.MAPS)


def shared_path(*parts):
    """A path under the maps root; in a worktree (<maps>/.tw-trees/<name>), which has no untracked data, the main
    tree's when the tree has none (noritetsu's extract and model, N02: all read only)."""
    p = os.path.join(MAPS, *parts)
    if not os.path.exists(p) and os.path.basename(os.path.dirname(MAPS)) == ".tw-trees":
        return os.path.join(os.path.dirname(os.path.dirname(MAPS)), *parts)
    return p


NORI_PROC = shared_path("noritetsu", "data", "proc")
LIST = os.path.join(HERE, "realauto.json")
OUT = os.path.abspath(os.environ.get("REALNET_OUT", os.path.join(ROOT, "data", "work", "realnet")))
KINDS = ("train", "subway", "light_rail", "tram", "monorail")
MOSTLY = 0.5
# stops of one name this close are one station
PLACE_M = 400.0


@cache
def configuration():
    with open(LIST, encoding="utf-8") as f:
        return json.load(f)


def listed():
    return configuration()["cities"]


def entry(city):
    return next((c for c in listed() if c["id"] == city), {})


def stated(pack):
    """Rates by route ref or name for the network."""
    return configuration()["tph"].get(pack, {})


def registry():
    return {c["id"]: c for c in json.load(open(os.path.join(ROOT, "app", "src", "game", "registry.json"), encoding="utf-8"))["cities"]}


def region_of(pack, reg=None):
    """noritetsu's region code for a pack: its country, lower case (HK and TW are regions of their own)."""
    return (entry(pack).get("country") or (reg or registry())[pack]["country"]).lower()


def metres(a, b):
    return math.hypot((a[0] - b[0]) * math.cos(math.radians(a[1])), a[1] - b[1]) * 111195


def line_key(net, l):
    """A line's key that stays put between builds: its route and its stations' keys in order."""
    return l["route"] + ":" + ",".join(net["stations"][i]["key"] for i in l["stops"])


def farther_path(out_dir, city):
    return os.path.join(out_dir, f"auto_{city}_farther.json")
