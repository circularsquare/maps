"""T-6846: the extra people a holiday place draws long trips by, from its hotel rooms and the hand list
(notes/T-7600-holidays.md "The rule"). An extra moves trips and makes none.

Everything is in people, before the income factor. A place's rooms beyond the usual number for its people in its country,
times the share of guests from home, count PER_ROOM_FAR people a room for faraway trips and PER_ROOM_NEAR for nearby ones.
A whole-place row of holiday_places.csv takes faraway LIST_STRENGTH of the way from that to its own number, and its nearby
number as it stands. A row with a `km` is a resort town: its nearby number goes to the rooms in its circle, which leave
the nearby count of the place they are in. A row belongs to the place its point is in; its id is only checked
(checks/market_check.py). A country without a rate (its hotels not read, hotel_rooms.py) has no extra from rooms.
"""
import csv
import gzip
import hashlib
import json
from collections import namedtuple
from pathlib import Path

import numpy as np

import borders
import hotel_rooms
import shared_lock
import world_field as W

LIST = Path(__file__).resolve().parent / "holiday_places.csv"
PER_ROOM_FAR, PER_ROOM_NEAR = 100.0, 50.0
LIST_STRENGTH = borders.load_longhaul()["list_strength"]

# one spread of extra people: points and each one's share, and what they share out (visits a year only from a town)
Part = namedtuple("Part", "lon lat share faraway nearby visits")


def read_list(path=LIST):
    number = lambda s: float(s) if s.strip() else None
    with open(path, encoding="utf-8", newline="") as f:
        return [{**r, **{k: number(r[k]) for k in ("lon", "lat", "people", "km", "faraway", "nearby", "full_share", "visits")}}
                for r in csv.DictReader(f)]


class Holidays:
    """Every place's extras. `places` is {id: (people, country)} in the registry's order, people None for a place with no
    market row yet. `rooms` is hotel_rooms.py's table and `locate` its place finder; a test passes its own."""

    def __init__(self, places, rooms=None, listed=None, locate=None):
        if rooms is None:
            if not hotel_rooms.OUT.exists():
                raise SystemExit(f"no {hotel_rooms.OUT}: run pipeline/hotel_rooms.py")
            rooms = json.loads(gzip.decompress(shared_lock.read_bytes(hotel_rooms.OUT)))
        listed = read_list() if listed is None else listed
        self.places, self.rates = places, rooms["countries"]
        self.lon, self.lat, self.rooms = np.array(rooms["cells"], float).reshape(-1, 3).T
        ids = list(places)
        at = (locate or hotel_rooms.locate)(ids, np.append(self.lon, [r["lon"] for r in listed]),
                                            np.append(self.lat, [r["lat"] for r in listed]))
        n = len(self.lon)
        order = np.argsort(at[:n], kind="stable")
        cut = np.searchsorted(at[:n][order], np.arange(len(ids) + 1))
        self.cells = {cid: order[cut[k]:cut[k + 1]] for k, cid in enumerate(ids)}
        self.whole, self.towns, self.left_out = {}, {}, []
        self.in_town = np.zeros(n, bool)
        for r, k in zip(listed, at[n:]):
            home = ids[k] if k >= 0 else None
            why = ("no source" if not r["source"].strip() else "its point is in no place" if home is None
                   else f"{home} has a whole-place row already" if r["km"] is None and home in self.whole else None)
            if why:
                self.left_out.append(f"{r['name']} ({r['id']}): {why}")
            elif r["km"] is None:
                self.whole[home] = r
            else:
                circle = np.flatnonzero(W.km(r["lon"], r["lat"], self.lon, self.lat) <= r["km"])
                self.towns.setdefault(home, []).append((r, circle))
                self.in_town[circle] = True
        # what every near sum is made from but the places' people: a file with another key has old sums
        near = [[r[k] for k in ("lon", "lat", "km", "nearby")] for r in listed if r["nearby"] is not None]
        self.key = hashlib.sha1(json.dumps([rooms, near, PER_ROOM_NEAR], sort_keys=True).encode()).hexdigest()[:12]

    def _part(self, cells, row, faraway=0.0, nearby=0.0, visits=0.0):
        """Shared out by the rooms of `cells`, at the row's own point where there are none."""
        w = self.rooms[cells]
        if w.sum() <= 0:
            return Part(np.array([row["lon"]]), np.array([row["lat"]]), np.ones(1), faraway, nearby, visits)
        return Part(self.lon[cells], self.lat[cells], w / w.sum(), faraway, nearby, visits)

    def over(self, cells, people, country, abroad=False):
        rate = self.rates.get(country)
        if not rate:
            return 0.0
        rooms = max(0.0, self.rooms[cells].sum() - rate["usual"] * people)
        return rooms * (1 - rate["home"] if abroad else rate["home"])

    def abroad(self, cid, people, country):
        rooms = self.over(self.cells[cid], people, country, abroad=True)
        return PER_ROOM_FAR * rooms, self.whole.get(cid, {}).get("full_share")

    def extras(self, cid, people=None, country=None):
        """A place's extras as `Part`s, for its row's people and country, or those of a file being built."""
        had = self.places[cid]
        people, country = had[0] if people is None else people, country or had[1]
        if people is None:
            return []
        own, row = self.cells[cid], self.whole.get(cid)
        rest = own[~self.in_town[own]]
        faraway = PER_ROOM_FAR * self.over(own, people, country)
        nearby = PER_ROOM_NEAR * self.over(rest, people, country)
        if row and row["faraway"] is not None:
            faraway += LIST_STRENGTH * (row["faraway"] - faraway)
        if row and row["nearby"] is not None:
            nearby = row["nearby"]
        out = [self._part(own, row, faraway=faraway)] if faraway else []
        out += [self._part(rest, row, nearby=nearby)] if nearby else []
        return out + [self._part(circle, r, nearby=r["nearby"], visits=r["visits"] or 0.0)
                      for r, circle in self.towns.get(cid, [])]

    def totals(self, cid):
        """A place's faraway and nearby extra people and its towns' visits a year."""
        return np.sum([p[3:] for p in self.extras(cid)] or [(0.0, 0.0, 0.0)], axis=0)

    def nearby(self):
        """Every place's nearby extra by country: {iso2: (lon, lat, people)}."""
        by = {}
        for cid, (_, country) in self.places.items():
            for p in self.extras(cid):
                if p.nearby:
                    by.setdefault(country, []).append((p.lon, p.lat, p.share * p.nearby))
        return {c: tuple(map(np.concatenate, zip(*parts))) for c, parts in by.items()}

    def misplaced(self):
        """Whole-list faults for a person to look at: a row left out, a point in another place than its id says, a
        place whose people moved more than 20% since its number was set."""
        out = list(self.left_out)
        rows = [(cid, r) for cid, r in self.whole.items()] + [(cid, r) for cid, ts in self.towns.items() for r, _ in ts]
        for cid, r in rows:
            people = self.places[cid][0]
            if cid != r["id"]:
                out.append(f"{r['name']}: its point is in {cid}, its id says {r['id']}")
            elif people and abs(people / r["people"] - 1) > 0.2:
                out.append(f"{r['name']}: {cid} has {people:,.0f} people, {r['people']:,.0f} when its number was set")
        return out


def load(reg, rows):
    """The registered places' extras, by the registry `reg` and the market rows."""
    of = lambda cid: (rows[cid]["pop"], rows[cid]["country"]) if cid in rows else (None, None)
    H = Holidays({c["id"]: of(c["id"]) for c in reg["cities"] if "place" in c})
    for line in H.left_out:
        print(f"holiday list, left out: {line}", flush=True)
    bare = sorted({c for _, c in H.places.values() if c} - H.rates.keys())
    if bare:
        print(f"no hotel rate, so no extra from rooms: {' '.join(bare)}", flush=True)
    return H
