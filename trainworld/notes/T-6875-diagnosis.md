# T-6875 diagnosis: riders ignore a ferry once a train line is built

Read-only diagnosis from the code, 2026-12-17. No code changed, no game run.

## What demi saw (Discord #general, 12-17, 13:42 to 14:18)

- 13:42: transit "both faster *and* cheaper" yet people take the car; the mode bar names a "Ferry" part ("i *am* the
  ferry", a joke: that is the train share split by kind of line, T-3695). Screenshot 237 KB.
- 13:51: the ferry "was being used and was profitable before"; lowering its fare "didn't do anything". Screenshot 11 KB.
- 13:59 (on 0.4): "it says it amounts to 325 min but it says 933?" Screenshot 34 KB (the trip explorer's train rows).
- 14:11: "oh ok", map screenshot 1 MB, then: "building the line to Narva, thus technically having a train connection to
  Helsinki made most people ignore the ferry".
- 14:18: "it seems to be both on 0.4 and 0.5".

So: a Tallinn - Helsinki ferry; a new Tallinn - Narva line closes a rail loop round the Gulf of Finland
(Narva - St Petersburg - Vyborg - Helsinki, demi has lines there); ferry riders drop. In the explorer, "Effective time"
(the main route's own) is 325 min, "Average effective time" (what the choice uses) is 933.
Attachments were not downloaded; message ids 1583192579229351958, 1583195070515904524, 1583196903670288476,
1583199859844980956 (`discord_reader.py --full --hours 24 --save` would fetch them). No save attached.

## Cause

Tallinn - Helsinki crosses a zone line, so it is the regional market's trip. Each 6 km zone picks its start (and end)
stations from an access list, and the list keeps a station mostly by how close it is, with two extra slots chosen by
network shape:

- `sim/src/demand/intercity/api.rs:370-395` `access_list`: the 8 best-weighted stations, then (T-4567) the best
  station of the longest line if longer than any listed, then (T-1506) the best station of each **track component**
  none of those is on, at most 10.
- `sim/src/demand/kernel/subzones.rs:219-240` `access_options`: a zone's rides to stations, the 6 cheapest lines
  within 15 km, then up to `RIDE_TRACK_MAX` 2 more by the same two rules (T-1511, T-3483).
- The components are the whole graph's, ferries and walks included (`intercity/setup.rs:408-410`,
  `station_components` at `kernel/subzones.rs:270`).

Before the Narva line, the ferry port (with the Helsinki side) was a different component from Tallinn's rail, so
every Tallinn zone within ride reach kept the port by the component slot. The Narva line joins the two networks
(round by St Petersburg), so the port is now on the same component as Tallinn's stations and loses that slot. The
longest-line slot doesn't save it either: the Narva line is longer than the ferry. Only zones where the port is among
the 8 best (next to it) still have it. Every other zone's only rail is the loop, about 933 perceived minutes, which
loses to the car. The same happens at the Helsinki end's lists.

Both versions have it: v0.4.7.4 has the component rule (`intercity/api.rs:128-146`, `kernel/subzones.rs:207-211`
there) without the longest-line slot, which matches "both on 0.4 and 0.5".

## The explorer (same fault, no separate display bug)

`app/src/ui/inspector/MarketTrip.tsx:452-477`: Legs, Fare, Time and "Effective time" are all the main route's (the
route most rail riders take, now the ferry riders from zones next to the port): 325. "Average effective time" is
`market_trip.rs:497-499`, h[6]: rail's logsum trip-weighted over every zone pair rail can serve, which since the Narva
line includes all the zone pairs whose only station pair is the loop: 933. The two rows are right about two different
things; the gap between them is the access-list fault showing. Fare and time are never taken from different routes.

## Invariant and how sure

Invariant: a station that gives a zone its own way somewhere (here the only short way to Helsinki) stays in that
zone's access list and rides however the rest of the network is joined; building a line never takes a
station out of a zone's reach.

This is the third case of one fault family: T-1506 (an unlinked inter-city station missing from lists), T-4567 (an
inter-city station dropped once a feeder line reached it; its note describes this exact failure). T-4567 added one
more slot; this case gets past that slot too. Not a repeat ask in notes/repeats.md, and no fixed ferry bug in
ARCHIVE.md matches.

Sure of the mechanism (the code is explicit and matches "technically having a train connection" and both versions);
moderately sure it is all of demi's drop, since it needs Tallinn to have 6+ lines cheaper to ride to than the port
from most zones, and 8+ better-weighted stations, and the port not within a change walk of Tallinn's rail before.
Demi builds dense city networks, so likely.

## Simplest fix

Choose the extra slots by lines instead of track components: past the cheapest, keep the best station of each line
none of the kept stations is on, longest first, up to the cap. This folds the component slot (T-1506, T-1511) and the
longest-line slot (T-4567, T-3483) into one rule. Open point for the plan: with the cap at 2 extra rides and 10 list
entries, a city with several rail lines longer than the ferry could still crowd it out; the plan should say whether
the cap grows or the order changes (for example a line whose stops are all outside the kept stations' lines' reach
first). It moves routes, so the full Rust suite and the orchestrator's NYC figure diff apply.

## Reproduction, if the code is not enough

Demi's save (Tallinn - Helsinki ferry plus the Narva line), loaded twice: as is and with the Narva line deleted;
compare the Tallinn zones' access lists (whether the port is listed) and the ferry's riders. No scene in
docs/test-scenes.md has a ferry with a competing rail line; Anita's Helsinki saves have a dense Tallinn but no ferry
is recorded in them. After the fix, a cargo test of the invariant copying that shape (dense city, ferry to a second
city, a long rail loop joining them): the port stays in the lists before and after the loop.
