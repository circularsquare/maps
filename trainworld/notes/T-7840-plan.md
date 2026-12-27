# T-7840 plan, sim half: Holiday visitors arrive at the hotels inside a zone

**From its second check (12-27, T-7840-check2.md; wins over the text below).** 1. `selected_weights` (selection.rs:637) must keep a square whose only weight is `arriving` (w[3] > 0), so a square with rooms and no homes or jobs isn't dropped. 2. market_trip.rs: the loop over longer trips (:381) and `want` (:286) stay gated on w[z] > 0; `e_hits` goes over we[z] > 0, as `c_hits` does for wc; w and we are looked at together only for the early exit at :234.


**Easy: yes.** One builder run, about 60 minutes. Nothing extra to download, no extra work in a solve, and a game with no holiday place open behaves as today to the bit. Can start once the checks of the long trips switch are in.

Rewritten 2026-12-27 on master 1996bff4d, after the switch (b9808a32b) and Holidays as their own purpose (T-7842, in it). Nothing built or run. The zone figures are measured from the live zone files and rows (scratch `t7840/x_gap.py`, `x_forms.py`); minutes and line counts are estimates. **What changed from the 12-26 version:** x no longer needs `Rule.rt` or a weighted mean of two parts, since `Zone` now has the holiday part of its nearby draw; the line numbers; three readers that now also carry holidays. The rule, the steps and the test are the same. `T-7840-check.md` and `T-7840-read-readers.md` are about the old version.

## The model

**Invariant: in a zone with a holiday extra and hotels, the part x of its arriving long trips (Holidays and Long trips together) is spread over its 600 m squares by hotel rooms, and the rest by people + 2 x jobs, as today. A zone's shares add up to 1.**

So there is still one arriving share a square, with the hotels mixed into it:

    arriving(square) = (1 - x) * (its people + 2 jobs / the zone's) + x * (its rooms / the zone's rooms)
    x = hol_a / draw_a      (the holiday part of what the zone draws from nearby)

x is 0 when the zone has no rooms in `hol_sq` or no nearby extra in `hol`.

**Why the nearby part alone is enough.** The exact x, estimated below from the places' rows, would weigh the nearby part, the faraway part and the part from abroad by how many visitors each brings, which needs every place's row for every resort. Compared over all 59,921 zones with an extra and hotels:

| | Arriving long trips on the wrong square, all these zones | In zones where hotels should take over 30% |
|---|---|---|
| Today (no hotels) | 19.4% | 62% |
| x from the nearby part | 2.0% | 5% |
| x from the nearby part, 10% of the faraway part mixed in | 1.8% | 5% |

It is worst where most visitors come from far away or abroad (16% on the wrong square, today 77%).

| Hotel zone (rooms) | x used | Exact x |
|---|---|---|
| Orlando zone 29 (11,995) | 0.76 | 0.82 |
| Orlando zone 70 (11,103) | 0.90 | 0.91 |
| Orlando zone 74 (11,061) | 0.71 | 0.77 |
| Las Vegas (`lav`) zone 146 (45,147) | 0.86 | 0.83 |
| Shanghai zone 114 (36,558) | 0.46 | 0.28 |
| Nice zone 123 (4,973) | 0.37 | 0.69 |
| New York (hotels, no extra) | 0, so unchanged | 0 |

**Why not a second list of stations for holiday visitors.** The solve would then need each pair's trips split in two and up to twice the station pairs wherever a hotel zone is an end. The solve already mixes everyone going to a zone into one list (up to 8 stations), whichever square they go to. Mixing the hotels in there is the same step.

**Why nothing simpler works.** Moving the zone's middle does nothing, since stations are reached from the squares. Adding rooms to a square's jobs would move commutes, outings, parking and crowding of streets too.

**The lies, all small:**
- One x for all visitors to a zone, wherever they come from (the table above).
- Holidays and Long trips are spread over a zone's squares alike, so a hotel square and an ordinary square of one zone have the same part in yellow, and with only Long trips shown some of them sit at the hotels too. The zone's own split stays right. Splitting them by square would need a second weight in every loop of the four readers below; not worth it unless a player asks.
- In the solve, ordinary and holiday visitors to a zone choose from the same mixed list.
- The solve sends each pair's trips both ways from homes at one end to the arriving share at the other. So the ride home from a resort still starts at the residents' homes, as today for every zone. Circles on the map count there and back at the hotel.

## Cost, counted by reading

| | Cost |
|---|---|
| Download | none: `hol_sq` is already in the zone files (3.70 MB over all 4,944, 0.23%) |
| Solve (`pass.rs`) | none: still one arriving list a zone, at most 8 stations (`ACCESS_MAX`), the same zone pairs |
| New network layout (`set_access`) | one test a square; in zones with x above 0 also one binary search (at most 19 steps with the whole world open) |
| Memory | 8 bytes a zone, and 8 bytes a hotel square of a zone with x above 0, held twice (zone input and market). Innsbruck, the worst place: 1,544 squares, about 25 KB. All the world at most 5 MB for the squares |
| Questions (selections, map circles, trip explorer) | the same loops, one more number a selected zone |

The same stations stay in reach of a zone, since every hotel square is already one of its squares; only their weights change, and with them which 8 are kept. So the zones served and the zone pairs stay the same.

## Who reads the arriving share

Found on 1996bff4d with `grep -rnE "w_attr|jobs\[ci?\]|access_work|attr_w|selected_weights|trip_weights|commute_weights" sim/src/demand/intercity`. Owner after this: `Market::square_shares` (new), with `Market::arriving` (new) for the mix. "Long trips" below means both kinds, Holidays included.

| Place on master (`sim/src/demand/intercity/`) | Used for | After |
|---|---|---|
| `setup.rs:452`, `:476` (`work`, becomes `access_work`) | long trips | **arriving** |
| `setup.rs:483` (`ew`, becomes `access_ew`) | everyday outings | today's share |
| `setup.rs:453`, `:480` (`cjw`) | commutes | today's |
| `selection.rs:406` (`selection`), read at `:443`, `:448`, `:493` | long trips | **arriving** |
| `selection.rs:406`, read at `:577` | outings | today's |
| `selection.rs:618` (`selected_weights`), `w[1]` read at `:673-731` and `:864-865` | long trips, all and by rail | **arriving** |
| the same, `w_arr[end]` read at `:803` and in the outings loop at `:1055` | outings | today's |
| `selection.rs:1229` (`zone_legs`), read at `:1358` as `attr * (v[4 + j] + v[20 + j])` | long trips `v[4 + j]`, outings `v[20 + j]` | **arriving** for the first, today's for the second |
| `market_trip.rs:81` (`trip_weights`), `w` read at `:399` | long trips | **arriving** |
| the same `w` read at `:256` | outings | today's: needs its own weights |

The holiday parts beside the long trips (`by_end[2 + dir]`, `hol[dir]`, `long_part`) are multiplied by the same weight as the trips they are part of, so they follow with no change of their own.

Read `access_work` and need no change: `pass.rs` 129, 210, 458, `setup.rs` 293, 502, 508, 513, 544, `market_trip.rs` 287, 345, `exports.rs:106`, `mem.rs:77`, `t2216.rs` 275, 286.
Read `w_attr` for something else and stay: zone and place middles and parking (`build.rs` 283, 332-333, 434-447), and the streets (`build.rs:680`), which serve outings too. `marketRule.ts` uses no square's share.
The app gets legs by 600 m square and shares them among the square's cells (`demandQueries.ts#regionalPart`), so it needs no change. No hotel square in the six places looked at (Orlando, Las Vegas, New York, Tokyo, Jeju, Innsbruck) is without people and jobs, so none lacks a cell to take them.

## Steps

1. **Read `hol_sq`.** `ZoneRaw` and `ZoneIn` get it, beside `hol` (absent: empty). `build_for` refuses a square index out of range and a number that isn't finite or is under 0, as it does for `hol`.
2. **Build once**, right after the loop over `zin.hol` in `build.rs` (line 280), where `hol_a` and `draw_a` are complete. `Zone` gets `hotel`, the x above: `hol_a / draw_a` if the zone has rooms, else 0. It is stored and not worked out from `hol_a` at each use, because a zone with an extra and no rooms must stay as today. `Market` gets one list, ascending by square: [square, its part of its zone's rooms], only for zones with `hotel` above 0. The squares are laid out place by place (`pack_first_site`) and every live file has `hol_sq` ascending; sort a place's part anyway, so a file out of order can't break the search.
3. **`Market::arriving`** takes a square and its share today, and gives the mix; with `hotel` at 0 it returns the share untouched. `set_access` calls it for `work` only and keeps its own 4-byte arithmetic, so other zones stay the same to the bit.
4. **`Market::square_shares`** gives a square's four shares of its zone (people, people + 2 jobs, jobs, arriving), times a selected part, multiplied in the order `selected_weights` uses today. `selected_weights` and `zone_legs` call it.
5. **`selection` and the trip explorer use `selected_weights`** in place of their own copies of the same sums. Long trips read arriving, outings today's share, commutes jobs. Tests on "has any long trips here" (`:443`, `:673`, `:682`, `:864`) test people and arriving. `market_trip_w` gets the outings' weights beside the two it has, and goes through the zones that have either; `market_trip_between` passes ones for all three.
6. Docs and the changelog item.

**Stop and report** if any all-modes total of a whole place, or its holiday part, differs from master's in the same test.

## Deletes

- `market_trip.rs#trip_weights` and `#commute_weights`: replaced by `selected_weights`.
- The weights loop at the top of `selection.rs#selection`, and its three vectors: the same.
- The share formulas in `zone_legs`.

So the formula sits in one function where four had it. `set_access` keeps its own because of its rounding. No old path stays beside the new one, and nothing is saved, so no save converts.

## What the player will see

Around resorts, circles for holidays and long trips at the destination end sit on the hotel areas instead of on nearby shops and offices, and the trip counts of a selected hotel area go up while other parts of the same 6 km zone go down. A station by the hotels gets more of these riders arriving, and one by the offices fewer. Places without holiday extras, a place's total trips, commutes and everyday outings don't change.

## Not asked for

- Idea, left out: should visitors also start their ride home at the hotels? In the solve they start at residents' homes, in every zone, not only resorts. It would need each pair's trips split by whose they are inside the solve, so it isn't small.

## Rules, goals, edit time, derived state

- Track rules: none added, none removed. Goals: no refusal added, none made less true.
- Edit time: no new scan inside a loop over stops, pairs or lines, no cache skipped. The one added test a square is in `set_access`, which already visits every square and runs only when the stations' layout changes.
- Derived state: `hotel` and the list are made with the market from the zone files and never change after. Nothing to keep in sync.
- Kept browser results from an older build show until the first new solve, as today. Don't raise `CACHE_FORMAT`.

## Production files

- trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Zone#Market
- trainworld/sim/src/demand/intercity/build.rs#build_for
- trainworld/sim/src/demand/intercity/market.rs#arriving#square_shares (both new)
- trainworld/sim/src/demand/intercity/setup.rs#set_access
- trainworld/sim/src/demand/intercity/selection.rs#selection#selected_weights#selection_all#selection_rail#zone_legs
- trainworld/sim/src/demand/intercity/market_trip.rs#trip_weights#commute_weights#market_trip#market_trip_between#market_trip_w
- trainworld/sim/src/demand/intercity/mem.rs#*
- trainworld/sim/src/demand/intercity/tests.rs#holiday_visitors_arrive_at_the_hotels (new)
- trainworld/docs/regional.md
- trainworld/docs/demand-market.md
- trainworld/wiki/between-cities.md
- trainworld/changelog/next.json

## Docs and changelog

Docs: `regional.md` "5.2 Where a long-distance trip starts and ends" (the rule) and "Seeing them" (a square's share of arrivals), and its line on `hol_sq`, which now has a reader; `demand-market.md` where `selection_flows` weighs squares ("jobs by attraction share"); one sentence in the wiki's "Holiday places".
Changelog, Demand, a draft for Anita: "holiday visitors now arrive at the hotels inside a resort area, like around Disney World". `next.json` already has two holiday items for 0.6; if it ships in 0.6 too, join it to "holiday places like Orlando, Okinawa and Hawaii get more visitors from the rest of their country".

## Tests and done command

One new test. Copy the fixture from `world_packs` and `zpack` in `intercity/tests.rs`, with a second square a few km from the first in one zone of place 0, `hol` on that zone and all its rooms on the second square; lines from `world_lines`, outings from `with_everyday` (as `zone_legs_add_up_to_a_whole_place_selection`). Its comment cites `docs/regional.md` "5.2 Where a long-distance trip starts and ends". It must show:
- each zone's arriving shares add up to 1, and the hotel square's is the formula's;
- against the same world without `hol_sq`: every zone pair's trips the same, a whole place's all-modes selection the same, holiday part included, and only the long trips arriving move between the two squares; commute and outing lists and figures the same;
- the selection, the map's legs by square and the trip explorer give the hotel square the same long trips;
- a zone with rooms but no extra, and one with an extra but no rooms, equal the world without `hol_sq` to the bit;
- a square index out of range is refused.

Existing tests pass unedited, `selection_all_and_rail_match_selection`, `the_explorer_counts_commutes_as_the_selection` and those of `t7842.rs` above all: they guard steps 4 and 5.

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/gates.mjs --change feature

`worker_allowlist.py` allows all three. No game check and no benchmark in the tree (budget row "Trip figures, sim"). The landing's figure diff is the orchestrator's: all-modes trips must equal master's, and rail riders may move only for trips to zones with x above 0. If the typical save has no such zone, it should show no change at all; look at Orlando's hotel zones once in the game after landing.

## Order and builder

- **Any time after the switch's checks.** T-7842 is in, and on 12-27 no agent tree had edits in these files.
- World data's half is done: `hol_sq` is in every live zone file (T-6846 H2, f3e1975a6).
- **Builder: Opus, about 60 minutes** (T-6048 42, T-5958 56, both measured, in the same files), about 120 lines added and 60 removed. Opus because a reader given the wrong share crashes nothing and only shifts numbers.
- When it lands, `T-7600-holidays.md` section 2, "Inside a zone nothing changes", is out of date.

VERDICT: simplest
