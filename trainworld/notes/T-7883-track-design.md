# Cable cars as track: the design (12-26)

Replaces notes/T-4334.md 3 and notes/T-7883-plan.md, which made a cable a ferry route in the air. Anita, 12-26: "i lean towards making it like a train tbh. with the main difference being like that it doesnt have some of the restrictions."
A read-only count of the exceptions came out for it, and the claims that decide it were looked up in the code again (marked *seen*). Nothing has been run. No rush, she says.

## The rule

A cable is a kind of track and a cabin is a train type. A cable line follows every rule a rail line does, except that **it doesn't hold track**: no sections, junctions, platforms or turns to wait for. One test says so, `ls.holds_track()`, false for buses, ferries and cables.

T-4334 turned this down because every capacity rule would need an exception. They already have one: about 20 places ask `!ls.is_bus()` (*seen*: capacity.rs 393, 794, 1011, 1016; sections.rs 50; spacing.rs 186, 245, 272; nudge.rs 90; move_train.rs 114, 258; gap_pass.rs 547, 678, 891, 935; gap_pass/auto.rs 382; span/gaps.rs 113, 189, 213).
Other `is_bus()` readers ask something else (a route with no track, a bus's size) and stay as they are: a cable has track.

## The track

- **Kind** Cable, its own join group, platform 20 m, always at +1, 21.6 km/h, drawn as two parallel cables, looking like double track zoomed in (hers, 12-26), but **one track** in the sim. Two tracks would need a crossover at each end and bring the end-turn rules back.
- **A tower is a bend inside one piece**, never a node: ends that meet at a node must line up, so a cable couldn't turn there. Stations stand inside a piece without splitting it, as rail ones do. Clicked towers are the saved bends; the ones in between (at most 300 m apart on any ground) come from the length and are never saved. Farther apart in mountains was dropped 12-26: she doubted it was realistic, and real ones agree with her
  (Doppelmayr's usual range is 150 to 300 m; Genting Skyway, in mountains, averages about 160 m: 3,380 m on 22 towers. Longer spans exist where a cable crosses a valley.)
- **A turn over 7 degrees** is a slow stretch, 15 m either side at 2 m/s, through `geom::cap_limits` (*seen*), which already does this for wrong-way track. In `edge_limits`, and in the drawing previews, which call `geom::limits` themselves.
- **Levels**: a highest level beside `lowest_level` in the track table. **Water**: `WATER_SPAN_MAX`, one 30 km number today (*seen*), becomes a column: 1 km for a cable.
- **Crossing other track** is always fine: one early return in `find_crossings`, one where new track is raised over old (wasm/bridges.rs `flat_spans`), and beside.rs near 685 to be read.
- **Branches only at stations, and later** (hers, 12-26: "i think branching should maybe be allowed but only at stations. and its kinda like not a core feature ofc / not super necessary"). Until stage 7, cable joins cable end to end only, two pieces at a point. Away from a station a branch is always refused.
- **One line on a cable** (mine): two lines would have to share a rope's cabins.

## The cabin

A row in the type table: 10 riders, 40 s stops, 60 s turning, US$0.1M, US$0.30 a km, a fleet of its own. A floor of 12 s between cabins comes from the row, since nothing else limits it.
Three places take a small vehicle for something else, whichever way cables are built: `crush()` counts one whole car at least (T-7595's `car_crush` cures it), the trip model takes anything under 0.75 of a car for a bus, and the renderer draws anything under a car as a bus.

## What comes with being track

The drawing tool, dragging bends, the station tool and its key 2, blueprint and Construct, move, delete, undo, price by km and ground, upkeep, saves, the line tool, the line panel, the diagram. Monorail shows the size of it: outside the tables the sim names it once.

## What decides whether this works

1. **One track with cabins going both ways.** Everything that asks "is this single track" has to be right for a cable: how stations split, which end a train uses, the sideways offset of the two directions, stations drawn with one track. **Tried first**: one cable, two stations, a cabin every 12 s, with the shared test in. If it fails, back here before anything else is built.
2. **The kind's number.** A saved piece has 3 bits for its kind (*seen*, encode.rs, decode.rs `fl >> 5 & 7`): 0 to 5 are taken, 6 and 7 go to rubber-tyred metro and maglev (landings 11 and 12). Cable is 8 and takes a fourth bit, bit 11 of the same number, with a level file. Bit 11 was single track's in body levels under 4 and since then must be 0, so the reader's
   check at bits 10 and 11 changes with it. Whichever of the three lands first adds the bit.
3. **7,200 departures a day each way.** The passes that work train by train skip a cable through the shared test. The boarding account doesn't, for any vehicle: measured in stage 1.

## Stages

| | What | Player sees |
|---|---|---|
| 1 (T-7883) | The kind, the cabin's row, `holds_track()`, crossing, level and water rules, the save bit; the trial above as its test; the departures measured | nothing |
| 2 | Towers: spacing, the price (US$7M a km, the same on any ground, and US$0.8M a tower, mine, for her to see), slow turns | nothing |
| 3 | Drawing: two parallel cables a cabin's width apart when zoomed in, towers, cabins, stations. **Cabins seen slowing down through a station, and going round from one cable to the other at the end stations** (hers, 12-26). Real ones creep through at 0.25 m/s and go round a big wheel. With 40 s in a station and a cabin every 12 s, three or four are inside at once, so they creep one behind another and never stand on the same spot: the drawn place follows from the arrival and departure times, which don't change. Towers keep their place on the ground at every zoom and fade out far away (hers, 12-26; the rule in notes/T-7941-plan.md) | nothing |
| 4 | The Cable car icon in the bar over the map (hers, 12-26), behind `nextRules()`, a tower a click, key 2 snapping to towers, lists, icon, text | under `?channel=next` |
| 5 | The trip model: a cabin isn't a bus, no fans | under `?channel=next` |
| 6 | Docs and wiki | the wiki |
| 7, optional | Branching at a station: cables from several directions meet at one station, each with its own line, and riders change there (my reading of hers). Two rules stand in the way today: the ends at a point must line up, and a station takes two pieces at most (`StationJunction`) | under `?channel=next`, or after 0.6 |

Six stages without the optional one, against the ferry way's eight. Stage 1's plan is written once landing 4 (T-7928) is in: it rewrites the same tables and lists of lines.
