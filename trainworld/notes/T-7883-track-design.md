# Cable cars as track: the design (12-26)

Replaces notes/T-4334.md 3 and notes/T-7883-plan.md, which made a cable a ferry route in the air. Anita, 12-26: "i lean towards making it like a train tbh. with the main difference being like that it doesnt have some of the restrictions."
A read-only count of the exceptions came out for it, and the claims that decide it were looked up in the code again (marked *seen*). Nothing has been run. No rush, she says.

## The rule

A cable is a kind of track and a cabin is a train type. A cable line follows every rule a rail line does, except that **it doesn't hold track**: no sections, junctions, platforms or turns to wait for. One test says so, `ls.holds_track()`, false for buses, ferries and cables.

T-4334 turned this down because every capacity rule would need an exception. They already have one: about 20 places ask `!ls.is_bus()` (*seen*: capacity.rs 393, 794, 1011, 1016; sections.rs 50; spacing.rs 186, 245, 272; nudge.rs 90; move_train.rs 114, 258; gap_pass.rs 547, 678, 891, 935; gap_pass/auto.rs 382; span/gaps.rs 113, 189, 213).
Other `is_bus()` readers ask something else (a route with no track, a bus's size) and stay as they are: a cable has track.

## The track

- **Kind** Cable, its own join group, platform 20 m, 21.6 km/h, **always double track**, one way on each, as train track is laid (her question, 12-26: why one track and not two). So the two parallel cables she wants to see are the two tracks, and each direction's cabins have their own. No single cable, no third track, no setting a way.
- **Turning at an end station**: a cabin goes round from one track to the other, with no crossover. The one new track rule. Today a turn must leave on the track it came in on (T-5049; *seen*: compile.rs near 827, `cut_from`, `turns_into`), so for a cable those three allow the other track and only that. What asks "does this path turn back here" goes by the side of the station and not by the track (*seen*, `turns_back`), so it should answer right as it is. Not run.
  An earlier version had one track in the sim drawn as two, to keep clear of crossovers and the end-turn rules. That was the worse trade: it needed the split of the two directions, the ends and the drawing all told that this single track isn't one.
- *(Changed 12-28, notes/T-7883-bar-plan.md: the track tool stays as it is, each click ends a piece, and a tower stands at every such end or at the bend just past it.)* **A tower is a bend inside one piece**, never a node: ends that meet at a node must line up, so a cable couldn't turn there. Stations stand inside a piece without splitting it, as rail ones do. Clicked towers are the saved bends; the ones in between (at most 300 m apart on any ground) come from the length and are never saved. Farther apart in mountains was dropped 12-26: she doubted it was realistic, and real ones agree with her
  (Doppelmayr's usual range is 150 to 300 m; Genting Skyway, in mountains, averages about 160 m: 3,380 m on 22 towers. Longer spans exist where a cable crosses a valley.)
- *(Dropped 12-28: a cabin takes a bend by its radius, as every vehicle does.)* **A turn over 7 degrees** is a slow stretch, 15 m either side at 2 m/s, through `geom::cap_limits` (*seen*), which already does this for wrong-way track. In `edge_limits`, and in the drawing previews, which call `geom::limits` themselves.
- **Levels**: real ones, picked in the bar as for train track, from +1 up (her question, 12-26: why not a real grade, and no crossing through things). `lowest_level` +1 is a value in the table it already has, as monorail's is ground; no highest level of its own. **Picking Cable car starts at +3** (hers, 12-27: towers are usually 15 m or more), and +1 and +2 stay to be picked. A level is 6 m under the new rules, so +3 is 18 m; it is the highest of the seven levels offered by default, so every player has it. `setTrackType` already does this for Tram, which starts at 0, and gives the next type its old level back (app/src/game/ui.ts): the tram's 0 becomes a value of the kind, 3 for a cable. A cable at +3 also passes over track at +1 and +2 with no ramp. Its stations stand at the cable's level, as for any track; no ramp down to them is added. A station costs $10M at every level (mine), as the cable costs the same at every level, so the default makes nothing dearer. Its ramps are short, since cables climb steeply: 27 m a level, which keeps a cabin at full speed, and 20 m at the shortest, at 16 km/h (mine, 12-27; it was 20 alone).
- **Crossing other track**: on another level, fine, as for any track. On the same level, refused, and with the ramp switch on the cable goes over by itself (`flat_spans` and `ramp_over`, as they are). Train track may cross train track flat and trains wait for each other; a cable can't, so `find_crossings` calls a same-level crossing with a cable in it Bad, one condition. That is instead of three places that let a cable pass through anything.
  Buildings and streets don't count, as for a viaduct.
- **Water**: `WATER_SPAN_MAX`, one 30 km number today (*seen*), becomes a column: 1 km for a cable. *(Dropped 12-28: the Hon Thom cable runs 7.9 km across the sea. Stage 4 takes the limit and the column out; the 30 km rule holds.)*
- **Branches only at stations, and later** (hers, 12-26: "i think branching should maybe be allowed but only at stations. and its kinda like not a core feature ofc / not super necessary"). Until stage 7, cable joins cable end to end only, two pieces at a point. Away from a station a branch is always refused.
- **One line on a cable** (mine): two lines would have to share a rope's cabins.

## The cabin

A row in the type table: 10 riders, 30 s stops, 60 s turning, US$0.1M, US$0.30 a km, a fleet of its own. A floor of 12 s between cabins comes from the row, since nothing else limits it.
Three places take a small vehicle for something else, whichever way cables are built: `crush()` counts one whole car at least (T-7595's `car_crush` cures it), the trip model takes anything under 0.75 of a car for a bus, and the renderer draws anything under a car as a bus.

## The look (hers, 12-26, two crude mockups)

`artifacts/trainworld/scratch/t7581/cable-mockup-1.png`, `cable-mockup-2.png` (the later one) and `cable-photo.png` (La Paz, the tower she means).

- **Cables**: two thin grey lines. **Station**: a white squircle over both, black rim. **Cabins**: small squircles in the line's colour, as trains are (hers, 12-26), one direction on each cable.
- **Tower** ("the towers can look kinda like little bar shapes? idk"): a grey bar across both cables at right angles to them, each cable slightly thicker where the bar meets it (hers, 12-26: "maybe not a block per say but like a slight thickening of the cables"), a small white pole in the middle. At a bend the bar halves the angle.
- **Riders**: grey filling stations and cabins, "like they do in normal train stations when waiting at platform". The figures are the ones platforms and trains already show (docs/ui-map.md "Platform crowds" and "How full").
  Both mockups fill from the bottom of the shape, like a cup. Today a platform fills from its middle outwards and a train from its back in its line's colour.
  A cabin's riders are the dark shade of its line's colour, as a train's are; a station's are grey.
- **To settle on a picture at stage 3, not before**: whether a station shows its two directions' riders as one fill.

## What comes with being track

The drawing tool, dragging bends, the station tool and its key 2, blueprint and Construct, move, delete, undo, price by km and ground, upkeep, saves, the line tool, the line panel, the diagram. Monorail shows the size of it: outside the tables the sim names it once.

## What decides whether this works

1. **Turning onto the other track at an end station.** The router, the line's saved path, the round trip's time and where a cabin is drawn all have to take an end where it arrives on one track and leaves on the other, and no crossover may be laid or offered (looked up 12-27: the router and a Terminal would, so both get a guard). **Tried first**: one cable, two stations, a cabin every 12 s, with the shared test in. If it fails, back here before anything else is built.
2. **The kind's number.** A saved piece has 3 bits for its kind (*seen*, encode.rs, decode.rs `fl >> 5 & 7`): 0 to 5 are taken, 6 and 7 are free, and three kinds want them (cable, rubber-tyred metro, maglev). **Changed 12-27 (notes/T-7883-plan.md): the cable takes the next free number, 6, and needs no new bit; whichever of cable, rubber-tyred metro and maglev lands third adds it.** The way to add it: bit 11 of the same number, with a level file. Bit 11 was single track's in body levels under 4 and since then must be 0, so the reader's
   check at bits 10 and 11 changes with it.
3. **7,200 departures a day each way.** The passes that work train by train skip a cable through the shared test. The boarding account doesn't, for any vehicle: measured in stage 1.

## Stages

| | What | Player sees |
|---|---|---|
| 1 (T-7883) | The kind, the cabin's row, `holds_track()`, the turn at an end station, crossing, level and water rules, the save bit; the trial above as its test; the departures measured | nothing |
| 2 (gone 12-28: towers are drawn in 3, the price is one number in 4, US$10M a km with its towers, and slow turns are dropped; notes/T-7883-draw-plan.md) | Was: towers: spacing, the price (US$7M a km, the same on any ground, and US$0.8M a tower, mine, for her to see), slow turns | nothing |
| 3 (next, notes/T-7883-draw-plan.md) | Drawing: the two tracks as two cables when zoomed in, towers, cabins, stations. **Cabins seen slowing down through a station, and going round from one cable to the other at the end stations** (hers, 12-26). Real ones creep through at 0.25 to 0.5 m/s and go round a big wheel. With 30 s in a station and a cabin every 12 s, two or three are inside at once, so they creep one behind another and never stand on the same spot: the drawn place follows from the arrival and departure times, which don't change. Towers keep their place on the ground at every zoom and fade out far away (hers, 12-26; the rule in notes/T-7941-plan.md) | nothing |
| 4 (notes/T-7883-bar-plan.md) | The Cable car icon in the bar over the map (hers, 12-26), starting at level +3 (hers, 12-27), a tower a click, key 2 snapping to towers, lists, icon, text; stage 1's stand-ins in the app tables get their real mode and words, and trainPicks.test.ts asks for the cabin again | on 8800 (no switch after T-7795) |
| 5 | The trip model: a cabin isn't a bus, no fans, no boarding cost (notes/T-7581-hills.md) | on 8800 |
| 6 | Docs and wiki | the wiki |
| 7, optional | Branching at a station: cables from several directions meet at one station, each with its own line, and riders change there (my reading of hers). Two rules stand in the way today: the ends at a point must line up, and a station takes two pieces at most (`StationJunction`) | on 8800, or after 0.6 |

Six stages without the optional one, against the ferry way's eight. Stage 1's plan is written once landing 4 (T-7928) is in: it rewrites the same tables and lists of lines.
