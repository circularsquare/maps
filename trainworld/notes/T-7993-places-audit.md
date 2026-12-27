# T-7993: waypoints as places in the line's order, and a line as one circle: what the code does today

Read-only audit, 2026-12-27. Nothing was built, run or solved. T-7977 (bd0f8786b) landed while I read; line numbers in the files it touched were looked up again on c0a9eeeb7, except `add_exact_stop_after_in`, `plan_click` internals and `stop_places.rs`, which can be a few lines off. Paths are under `sim/src/track/` unless they start with `app/`. **Guess** marks what was inferred and not read. Line counts are production lines, by reading or by a regex count (about 10% either way).

## 0. Short answers

1. The route search already takes one ordered list of stops and waypoints. What is hard is storing and editing: a waypoint is kept beside the runs with a hop number and a pair of stop names, so it is found again after every change. Roughly 900 lines are there for that or are written twice (section 1).
2. A stored list of places would not touch most of the "890 lines in 70 files". Timetable, demand and drawing already read a derived station list. About 40 lines in 13 station-only files read the stored runs directly (section 2).
3. A run's list can't start or end with a waypoint. The round trip can already hold one past the last station, as the first thing on the way back, and the service code handles trains that run on and turn there (sections 3, 6).
4. "Take a place out, leave the rest in order, the old trip still works": true for a waypoint. For a stop it is false when trains reversed at that stop's platform and nothing else lets them turn there (section 4). Normal lines aren't left in order at all (R77).
5. One circle per line fits open lines and one-way loops. A loop run both ways is two circles. Ends can't be only worked out: the route search needs them before there is a route (section 7).

## 1. Where a waypoint is handled differently

NEEDED: follows from trains not stopping, no platform, or being a spot on a track. HISTORY: follows from being stored beside the runs, or from code written twice.

### Model and finding the hop again
| Code | Lines | A player notices | Kind |
|---|---|---|---|
| `Via` (vias.rs:20-33) | 14 | nothing | piece, track and metre NEEDED; `hop`, `hop_idx`, `run` HISTORY |
| `hop_vias`, `fwd_span` (vias.rs:57-76, 152-205) | 75 | a waypoint can land in another hop after a stop edit | HISTORY |
| `place_vias`, `service_table`, `own_hop`, `via_row`, `via_gap` (vias.rs:209-265) | 55 | nothing | HISTORY |
| `own_vias`, `via_in_run`, `rows_at`, `vias_to_passing_run` (vias.rs:268-285, 326-370, 393-456) | 125 | nothing, load only | HISTORY; old saves still need some conversion |
| `set_via_runs` (vias.rs:288-317) | 30 | a one-way waypoint moves to the other run after a reorder | the rule is NEEDED (R52), this way of doing it HISTORY |
| `via_live`, `via_two_way`, `via_hits`, `path_hits_vias_in_hop` (vias.rs:80-120) | 40 | nothing | NEEDED |
| `MAX_HOP_VIAS = 4` (vias.rs:14), `ViaFull` | 10 | a fifth waypoint in a hop is refused; stops have no limit | HISTORY |
| `recut` (ring.rs:207-246), held count in `add_exact_stop_after_in` (wasm/platforms.rs:537-542) | 45 | on exact lines a waypoint keeps its place in trip order | HISTORY, and its result is what the owner asks for |

### Edits
| Edit | Code | Lines | A player notices | Kind |
|---|---|---|---|---|
| Add by a free click | wasm/vias.rs `put_line_via` 43, `try_via` 113, `via_slot` 259, `via_places` 303, `with_via` 328, `price_vias` 348-475 | 330 | priced apart from stops (`price_slots`, wasm/slot_price.rs:193), so a different place can win; none on a line under 2 stops (vias.rs:49) | HISTORY, except the check that a spot fits a run's track |
| Add after a row | `asked_hop` 182, `run_hop_cands` 203, `split_via_hop` (wasm/platforms.rs:584) | 60 | nothing | HISTORY |
| Take off | `drop_line_via` (wasm/vias.rs:137) | 15 | nothing, never refused | HISTORY |
| Drag | `move_line_via` (39) and the app | 4 | stops can't be dragged | NEEDED |
| Take off a stop beside it | normal line: found again (ring.rs:249); exact open line: `recut` | above | normal lines put it **before** the new end, exact lines **after** it | HISTORY; the two disagree |
| Equal neighbours merge | `without` (ring.rs:160-187), `drop_stops_where` (runs.rs:578) | 5 | A, waypoint, A becomes one A | HISTORY |
| Reorder | `quickest_runs` (order_table.rs:460): only its last price knows waypoints | 0 | an order that is slow through the waypoint can win | HISTORY |
| One-way station's run | `autofill_in` searches without waypoints (runs.rs:828) | 0 | may pick the run the waypoint makes worse | HISTORY |
| Exact on or off | `set_line_exact` (lines.rs:137) | 5 | nothing | HISTORY |
| Loop to one way | lines.rs:881-912 | 15 | waypoints that only fit the way back come off (T-7956) | NEEDED |
| Balloon grown by a stop | wasm/platforms.rs:1577 renames `hop.0` | 3 | nothing | HISTORY |
| Turn a line round | no code of its own; the mirror branch in `hop_vias` (180-187) | above | nothing | HISTORY |
| Undo | shared line record | 0 | nothing | same as stops |
| Copy, paste | copy.rs:194, 371-372 | 5 | left out where its track isn't copied | spot NEEDED, hop HISTORY |
| Track split or joined | world/remap.rs:318-332, 378, 399 | 20 | nothing | NEEDED |
| Track deleted | `gone_ops` (world/reroute.rs:429), `LostVias` (world/impact.rs:619), removal rows (links.rs:741-874) | 40 | the waypoint goes; a stop stays and the line shows broken (E5) | NEEDED |
| Running side switched | `rekeyed_via` (vias.rs:373), world/load.rs:1115-1124 | 25 | nothing | NEEDED |
| Station merged or deleted | none found: `Via.hop` names stations, so `hop_vias` finds it again | 0 | could change hop (**guess**) | HISTORY |

### Offers, hover, saves
| Code | Lines | A player notices | Kind |
|---|---|---|---|
| Offers `Via` and `Detour` with two copies of finding the spot again (wasm/crossovers.rs:1010-1028, 1170-1237); `past_splits` (net/cycle.rs:387) is a third | 80 | nothing seen | HISTORY |
| The `Line` offer (crossovers.rs:1156-1168) works from a copy taken before the crossover cut the track, and moves no waypoint | 0 | **guess**: accepting a stop's crossover offer can put a waypoint in the wrong spot | HISTORY |
| `via_path` (wasm/vias.rs:20) always sends -1,-1 for "will trains newly reverse" | 5 | no such note over a waypoint | HISTORY |
| No shorter-way offer on a hop with a waypoint: `active_hops` (net/detour.rs:51-71) | 20 | nothing | NEEDED |
| Saves: `LRW1` out, `LRW2` back, by line row (save/blocks/mid.rs:613-649); stops in `LRS1` (late.rs:242-300) | 40 | nothing | HISTORY |

### App
| Code | Lines | A player notices | Kind |
|---|---|---|---|
| Dots, drag, long press (app/src/map/stopMarkers.ts:987-1041, 1109-1130, 1577-1683) | 170 | a dot that can be dragged | NEEDED |
| Hover (stopMarkers.ts:1201-1205, 1366-1398) | 30 | with a row's button armed, words but no route (1370) | HISTORY |
| lineTool.ts `addVia`, `dropVia`, `moveVia`, `viaRefused` (178-259) | 85 | a refusal comes after the click; a stop often says it before | HISTORY |
| `rowPosition` (lineTool.ts:159-174): a waypoint row is matched on five fields | 16 | the click fails if an earlier queued edit moved it | HISTORY |
| `lineGuess` (lineToolAhead.ts) has no waypoint case | 0 | the line isn't redrawn at the click | HISTORY |
| `WaypointRow`, `waypointRows` (ExactStops.tsx:67-112), `afterStop` (LineInspector.tsx:843-847) | 45 | a row without number or platform | look NEEDED, slotting by run and gap HISTORY |
| `lineVia`, `dropVia`, `moveVia` (protocolEdits.ts, clockEdits.ts:511-520), refusal text, sound | 40 | nothing | HISTORY |

A normal line's panel has no waypoint row after the last station (LineInspector.tsx:846 needs `i + 1 < nStops`). An exact line's does: the shared end's "add after" is already hop 0 of the way back (exactRows.ts, the merged terminus).

### The old study's table (one-stop-model-plan.md) on master
| Row | Now |
|---|---|
| Commit; loop to one way refused; hover shows no route | gone, but for a row's armed button |
| Which hop | partly: `rehop_vias`, `vias_now` gone; `hop_vias`, `fwd_span`, `set_via_runs`, `via_in_run`, `rows_at` left; T-7782 added `place_vias`, `own_hop`, `via_row`, `via_gap`, `own_vias` |
| Why it won't go in | partly: "breaks the line" is known on hover, refusals aren't |
| Pick and price; offers; add after a row; one-way station's run; track edits; save blocks; route at the click; newly reverse; send the edit; rows; protocol | left |
| Undo | was already shared |

## 2. Who reads the list of stops

**Stored**: `LineData.runs`, `line_runs`, `RunStop`. **Derived, stations only**: `LineData.stops` / `line_stops` (written by `sync_stops`, runs.rs:1484) and `RoutedBack.stops` (`sync_back`, 1553).

| Group | Stored runs, directly | Through an accessor | Derived list |
|---|---|---|---|
| (a) model and search | 84 lines, 7 files | 46 | 38 |
| (a) edits in `wasm/` | 214, 16 | 51 | 109 |
| Save and load | 43, 4 | 10 | 39 |
| Track edits (impact, remap) | 25, 2 | 1 | 17 |
| (b) stations only: timetable, demand, platforms, drawing | **39, 13** | 42, 10 | 78, 26 |

- (b) files reading stored runs: perdir.rs 13, passing.rs 4, net/paths.rs 3, service/build.rs 3 (505, 570), wasm/copy.rs 3; invariants.rs, net.rs, platgoal.rs (205, 219), net/validate.rs (579), wasm/polylines.rs (375, 1261) 2 each; net/derive.rs, net/service.rs and wasm/links.rs (1477) 1 each.
- Its accessors, about 10: `line_run_stops` (cycle.rs:1748), `run_stop_nodes` (72), `line_stands` (perdir.rs:348), `run_nodes`, `run_nodes_opt`, `service_rows`, `return_rows` (runs.rs:1158-1600), `back_run` (perdir.rs:770), `line_rules`, `ones_of`.
- **The 890 lines**: every line naming any of these is 868 in 71 files, so the count holds, but it mixes in the derived list and the accessors. With a derived stations-only list, (b) changes in about 40 lines plus the accessors. The work is in (a), about 300 lines in 22 files; about 120 lines there and in load write to a run.
- If `runs` stays the name of the derived stations-only list and places get a new stored list, (b) changes nothing and the writers change.

**Indexes shared with other arrays**
| Index | Where | With places stored |
|---|---|---|
| Per-stop arrays of a run (`stop_idx`, `stop_s`, `turn`, `jump`, `pass`, `away`, `stop_holds`, `arr`, `dep`, `only`) | service.rs:60-116 | safe, built from the derived list's rows (service/build.rs:72) |
| `span_slot`, `stop_index`, `back_slots` for demand and boardings | service.rs:373-400 | safe, same reason |
| `Visits.at` against `service_rows` ranges | runs.rs:270-301, 1158 | both must index the stations-only list |
| `(run, index)` sent to the app and back: `line_visits` (lines.rs:178), `line_platform_visits` (platforms.rs:348), `dropExactStop`, `addExactStopAfter` | exactRows.ts, lineTool.ts | **shifts** to a place index |
| `Via.hop_idx`; `LRW1`, `LRW2` rows | vias.rs; mid.rs:613-649 | go away; converted on load |
| `LRS1`, stops in run order | late.rs:242-300 | **new block or flag, and a save level**. All six flag bits are used and higher ones are refused |
| `LineData.only` | keyed by station | safe |
| `runs[r].first()`, `.last()`, `.len() >= 2`, `exact_closed`, `share_ends` | cycle.rs:162, 187, 190; runs.rs:334, 383-420, 1371; ring.rs:30-97 | **the risky ones**: they mean "first or last station" and would meet a waypoint silently |

## 3. The route search

**Can a waypoint be the first or last place of a run? No.** What stops it:
- `append_layers` (net/cycle.rs:477-484) emits a hop's waypoints only before a stop.
- `CycleInput::of` wants 2 stops a run (162, 187) and shared end stations (190).
- `Trip::new` (net/aims.rs:208) wants the last layer to be the first stop. `k0`, `stretch_lends` and `end` (cycle.rs:1248) take a run's last layer as a stop.
- `hop_vias` returns nothing under 2 stops (vias.rs:154). `serve_walk` (runs.rs:276-301) looks for a waypoint only on the way to a next stop, and the last stop must be the path's end.
- `check_run` wants the path to start and end at the end stations (net/validate.rs:638).
- `Ring` holds stops only; waypoints are tied to a gap after a stop.

**Can the trip pass a waypoint beyond the last station? Yes, today.** Both runs go into one list of layers, so C, waypoint, B is a waypoint in hop 0 of the way back. Trains stand their turnaround at C, run on, pass it, turn, and come back through C. That turn is the end's own and costs no second turnaround (net/validate.rs:90-126, `own_turns` 949, R28). On a normal line they stand at C again if their track has a platform there (`own_platform_again` 899). So a list ending in a waypoint can be handed to today's search as "the run ends at the last station, the rest opens the next run". Same before the first station (run 0, hop 0).

**Where trains may turn back** (cycle.rs:1247-1273; validate.rs:745-797):
- At a stop's platform, any turn the track allows there.
- At any track end, station or not, without stopping (`turn_end` 750).
- In a shunt past a switch on two-way track, not ending at one of the run's own stops (shunt.rs:354), or by a stub turn.
- At a platform they pass without stopping, **only** beside a run end that can't turn trains itself (`turnless` 777) and lends its turn.
- Not at just any crossover between stations. New crossovers the search proposes can be partway where that is allowed.

## 4. The claim: take a place out, leave the rest in order, and the old trip still works

| What comes out | True? | What breaks it |
|---|---|---|
| A waypoint | Yes | nothing found; the search only gets looser |
| A stop the trains ran straight through (middle stop, one-way line, circle) | Yes, but for the smaller breaks below | |
| A stop the trains reversed at, middle or end | **No** | a turn at a platform needs a stop there. It holds if the stop is a track end, or a shunt or a lent turn does it |
| An end stop with a waypoint before it | same as the row above | the waypoint isn't the problem, the turn is |

Smaller breaks:
- **No repeats after a waypoint** (cycle.rs:1302-1326): within a hop, once a waypoint is passed, no stretch may be run twice the same way. Taking a stop out joins two hops, so a trip that ran a stretch once on each side of it is refused.
- **Circles** allow no turning on the stretches beside stop 0 (cycle.rs:1260); taking out its neighbour widens them. Under 3 entries a loop stops being one (runs.rs:334).
- **Shunt length** comes from the shortest platform of all stops (shunt.rs:96), so taking that one out lengthens every shunt.
- **Equal neighbours merge**, waypoint between them or not (ring.rs:160, runs.rs:578).
- **The new end must be in both runs** (cycle.rs:190), so a one-way stop can't just become it.
- **The search can give up where a trip exists**, at 3.6 million labels, and isn't exact through waypoints (comment at cycle.rs:1463).
- **Normal lines** are refilled (`autofill_in`) and reordered (`quickest_runs`).

"The search can't fail" would need either a turn allowed at the platform of a stop just taken off, or the old trip kept as the answer while it passes everything left. The second is a check of a known path, not a search.

## 5. Boston line 94

The line runs 5069 - 7651 - 7650 - 7546 - ... - 7392 (T-7993-diagnosis.md:6). **5069 is the first stop.** The waypoint (piece 7193) is on the way back (run 1), between 7651 and 5069. Another (piece 7095) is on the way out and isn't the cause.

Left as the last place: ... 7650, 7651 (stop), waypoint, turn, back through 7651, 7650 ... In today's terms it moves to run 0, hop 7651 - 7650. The old trip turned at 5069. If 5069 is a track end, the old trip stays legal without stopping there. If it is a through station, trains need a shunt or a lent turn.

**Can't be told without loading the save**: whether 5069 is a track end, whether 7651 is `turnless`, how long that search takes, whether the line is exact, and whether piece 7193 may be passed outward (one-way track).

What happens instead: the waypoint goes before the new end, so trains must pass it on the way in to 7651. The search hit its limit, so "no route" isn't proved.

## 6. Service code that expects a station at each end of a run

If a run's **path** ended at a waypoint, these break:
| Code | What goes wrong |
|---|---|
| `check_run` (net/validate.rs:638), `match_rows` (perdir.rs, first and last row fixed to the path's ends) | the route is refused |
| `LineSvc.ends`, `end_turn` (service/build.rs:570-590, net/turn_end.rs:414) | take the path's last node as the station: no platform, no terminal |
| `runs_on`, `carries_on`, `close_stand` (service.rs:636-651), layover split `line_split`, `line_end_k` | the turnaround and waits are stood at the waypoint |
| `stop_s.last()` as the end: `build_nodes` (capacity.rs:510), `leave_at`, `reach_at` (935-948); `untimed` (service.rs:704) wants trains to start at the first stop | holds and times are cut off at the last station; the rest of the way has no time |
| `round_trip_of`, `trip_len`, `fleet` (service.rs:521, 716-733) | short by that part (**guess**, follows from the row above) |
| `end_room`, `other_lines_on_end` (spacing.rs:207-232), `end_places` (service.rs:681) | room to wait counted where there is no platform |
| `end_short` (service/build.rs, R94) | the train is pulled back from the wrong place |
| End walks (wasm/runrows.rs:250-264) | start from the path's last node |
| `spine_stretches` (wasm/polylines.rs) | still draws: the extra part counts as the last stretch |
| `one_way_end` (platforms.rs:922), `end_platform_set`, `end_pin` (runs.rs:383-400) | ask about a run's last stop |
| App labels and line ends from `stops[0]` and the last stop (about 25 files) | nothing, they read the station list |

If the path is **cut at the last station** with the waypoint opening the next run, as today, none of these change (`Run.ends` with `own`, `end_back`, R28). Buses have the other shape already: `build_bus` runs a route from an end that is no stop (`lead`, service/build.rs:620-650).

## 7. One circle of places per line, with the ends worked out

### What fits and what doesn't
| Line | On one circle? |
|---|---|
| Open exact line | Already so while edited (ring.rs:30, `cut` 67, `recut` 207, `cut_at_turns`) |
| Open normal line | The stops fit. The player doesn't edit them, though: the player edits an order of stations, and `autofill_in` works out both ways from it |
| One-way loop | Yes: run 0 is the circle, run 1 is empty |
| Loop both ways, circle or balloon | **No, two circles.** Trains stay in their own lap (`after`, service.rs:633), the laps can stop at different stations, and T-7864's plan says "two rings" too |
| Loop with an empty run 1 set to both ways | A gap to fill, not a shape: read as run 0 reversed (cycle.rs:76-84), filled by `return_lap` on load and in edits (load.rs:230, lines.rs:896) |
| Balloon | Its one turn is at the first stop, kept as a stored kind (`loop_kind`), and its first and closing stop are one stop (`share_ends`) |

A waypoint then needs no run on an open line or a one-way loop. On a loop both ways it still has to say which circle.

### Who reads run 0 as out and run 1 as back
A regex for tests on run 0 or 1 finds about 490 lines in 71 sim files and about 240 in the app (both on the high side: they catch `[0]` and `[1]` on any runs).

| Group | Lines | With a circle |
|---|---|---|
| Service, timing, spacing, capacity, boarding, drawing, demand | 155 in 24 files | **unchanged behind a cut**. They read `LineSvc.runs`, which `rail_line` builds in one place (service/build.rs:487) |
| perdir, paths, validate, polylines | 25 | unchanged behind the accessors of section 2 |
| Route search (net/cycle.rs, net/aims.rs) | 60 | **real change, or keep giving it two runs** (below) |
| runs.rs | 79 | mixed, below |
| Edits (platforms.rs 40, lines.rs 30, wasm/vias.rs 11, others 40) | 120 | real change; many go |
| Load and save | 18 | can keep writing the cut as `LRS1`; places need a new block anyway |
| App | 240 | mostly unchanged: per-direction figures and charts read the cut. The edits that send `(run, index)` change (ExactStops.tsx, exactRows.ts, lineTool.ts) |

### Normal-line edits, one by one
| Function | Size | On a circle |
|---|---|---|
| `share_ends` (runs.rs:1371), 8 callers | 58 | open-line part goes: an end is one place. Balloon part and old saves stay |
| `end_twin` 524, `pin_with_twin` and `move_visit` (platforms.rs:608-640), `departing`, `end_pin`, `end_platform_set` (373-400) | 100 | go for open lines; loops keep a closing copy unless that goes too |
| `remove_at` 547, 3 callers | 29 | goes (`Ring::without` does it) |
| `drop_stops_where` 578, 2 callers | 50 | becomes a filter on the circle |
| `keep_cut_run`, `end_line_at` (lines.rs:219, 1635) | 60 | needs change: "drop all past this stop" is one stretch of the circle |
| `autofill_in` 733-980, 11 callers | 250 | **stays, output changes**: station order in, both ways out |
| `quickest_runs`, `HopTable` (order_table.rs, R77), 1 caller | 825 | stays: it orders stations, not places. It returns runs through `autofill_in` |
| `slot_cands`, `one_way_slot`, `one_way_variants` | 60 | need change |
| `sync_stops`, `listed`, `service_rows`, `return_rows`, `asymmetric` | 200 | stay: the station list is still derived. Row order starts at a cut |
| `serve_unserved`, `has_unserved`, `resplit`, `return_lap`, `lap_stops` | 170 | stay (old saves, loops, track edits) |
| Waypoint hop code (section 1) | 200 | goes |

`order_stops` in the question isn't in the code; nothing has that name on master. So a circle deletes about 200 lines of open-line pairing plus about 200 of waypoint hops. It does not delete the fill or the reorder.

### What a normal line has that a circle must still say
- **Stand-ins** (`RunStop.serves` differs from `node`): a field on the place, so it fits. `Ring` already carries it.
- **One-way stations**: one place on the circle, not two. Whether the player or the track made it so must stay stored (`one`), because the fill works the track's own splits out again each time (runs.rs:788-792).
- **The fill of the way back**: still a function of the station order. A normal line keeps an order that the circle is built from. That order can be read back off the circle (`listed`), as `stops` is now.
- **Lines whose two ways share no order** (`simple_asymmetric` 1346): fit a circle well, and today need special care.

### The ends can't be only read off the route
- **The search needs them first.** It charges each end a turnaround whether trains reverse there or not (R100, cycle.rs:1248-1249), a reversal at any other stop costs one more, and only a run end can lend its turn. So the ends change the price, and the price picks the route.
- Exact lines already live with this: search with the ends as they are, store the route, then move the ends (`apply_runs`, ring.rs:442). There is no second search after the move.
- `cut_at_turns` leaves the ends alone with fewer than two turns, for example an open line wholly on separate one-way tracks. So **a cut has to be kept somewhere**, at least as a last known one.
- **Data stored per direction** hangs on the cut: `only`, the daily timetable's departures (`deps[2]`), moved trains (`Move.run`), `line_split`, `line_end_k`. `recut` carries `only`. The timetable and moved trains are swapped only when the station list is exactly reversed (world/ops.rs:785-816). I found nothing that carries them when the ends move elsewhere, so an exact line's ends moving may already shift a daily timetable (**guess**, worth a look).

### A normal line whose route is broken
- Today it keeps its runs: `unrouted` (platforms.rs:663) empties both paths and keeps the stops, so the ends are the first and last stop of the stored order. A new stop goes where the straight-line length is least (`nearest_runs`, platforms.rs:990). An exact line on a tie takes the ends farthest apart, then the ends as they were. `end_at_turns` does nothing without a path (ring.rs:390).
- On a circle there are no turns to read, so it needs the last known cut or a rule. A normal line's circle shows its own ends: the two stations listed once with the same station on both sides. That fails beside a one-way station or on a line whose two ways differ. (My inference; no code does this.)

## 8. Where notes and code disagree
- `docs/track-rules.md:28` says a hop is between two neighbouring stops **or waypoints**. In the code a hop is between stops, with the waypoints inside.
- The diagnosis says the waypoint moved to the hop 7546 - 7650. By `hop_vias` (vias.rs:189-198) taking 5069 off puts it in 7650 - 7651. Either the order changed first (`quickest_runs`, `autofill_in`) or the note describes the state after 7651 went too. Not settled by reading.
- one-stop-model-plan.md says hovering a waypoint shows no route. It does now.
- Its reason for not storing waypoints as entries ("each reader would have to skip waypoints") holds for about 40 lines plus 10 accessors on the station side, not 890.
- docs/track-and-service.md says other stop edits fall back to "an adjacent stop or nearest hop". True of normal lines only; exact open lines carry a waypoint in trip order (`recut`).

Benchmark runs: 0. Game checks: 0 minutes.
