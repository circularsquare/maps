# T-6318 plan: tracks of different kinds side by side are one bundle

Design for the whole ask and the full plan of landing 1. Written 2026-12-14 against master 265dedc85, from the code only: nothing was built or run.
Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Landing 2 is notes/T-6318-plan-L2.md, landing 3 notes/T-6318-plan-L3.md.

Her words: lay high speed next to normal track, "have that recognized as one bundle and have stations on them be joined as one station" (the task); 12-14: "handle different
types of stations in one bundle? like tram and different length train stations"; and as new in 0.5: "high-speed/normal track next to each other as one bundle".

## What already works, and what stops the rest
| Case | Today, read from the code |
|---|---|
| High speed beside regular, 1 or 2 tracks, Snap beside on | One bundle. `lanes_around` compares families, and both are rail. One click can cover both. Two clicks level with each other make one station while it is a blueprint |
| Different lengths on separately drawn tracks | Work. Every stop node keeps its own length, and a second click uses the bar's |
| 3 or more tracks drawn beside track | Not put in the bundle (`route_op_plain` returns early). They count as side by side by distance alone, so they drop out where they jog around a station |
| Tram beside train | Never one bundle: `lanes_around_in` skips another family, and `besideAt` in the page won't snap. The blue Snap beside band is drawn around both kinds anyway. An island next to the other kind is refused, "no room to spread" |
| Different lengths on tracks drawn as one piece | Not possible: the second click takes the station's length (`anchor_joined`). Landing 2 |
| Joining a station that is already built | Two stations with one name, shown as one complex. Landing 3 |

T-6362 and T-6497 are about track **along** a platform (built and planned; street tram and tram). This is about track **across** from it. They share no function.

## Which model: a station whose tracks each have their own kind and length
It is what is stored now. A `Station` is a list of stop nodes. Each stop node stands on one piece, with its own length, and its kind is its piece's (`node_kind`). Join to
station already makes stations of trams and trains. "One platform over mixed tracks" would need one length and one kind for two tracks that can't share them
(train platforms are 60 to 400 m, tram stops 20 to 80 m), so it would store the kind twice.

**Invariant: whether tracks are side by side depends only on where they lie. Kind and length belong to each track's own platform, and no code asks two neighbors to match.**
Busways stay out: no station goes on them. Nothing new is stored and the save doesn't change.
**Why nothing simpler works:** opening the page's snap alone gives a tram line 12 m from the train line whose stations still refuse each other.

## Landing 1: changes
**Step 0, on master's code (10 min).** Write the high speed test below first. If it fails, stop and report: the first table row is wrong. Also print the speed the high speed
track's curve is laid for beside regular track and beside high speed track (`Push::v`, the two pieces 4 m apart). A lower figure beside regular is a finding to report, not to fix here.

1. **net/spread.rs `lanes_around_in`**: the family test becomes "neither is a busway". All the readers below follow.
2. **net/spread.rs `for_each_group`, `expand_cluster`**: tracks are tested as side by side over the longest platform in the set, not over whichever platform comes first. Today a
   40 m stop beside a 200 m one, on tracks that part in between, gives two overlapping groups: the train tracks are in both and would be pushed twice. Reachable on
   master with two train lengths, but mixed kinds make it common.
3. **wasm/across.rs `lanes_at`**: cut to the unbroken run of the clicked track's family. A click lays platforms for one kind, the kind the bar shows, at that kind's length.
   Without this a 2 track pick near the edge would cover one train and one tram track. The spread and the level snap (`beside_level`) still see every track.
4. **wasm/route.rs `route_op_plain`**: the early return for more than 2 tracks goes, so any count drawn beside track shares its bundle.
5. **wasm/layout.rs `layout_of`**: reads the stop nodes and tracks of the station's own family, or Copy layout on a tram stop would count the train platforms.
6. **app/src/map/trackSnap.ts `besideAt`**: skips busways instead of the other family.
7. **app/src/map/trackPick.ts `pairedIn`** (read by blueprintPick.ts and TrackInspector.tsx): pieces picked together read as 4 tracks only when both are doubles of the same kind. Change 4 puts wider pieces in bundles too.
8. **Docs.** track-rules.md, Stations, two rows (use the next free numbers; R89 is T-6522's): "Tracks side by side at a station are one bundle whatever their kinds, busways aside." and
   "A station click covers only tracks of the clicked track's kind, train or tram." R87's Check column if test names change. track-and-service.md "Across pieces" ("of the same kind") and "Routes beside
   track". DECISIONS.md Stations: one entry. Changelog below.

## Readers (from a search)
```
lanes_around      wasm/across.rs:122 (owner of the click)  wasm/stations.rs:1207 beside_level  wasm/demand.rs:122 (a shared island is no walk)
                  wasm/layout.rs:52  wasm/wedge.rs:472 570 687 832 (skip pieces already side by side)  net/spread.rs:418 spread_covers_member  :1887 legacy_cluster_around_spans
lanes_around_in   net/spread.rs:259 :726 expand_cluster :780 lane_shifts   (owner of "side by side": this function)
lanes_at          wasm/across.rs:291 resolve_edge_pick, the only caller
same_bundle       net/corridor.rs:338 lane_gap_max   net/spread.rs:1094
across / beside   wasm/stroke.rs:433 456  wasm/platpic.rs:355 level_set  :109  wasm/stations.rs:502  wasm/crossings.rs:776 doubled
family, left as is  perdir.rs:108 110 (stand-in stations)  capacity.rs:857 1132  net/corridor.rs:140  wasm/wedge.rs:254 483 578 (landing 3)  wasm/route.rs  wasm/crossovers.rs:838
besideAt          app/src/map/trackSnap.ts:642 besideFor -> tools.ts:532  trackDraw.ts:52 118
```
Lines need nothing: a stop is a stop node, so a train line uses the train nodes and a tram line the tram nodes, as in a joined station today (R26, R44).

## Tests
Scenes: `parallel_tracks` (wasm/wedge_tests.rs) with a kind per track, and `route` and `place` (wasm/spread_tests.rs).
- **High speed beside regular:** drawn with `set_route_beside`, 2 and 4 tracks. One bundle id. Side platforms over tracks of both: one station. Two level clicks, 200 m and 120 m: one station, each length kept, saved and loaded the same.
- **Tram beside train:** the same, with a 40 m stop level with a 200 m station: one station. The tram stop is `tram_stop`, the train one isn't. A train line and a tram line each run and stop there.
  A train platform and a tram platform facing each other share one 6 m strip.
- **The click stays in its kind:** Side platforms, 2 tracks, pointer on the last train track beside the tram: both platforms on train track. The ghost's rows say the same (R36).
- **Parting tracks:** 40 m and 200 m platforms level, tracks parting 60 m out: no track is in the station's stored spread twice. Again with 60 m and 200 m on rail; that one should fail on master.
- **Busway beside a station:** an island is still refused.
- **Expected to change:** the tram cases in `t5088_spread_refused_against_unjoined_or_other_family_neighbour` (part 2), `t6447_a_spread_never_runs_into_wide_spaced_track`, `t5089_spread_near_loose_end_...` (part 4)
  and `t5127_dead_end_double_track_island_station_spreads_tracks` (part 4) use tram as "a neighbor that can't move". Use a busway there, and assert the tram is now pushed.
- **Stop rule:** any other failing test. Stop and report it.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`, then after `agent_cargo.py wasm`
  one game run: draw tram beside a double with Snap beside on, a station on each. One screenshot of ghost and result, since the two boxes take different tram and train looks.

## What the player will see
With Snap beside track on, tram track snaps next to train track and the reverse, and any track count joins the bundle. A tram stop clicked level with a planned train station joins it as one station. Each side keeps its own
length, and trams and trains can share an island, where riders change with no walk. A train station beside tram track is no longer refused for room: the tracks beside it move over, and the station pays for that track, as between
two train lines today. High speed beside regular track works as now, plus 3 or more tracks. Stations already placed don't change until edited.
Changelog (track): "Tram and train track side by side count as one bundle, and level stations on them join as one station". Changelog (track): "Drawing 3 or more tracks beside track puts them in one bundle". No new game text.

## Not asked for
- **Holds landing 1.** Ask Anita: when you put a train platform next to a tram line, may it push the tram track a few meters aside, and a tram stop push train track? Two train lines already do this to each other. Today train next
  to tram is refused with "no room". I'd say yes: without it they can sit next to each other but hardly ever have platforms between them.
- Idea, not built: one click that lays train and tram platforms together, each at its own length. Two clicks do it after this landing.
- Idea, not built: Snap beside track on by default. It's off in a new browser, so many players may never find side by side drawing.

## Edit time and derived state
- **Edit time ok.** The same box search around the click; more pieces pass it only where tram runs beside train. No whole-world scan, no skipped cache. The longest length is one pass over the station's own platforms.
- **Derived state: none.** Stored spreads stay as they are until the station is edited.

## Risks
- **The biggest: spreads in places that never had them.** A train station edited beside existing tram track now moves that track, and street tram is tightly curved, so some refusals turn into odd short curves. The NYC and boblovespi figure diff at landing shows any line that moved.
- A joined station can't take Add passing tracks (`passing_windows` skips stations of several stop nodes). True for two train lines now; after this also for a tram stop joined to a train station. Landing 3 lifts it.

## Overlap and order
After **T-6501** and **T-6534**: both edit net/spread.rs and wasm/spread_tests.rs. Before or after **T-6497** (only the rules page is shared) and **T-6522**. **T-6492** edits the platform walk, no shared function.

## Deletes
- the family comparison in `lanes_around_in`, the `tracks > 2` arm in `route_op_plain`, the tram filter in `besideAt`.

## Production files
Plus wasm/spread_tests.rs, wasm/station_join_tests.rs, wasm/wedge_tests.rs, wasm/beside_tests.rs.
```
trainworld/sim/src/track/net/spread.rs#lanes_around_in#for_each_group#expand_cluster
trainworld/sim/src/track/wasm/across.rs#lanes_at
trainworld/sim/src/track/wasm/route.rs#route_op_plain
trainworld/sim/src/track/wasm/layout.rs#layout_of
trainworld/app/src/map/trackSnap.ts#besideAt
trainworld/app/src/map/trackPick.ts#pairedIn
trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md, trainworld/changelog/next.json
```

## Estimate
About 80 minutes, Gemini Neon: code 20 (about 50 lines), tests 40, gates and game run 20. My judgement; the launch records I searched gave no clean Neon minutes for T-6316 or T-6362.

VERDICT: simplest
