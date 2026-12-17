# T-6318 plan: tram and train track side by side are one bundle

**Call made mid-build, 12-17 15:37 (orchestrator, answering t6318's question 1):** Orchestrator answer: (A), the setup change. Keep the symmetric whole check for all callers (plan change 1). In t6315_bay_ghost_and_placement_choose_the_end_before_a_station_beside_it, move the bay's end so a 200 m platform at 2000 fits on it (your 2101, adjusting the expected distance/x to match) and keep the line 107 assert: the test still checks that the end before a station beside it is chosen. Don't drop the assert. Say in your report which numbers changed and why. Question: "t6315_bay_ghost_and_placement_choose_the_end_before_a_station_beside_it (reach_tests.rs:107) failed on assert!(a.beside_level(bay, 2000.0, 200).is_some()). Setup: bay runs 0..2060 beside main 0..4000 with a 200m station at 2000; test calls beside_level(bay, 2000, 200). With plan change 1 (symmetric whole check on e in lanes_around_in), corridor_span(bay, 2000, 100).whole is false because bay ends 60m past 2000, so beside_level returns None. Options: (A) keep symmetric whole check in lanes_around_in and adjust t6315 setup (bay ending at 2101 so distance=101 < 103 still triggers bare_end_at whil"

**Call made mid-build, 12-17 15:47 (orchestrator, to t6318):** Orchestrator: you've run the full test suite 3 times without a pass. Stop rerunning it. Report now: each failing test (full path), what it expected and got, your read of the cause, and whether it's your change or the test; end with Fate: left. A diagnosis on another model comes next.

**Call made mid-build, 12-17 15:56 (orchestrator, to t6318):** Orchestrator, after an Opus diagnosis (notes/T-6318-diagnosis.md in your tree): my earlier answer was wrong, take option (B) instead. In lanes_around_in apply the corridor_span(e, s, half).1 whole check only when keep_own is set (spreads, expand_cluster, lane_shifts); the busway test stays for every caller, and beside_level, lanes_at, the wedge reads and the rest read as on master. Revert reach_tests.rs's t6315 test to master (bay end 2060, distance 60.0, mid 1957) and drop the two t6315 entries from notes/T-6318.md. Then run the full suite once, the WASM build, one game run with a screenshot, and gates.mjs --change feature, and report. Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

**Call made mid-build, 12-17 16:23 (orchestrator, to t6318):** review findings: artifacts/trainworld/claude/t6318-review.md (Opus, VERDICT: FIX, 3 findings, no plan change); fix them, run your full tests and report. Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

Landing 1 only. Refreshed 2026-12-17 against master 306864059, from the code only (first written 12-14 against 265dedc85;
check notes/T-6318-check.md). Landings 2 and 3 are now T-6873 (notes/T-6318-plan-L2.md) and T-6874 (-L3.md).
Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

Her words: 12-17 "tram beside train: wait why dont we allow snap beside for this? i feel like theres no reason for that
from a gameplay perspective why we'd want to refuse this", then "ok lets do 6318". 12-14, asked whether a train platform
may push tram track aside and a tram stop push train track: "uh... yeah. if this is what is needed to make it consistent"
(ask a-2026-12-14-63). Her 12-17 go overrides the 12-16 hold on new track features (DECISIONS.md Track) for this task.

**Goals.** Nothing here makes a goal less true. Track 9 loses a refusal (a train station beside tram track is no longer
"no room to spread"). Track 1 ("A placed track stays exactly where it is unless you edit that track or its own station"):
tram track beside a train station now moves when that station is edited, read the same way as two train lines beside each
other today (R16), and she said yes to it on 12-14. No new refusal or rollback.

## What already works, and what stops the rest (master today)
| Case | Today |
|---|---|
| High speed beside regular, Snap beside on | One bundle: `lanes_around_in` compares families and both are rail (family 0). One click covers both; two level clicks join while blueprint (`beside_level`, `merge_aligned` 12% of the mean length) |
| Different lengths on separately drawn pieces | Work: each stop node keeps its own length; `joining` gives the new node the bar's `platform` |
| Tram beside train, drawing | The page refuses to snap: `besideAt` skips edges of the other family. The sim's `beside_ends`/`beside_gap` never look at kind |
| Tram beside train, stations | Never one bundle: `lanes_around_in` skips another family (spread.rs:463). An island next to the other kind is refused `NoRoomToSpread` (test `t5088_..._other_family_neighbour` part 2, `t6447_...`) |
| Busways | Family 2. The page lets rail snap beside a busway and a busway beside tram, but not tram beside a busway or a busway beside a busway (a side effect of the tram test in `besideAt`) |
| 3 or more tracks drawn beside track | Not put in the bundle: `route_op_plain`'s `_ if tracks > 2 => return r`, written for T-4776's two-pair 4s, which now only tests lay (`two_pair_quads`) |
| Joined station, train line and tram line | Work already: a train line uses the train stop node, a tram line the tram one (R26, R44); a shared island is no walk (`demand.rs` island loop) |
| Groups of platforms of different lengths | `for_each_group` and `station_track_shift` test side by side over each platform's own length. A 40 m stop beside a 200 m station, tracks parting 60 m out: the 200 m group leaves the other piece out, the 40 m group takes it in, and its tracks are in two groups. Reachable on master with two train lengths; mixed kinds make it common |

T-6362/T-6497/T-6492 are about track **along** a platform (`continues_across`, `Meets::Family`, stations.rs:1626). This is track **across** from it; they share no function.

## Model
A `Station` is a list of stop nodes; each stands on one piece with its own length, and its kind is its piece's (`node_kind`,
`StationFamily` keeps one kind per node). That is already the model; one platform over mixed tracks would need one length and
kind for tracks that can't share them (train 60-400 m, tram 20-80 m).

**Invariant: whether tracks are side by side depends only on where they lie (and their stored bundle), and is the same asked
from either track. Kind and length belong to each track's own platform, and no code asks two neighbours to match.** The one
place kind still counts across is the two-pair quad (change 8): the other pair of a quad is a twin of one kind, not a neighbour. Busways stay out: they hold no station and are never
pushed. Nothing new is stored; the save doesn't change.
**Why nothing simpler works:** opening the page's snap alone gives a tram line 12 m from a train line whose stations still refuse each other.

**Rule rows: 0 added, 0 removed.** R92 and R14 already say "side by side" with no word about kind, and R16 "tracks beside them";
the family test was code narrower than the rules, so the change is their only sane reading. "A click covers only its own kind"
follows from platform lengths per kind (Goal 9, R43 "a track under the pointer"). The 12-14 plan's two new rows are dropped.

## Changes
**Step 0 (10 min, master's code).** Write the high speed test below first. If it fails, stop and report: the first table row is wrong.

1. **net/spread.rs `lanes_around_in`**: the family comparison becomes "neither `e` nor `f` is a busway" (`Network::edge_busway`,
   net/edit.rs). And side by side becomes symmetric: a neighbour counts only where `e`'s own corridor also covers the whole
   span (`corridor_span(e, s, half)`'s `whole`, as `f`'s already must); where it doesn't, `e` keeps only its own tracks. Today
   a short piece (a 40 m tram stop on 100 m between junctions) takes in a long neighbour over 200 m while the neighbour leaves
   it out, so with change 2 the long piece's tracks would sit in two groups. Every reader below follows.
2. **net/spread.rs `for_each_group`**: every group is tested over the longest platform in `plats`, not each start's own `half`.
   **net/spread/lanes.rs `station_track_shift`**: its copy of that loop goes; it takes the group holding `(piece, key)` from
   `for_each_group`, so both read the same groups. **net/spread.rs `expand_cluster`**: a partner station joins only where the
   tracks are side by side over the longer of the two platforms (a second `lanes_around_in` read only when the partner's is longer).
3. **wasm/across.rs `lanes_at`**: cut to the unbroken run of lanes of the clicked piece's family, around `e`. A click lays
   platforms of one kind at that kind's length. `beside_level` and the spread still see every track.
4. **wasm/route.rs `route_op_plain`**: the `tracks > 2` arm narrows to `two_pair_quads()` (the only case it was for), so a
   piece of any count drawn beside track shares the bundle.
5. **wasm/layout.rs `layout_of`**: reads only the station's stop nodes of `n`'s family and their lanes, so Copy layout on a tram stop doesn't count train platforms.
6. **app/src/map/trackSnap.ts `besideAt`**: the family test goes (`tramOf`, `fam`); any track snaps beside any. Busways get the
   same rule as everything else; lanes keep them out of stations (change 1).
7. **app/src/map/trackHover.ts `countIcon`**: the bundle sum counts only pieces of the hovered piece's family (page `kind`:
   0-1 rail, 2-3 tram, 4 busway), so 2 train beside 2 tram shows 2 in train colour, not 4.
8. **wasm/stroke.rs `bundle_end_beside`, `piece_beside`**: read only bundle pieces of the same family as their own piece. Both
   mean "the other pair of a two-pair quad" (T-423, T-3949): `bundle_end_beside` makes the 4 tool lay two pairs and carry the
   other end on (route.rs `route_op_as` `quad`, `carry`) and stops `carry_on` fanning (draw.rs); `piece_beside` via
   `pair_beside` makes `double_run` refuse `Alongside` (crossings.rs), and `station_beside` and `station_picture` show
   the pair beside (stations.rs, platpic.rs). Without this, the 4 tool at a train double's end beside a bundled tram double
   would lay train track on from the tram end, and a train double couldn't take an express pair beside a tram line. `level_set`
   (platpic.rs) keeps reading `across` unfiltered: level stations of both kinds are one picture.
9. **Docs.** track-rules.md: Check column of R92 and R16 gets the new test names; R87's Check if `t6447_...` is renamed.
   track-and-service.md "Across pieces" ("of the same kind" -> "rail or tram, busways aside"; the click window keeps the clicked
   kind) and "Routes beside track" (any kind, any count shares the bundle). DECISIONS.md Stations: one entry (mixed bundles,
   her 12-14 and 12-17). Changelog below.

T-6873 is not blocked: nothing here touches `anchor_joined` or `joining`. T-6874 neither (`joins_into` unchanged).

## Readers (grep `lanes_around(_in)?\(|lane_shifts\(|\.lanes_at\(|same_bundle\(|\.across\(|besideAt|pairedIn|tracksAt\(`, non-test)
```
lanes_around_in  net/spread.rs:442 (owner of "side by side")  :597 spread_covers_member  :975 expand_cluster  net/spread/lanes.rs:57 lane_shifts
lane_shifts      net/spread.rs:1061 for_each_group  net/spread/lanes.rs:244 station_track_shift (folds into for_each_group)
for_each_group   net/spread.rs:1090 spread_shifts_with_nodes  :1122 spread_groups  net/spread/lanes.rs:29 added_track_pushes (Add a track, R90)
lanes_around     wasm/across.rs:122 lanes_at  wasm/stations.rs:1204 beside_level  wasm/layout.rs:52  wasm/demand.rs:122 (shared island)
                 :336 :382 :430 (demand tests)  wasm/wedge.rs:472 570 687 832 (skip pieces already side by side)  net/spread/upgrade.rs:88 legacy_cluster_around_spans
lanes_at         wasm/across.rs:291 resolve_edge_pick, the only caller (owner of the click)
same_bundle      net/corridor.rs:354 lane_gap_max  net/spread.rs:1218 spread_group
across (bundle)  wasm/stroke.rs:433 bundle_end_beside  :456 piece_beside  wasm/platpic.rs:355 level_set (owner: store.rs `across`)
bundle_end_beside  wasm/route.rs:1159 :1170 :1172 (quad, carry)  wasm/draw.rs:941 carry_on
piece_beside     wasm/stations.rs:1122 pair_beside -> crossings.rs:565 double_run, stations.rs:527 station_beside, platpic.rs:109 station_picture
besideAt         app/src/map/trackSnap.ts:537 besideFor -> tools.ts:543, trackDraw.ts:52 :111 (owner: besideAt)
tracksAt         app/src/map/trackPick.ts:92 pickAt  app/src/map/trackHover.ts:270 countIcon
pairedIn         app/src/game/blueprintPick.ts:442  app/src/ui/inspector/TrackInspector.tsx:33 (unchanged: a pick across a mixed bundle is held as more tracks, fewer greyed, as for two train pairs)
family, left as is  wedge.rs:254 483 578 584 (Y islands)  stations.rs:1626 continues_across  perdir.rs:97 99  capacity.rs:795 1070  corridor.rs:140  crossovers.rs:760  route.rs:702-813
```

## Tests
Fixtures: `station_join_tests.rs` `route(a, tracks, y)` and `side(...)`; `spread_tests.rs` `route`, `place`; `beside_tests.rs` with `set_route_beside`; `set_route_kind(3)` for tram.
- **High speed beside regular** (step 0): drawn beside, 2 and 4 tracks: one bundle id; Side platforms over both: one station; two level clicks, 200 m and 120 m: one station, each length kept, saved and loaded the same.
- **Tram beside train:** the same with a 40 m stop level with a 200 m station: one station; the tram node is `tram_stop`, the train one isn't; a train line and a tram line each run and stop there. A train platform and a tram platform facing each other share one strip.
- **The click stays in its kind:** Side, 2 tracks, pointer on the train track next to the tram: both platforms on train track; the ghost's rows say the same (R36).
- **Parting tracks:** 40 m and 200 m level, tracks parting 60 m out: no track in the stored spread twice; again with 60 m and 200 m on rail (fails on master).
- **Short piece beside a long one:** a 40 m tram stop on a 100 m piece between junctions beside a 200 m train station: no track in two groups.
- **3 tracks drawn beside a double:** one bundle id.
- **The other kind is no quad twin:** train double drawn beside a tram double, loose ends level: the 4 tool from the train end lays one 4-track piece (no second pair from the tram end), and Express pair on the train double is not refused `Alongside`.
- **Busway beside a station:** an island is still refused `NoRoomToSpread`.
- **Expected to change** (her 12-14 yes covers the new result): `t5088_spread_refused_against_unjoined_or_other_family_neighbour` part 2 and `t6447_a_spread_never_runs_into_wide_spaced_track` use tram as "a neighbour that can't move". Each uses a busway there (kind 4) and gains a tram case asserting the tram is now pushed. The 12-14 plan's `t5089`/`t5127` cases are gone from master.
- **Stop rule:** any other failing test: stop and report it.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`; after `agent_cargo.py wasm`, one game run: tram drawn beside a double with Snap beside on, a station on each; one screenshot of ghost and result.

## What the player will see
With Snap beside track on, tram track snaps next to train track and the reverse, and busways snap like any track. A piece of
any track count drawn beside track joins the bundle. A tram stop clicked level with a planned train station joins it as one
station, each side keeping its own length; trams and trains can share an island, where riders change with no walk. A train
station beside tram track is no longer refused for room: the tracks beside it move over, and the station pays for that, as
between two train lines today. Picking a track picks the whole bundle, tram and train together, as for two train lines.
Stations already placed don't change until edited. No new game text.
Changelog (track): "Tram and train track snap beside each other and count as one bundle, and level stations on them join as one station".
Changelog (track): "Track of any count drawn beside track joins its bundle".

## Not asked for
- Idea, not built: one click that lays train and tram platforms together, each at its own length. Two clicks do it after this.
- Idea, not built: Snap beside track on by default. It's off in a new browser, so many players may never find it.
- Idea, not built: a whole-track pick that stays in the clicked kind (train only) and widens to the tram on a second click. Today's rule picks the bundle.

## Edit time and derived state
- **Edit time ok.** The same box search around the click; more pieces pass it only where tram runs beside train. The longest length is one pass over the station's own platforms; `expand_cluster`'s second read happens only for a longer partner. No whole-world scan, no skipped cache.
- **Derived state: none.** Stored spreads stay as they are until the station is edited.

## Risks
- **Spreads in places that never had them.** A train station edited beside existing tram track now moves that track; street tram curves tightly, so some former refusals become short S-curves. The NYC and boblovespi figure diff at landing shows any line that moved.
- The symmetric `whole` test (change 1) is read by every caller. A station's own platform always lies inside its corridor (R42), so same-length cases shouldn't move; a test that does fail on it falls under the stop rule.
- A joined station can't take Add passing tracks (passing.rs `passing_allowed` refuses stations of several stop nodes): true for two train lines now, after this also for a tram stop joined to a train station.

## Overlap and order
Only the rules page is shared with T-6497, T-6609 and T-6334 (Check columns only here). No open task edits net/spread.rs, wasm/across.rs, layout.rs, trackSnap.ts `besideAt` or trackHover.ts `countIcon` (handoff 12-17).

## Deletes
- the family comparison in `lanes_around_in`; the family test in `besideAt` (`tramOf`, `fam`); the duplicate group loop in `station_track_shift`; the `tracks > 2` condition in `route_op_plain` (narrowed to `two_pair_quads`).

## Production files
Plus wasm/spread_tests.rs, wasm/station_join_tests.rs, wasm/beside_tests.rs, wasm/bundle_tests.rs (the quad twin test).
```
trainworld/sim/src/track/net/spread.rs#lanes_around_in#for_each_group#expand_cluster
trainworld/sim/src/track/net/spread/lanes.rs#station_track_shift
trainworld/sim/src/track/wasm/across.rs#lanes_at
trainworld/sim/src/track/wasm/route.rs#route_op_plain
trainworld/sim/src/track/wasm/layout.rs#layout_of
trainworld/sim/src/track/wasm/stroke.rs#bundle_end_beside#piece_beside
trainworld/app/src/map/trackSnap.ts#besideAt
trainworld/app/src/map/trackHover.ts#countIcon
trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md, trainworld/changelog/next.json
```

## Estimate
About 90 minutes, Gemini Neon (the app part is two small deletions and one filter): code 30 (about 70 lines), tests 40, gates and
game run 20. From similar landed track features: T-6661 55 min (+66/-24), T-6727 59 min (+82/-53), T-6729 93 min (+140/-63), launch to landing.

VERDICT: simplest
