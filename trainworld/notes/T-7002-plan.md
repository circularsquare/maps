# T-7002 plan: a stop placed between two tram stops breaks the line

**Call made mid-build, 12-18 12:50 (orchestrator, to t7002):** review findings: artifacts/trainworld/claude-reviews/t7002-review.md (FIX - 1). Mid-build call on its PLAN CHANGE: take it. When the batch with the re-laid crossovers is refused, commit the station alone (the line stays broken, as today), the way adding a line does; a stop click the hover showed as ok is never refused (no new refusal, goal Track 9; R36). Add a test for it. Then run the full suite (agent_cargo.py test --full), changelog (a player would notice: adding a stop keeps a line running where a crossover fits), gates --change fix, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule.

Design round (agent d7002, 2026-12-18), revised after the plan check (notes/T-7002-check.md). No code changed.

## Goal Track 9 and her 12-18 yes

Anita agreed to the R33 change on 12-18 ("yes i agree with this concept"): a station edit may lay a line's crossovers,
and may be refused where none fits. Laying is built here. The refusal is **left out of the build** for two reasons:

- Goal Track 9: "A station you place is refused only in these cases: ..." The list has no "a line would have no room for
  a crossover". Her ask did not quote this goal.
- R36 (preview = the edit): the relay runs only on the committed click (see Edit time), so the hover would show green
  where the click refuses.

Without the refusal the station goes in and the line is marked broken as it is now (R33). No goal gets less true. If she
still wants the refusal, the change is one argument (`refuse` on `relay_broken`) plus the R33 variant under Track rule
rows. It needs her yes with Track 9 quoted, and it adds a Track 9 gap task.

## What her save shows (one run, port 6181)

`artifacts/trainworld/scratch/t7002/trainsworld-leeds-day-8.save`, "Line 14" (id 13): double tram track, pieces 144
(1043 m), 145 (77 m), 146 (183 m). Its only crossover is single 147 between nodes 173 and 174. Stops: island 171 on 144 at
143 m, island 172 on 146 at 45 m. She added island 175 on 144 at 558 m. After that the line is `broken` with `LinePath`.
Removing 175 puts it straight back to `running`.

## Cause

Line 14 turns back at 171 by a stub turn (T-5415): from 147 it runs about 900 m against the track's way to 171. A stub's
wrong-way stretch ends at the first station (`Network::stub_walk`, `stubturn.rs`), blueprint or built. Station 175 is now
that first station, so no stub reaches 171. The station path only routes the line again on existing track (R33).
`station_ops_with` never calls `lay_line`, so nothing lays the crossover the line now needs.

This is not tram-only. D1 (20 s tie) and R73 (40 km/h wrong-way cap, priced at the track's speed) let a 75 km/h tram
keep a 900 m stub, where a 160 km/h train line gets a crossover near its end stop at line-add. A train line with a long
stub breaks the same way.

## Simplest model

**Invariant: an edit that adds a station or platform leaves no line broken that a crossover would fix. The lines it
breaks are re-laid in the same edit, by the step a line-add uses (`lay_line`, D1, R80).**

One owner: `TrackApi::relay_broken(lines, refuse, laid)` in `wasm/turns.rs`, beside `lay_line`. It works on an edit
already sketched into `laid`. It takes `lines` as `(line, built)` pairs, so lengthening keeps its per-line built flag
(stations.rs:1537-1541). For each line it notes old crossovers, calls `lay_line(line, built, MidRun::UntilClosed, refuse,
false, laid)`, and tidies up with `sketch_cleanup_turnbacks`. With `refuse` it returns `NoRoomForCrossovers` as
lengthening does now. Without it, a line that still does not join is unlaid to its mark (`unlay_to`), so nothing is laid
half. It returns `Result<(), Issue>`. The caller keeps `laid`, so it can release `laid.nodes` and `laid.edges` on a
refusal or a dry run, and add `laid.placed` to `placed_turnbacks` on commit.

- `lengthen_op`: its relay loop becomes the call (`refuse = true`). Its trigger stays as it is: only lines that used a
  dropped crossover, and only when a crossover was dropped (the early return at stations.rs:1563). So `platform_cost`
  still matches the charge, and the E32 tests are unchanged.
- `station_ops_with`: on a committed click only, after `with_loops` and before `attempt_with`, with `refuse = false` and
  `built = false` for every line (a blueprint, as a line-add lays it, crossovers.rs:1232).
- Not chosen: letting W run past a station the line doesn't stop at changes the stub table for every save. A tram-only
  tie adds a number and leaves train lines open to the same break.

## Edit time

- **Never on a preview.** `dry` skips it: the edge hover (`preview_station_pick` -> `place_planned(.., dry = true,
  fast_check = true)`, stations.rs:111, across.rs:335) and `preview_station`.
- **Only lines the edit touched.** Before any sketch: running rail and tram lines over the planned pieces (`lines_over`:
  the per-piece line index `lines_on_edge`, plus `back_over`, the one pass over stored return runs that the commit's
  `affected_lines` already makes, impact.rs:210). None, or automatic crossovers off: no added work.
- Otherwise one sketch and unsketch of the station batch, which grows with the edit (as lengthening's sketch does,
  stations.rs:1566). Then `runs_join` for each candidate, and `line_cycle_closes` only for those that stopped joining
  (a cycle on existing track is R33's reroute). `lay_line` runs only for lines with no cycle left.
- Big save: a station on a piece with running lines pays one extra sketch per click; others pay nothing. Stop rule: one
  `edit_bench` NYC run (orchestrator's builder, at landing). Station placement must not be slower than master's figure
  from the same run, beyond its noise.

## Pricing and charging, today and after

- Today a station click charges no construction. `attempt_with(!dry)` -> `run_answered` (edits.rs:152) ->
  `commit_local`, settled with `0.0` (edits.rs:168). Its fallback `commit(op, EditMode::free(false))` is at edits.rs:160
  and edits.rs:169. The edge hover sets `station_cost = 0.0` (stations.rs:368), and clock.worker.ts:1104 sends `cost: 0`.
- After: the new crossovers are blueprints, so the click still charges nothing and the $0 hover is still true (R36).
  Their price shows in Construct's quote: `line_costs` (money.rs:401) trials `construct_ops` of `line_parts`, which
  includes `line_crossovers` (links.rs:251). Construct all trials the same batch (`blueprint_cost_items`, money.rs:510).
  Construct then commits that batch, charged (`construct_run_ops`, links.rs:189-191), so it charges what it quotes.
  Exiting Edit stops still promotes and charges them on built track (`finalize_line_crossovers`, crossovers.rs:1853).
- Lengthening pricing does not change (`set_station_props` stations.rs:1279-1281, `platform_cost` stations.rs:1873).

## Readers (grep, pasted)

| Thing | Readers | Owner |
|---|---|---|
| relay loop | stations.rs:1569-1580 (`lengthen_op`), becomes `relay_broken`; callers stations.rs:1275, 1884 | `turns.rs` `relay_broken` |
| `lay_line` | crossovers.rs:1232, crossovers.rs:1814, mend.rs:309, stations.rs:1571 (moves into helper), turns.rs:696 | `turns.rs:711` |
| `station_ops_with` | stations.rs:655 (`station_ops`: 434, 454, 640), across.rs:335, across.rs:361 | stations.rs:659 |
| `Laid` (`placed`, `nodes`, `edges`) | turns.rs:25; `placed_turnbacks.extend`: crossovers.rs:1265, crossovers.rs:1831, stations.rs:1285; release stations.rs:860-862, 1287, 1585 | `turns.rs` `Laid` |
| `lines_over` | impact.rs:176 (private), impact.rs:210, impact.rs:283 | moves to `net/paths.rs` beside `back_over` (paths.rs:317), one copy |
| blueprint line, not running | paths.rs:172 `line_constructed` -> service/build.rs:482, 664 | `Network::line_constructed` |
| `NoRoomForCrossovers` text (refusal variant only) | issues.ts:134, issues.ts:184 | issues.ts |

## Deletes

- `lengthen_op`'s own relay loop (`old_xos`, the `lay_line` loop, its `NoRoomForCrossovers` mapping, the cleanup).
- `world/impact.rs` `lines_over` (moved to `Network::lines_over`).

## What the player will see

You place a stop between two stops of a line that turned back by a long run against the track's way. The line is no
longer broken. A blueprint turnback crossover appears near the end stop, within 450 m of its platform where it fits
(R80), and the line uses it. The line waits for Construct like any line with blueprint parts. Its Construct price
includes the crossover and charges exactly that. The station click still costs nothing and the ghost doesn't change.
The ghost doesn't draw the crossover; it appears on the click. Where no crossover fits, the stop goes in and the line is
broken, as now. No player text is added or changed.

## Not asked for

- Should a stop on built track build the crossover at once and charge it, so the line never stops running? The ghost
  can't quote that without running the re-lay on hover.
- Should the ghost draw the crossover the click will lay? That needs the re-lay on hover, so it costs edit time.
- Lengthening is refused where the station tool now leaves the line broken. Should lengthening also leave the line
  broken (one behaviour, E32 shorter)? It changes `t6340_short_room_squishes_then_names_the_station`'s result.

## Track rule rows (0 added, 0 removed, 2 rewritten; checks/track-rules.mjs: 30 words, one sentence, one condition, 5 tests)

- **R33** (18 -> 27 words): "A touched line is routed again; a new station or platform lays the crossovers lines then need
  where they fit, else a line with no route is broken." Code: add `wasm/stations.rs` `station_ops_with`,
  `wasm/turns.rs` `relay_broken`. Check (5): keep `t5417_mended_and_undo_exact`, `t5830_...`, `t6666_...`; add
  `wasm/tram_tests.rs` `t7002_stop_between_stub_turned_stops_keeps_the_line` and `t7002_no_room_leaves_the_line_broken`.
  `broken_line_marks_the_removed_piece` and `an_answered_removal_...` stay as tests, unnamed.
- The coordinator's 28-word wording is two sentences, and `rowIssues` refuses that ("rule is more than one sentence").
  Its "or is refused" is the Track 9 gap. Refusal variant, if she says yes: "A touched line is routed again; a new
  station or platform lays the crossovers lines then need or is refused, else a line with no route is broken." (27)
- "With automatic crossovers on" is not repeated in R33: with the setting off nothing is laid automatically, which is the
  only sane reading of the setting's name (her 12-16).
- **E32** (25 -> 26 words): "With automatic crossovers on, lengthening removes the crossovers its platform reaches,
  re-lays the lines that used them, and is refused where one then has no route." Code: `relay_broken` in place of
  `lay_line`, `sketch_cleanup_turnbacks`. Checks unchanged.
- D1, R26, R36, R73, R80: unchanged.

## Derived state

None new. The crossovers are real ops in the edit. `placed_turnbacks` (existing, `TrackApi`) gets their records on
commit, so `is_blueprint_turnback`, `droppable_crossovers` and `finalize_line_crossovers` treat them like a line-add's.

## Production files

- `trainworld/sim/src/track/wasm/turns.rs#relay_broken` (new)
- `trainworld/sim/src/track/wasm/stations.rs#station_ops_with#lengthen_op`
- `trainworld/sim/src/track/net/paths.rs#lines_over` (moved here)
- `trainworld/sim/src/track/world/impact.rs#lines_over#affected_lines` (call the moved one)
- `trainworld/sim/src/track/wasm/tram_tests.rs#t7002_stop_between_stub_turned_stops_keeps_the_line#t7002_no_room_leaves_the_line_broken`
- `trainworld/docs/track-rules.md` (R33, E32)

Not changed: `stubturn.rs`, `world/reroute.rs`, `edits.rs`, `money.rs`, `links.rs`, app/.

## Tests

1. `t7002_stop_between_stub_turned_stops_keeps_the_line`, shaped like her save: double track 1043 + 77 + 183 m, one
   crossover on the 77 m piece, island stops at 143 m (long piece) and 45 m (end piece), built, line added the game's
   way. Run it on tram track and on regular track in one test (the same rule). Precondition: the line runs, its only
   crossover is the middle one, and it turns at the far stop by a stub turn. Place an island (`add_station_as`,
   `TEMPLATE_ISLAND`) at 558 m. It must show: placement ok and cash unchanged, `!line_broken` and `runs_join`, a new
   blueprint turnback within 450 m of the first stop's platform, and `line_costs(l)[0]` equal to what `construct_line(l)`
   then charges, after which the line runs. On master the tram case ends `LinePath`.
2. `t7002_no_room_leaves_the_line_broken`: the same fixture, with the new stop placed past the first stop's platform,
   closer than the shortest crossover (`s_len(TRACK_PITCH_M, S_LEAST_V)`, as in t6340_short_room). It must show:
   placement ok, the line broken (`LinePath`), and no blueprint turnback left from the edit.
3. E32's five `reach_tests.rs` tests and R33's named tests pass unchanged.

Fixture helpers: `tram_tests.rs` `station_at`, `reach_tests.rs` `terminus_line`.

## Done command

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move for lines this used to break), then
`node trainworld/checks/gates.mjs --change fix`. Budget row: trip figures, sim. The orchestrator runs one figure diff on
NYC beside the landing, and the `edit_bench` NYC run above.

## Estimate

About 120 minutes for Gemini Neon. The nearest finished track fixes: T-6315, the lengthen relay this folds (+303/-76
lines), and T-6932 (+143/-64). This one is about +150/-50.

## Odd numbers (for the record)

`XO_TIE_S` = 20 s, with R73's cap priced at the track's own speed, lets a 75 km/h tram run 900 m against its track's way
instead of getting a turnback near its end stop. That is legal, but probably not what a player expects. Not changed here.

VERDICT: simplest
