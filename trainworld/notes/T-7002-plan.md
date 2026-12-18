# T-7002 plan: a stop placed between two tram stops breaks the line

Design round (agent d7002, 2026-12-18). No code changed.

## What her save shows (one run, port 6181)

`artifacts/trainworld/scratch/t7002/trainsworld-leeds-day-8.save`, "Line 14" (line id 13, stops 171 and 172):

- Track: double tram track (kind 3). Piece 144 (nodes 169-173, 1043 m), piece 145 (173-174, 77 m, double), piece 146
  (174-170, 183 m). One crossover, single 147, between 173 and 174. That is the only crossover the line has.
- Stops: island 171 on piece 144 at 143 m. Island 172 on piece 146 at 45 m. The stop she added is island 175 on
  piece 144 at 558 m, between 171 and the crossover.
- Line state: `status: broken`, `issue: LinePath`, path `[288, 295, 292]` (144 -> crossover 147 -> 146), `passed: 175`.
  It was not refused: the station edit went through and left the line broken.
- Removing station 175 (`removeStation`) puts the line straight back to `running` on the same path, with no other
  change. So 175 alone breaks it.
- Her other tram lines (Line 4, 8, 9, 12) are laid the same way: one crossover in each gap between stops and none near
  the end stops. They all turn back at their end stops by stub turns from those mid crossovers.

## Cause

The line has no crossover near 171. It turns back there by a **stub turn** (T-5415, `stubturn.rs`): from crossover 147 at
node 173 it runs about 900 m against the track's way along piece 144 to 171, turns, and comes back. A stub turn's
wrong-way stretch W "follows a track from the crossover's end X to the first station" (`stubturn.rs` module doc,
`Network::stub_walk`). Placing 175 on that stretch makes 175 the first station, so W now ends at 175 and no stub turn
reaches 171 any more. The line has no round trip left.

The station edit then only routes the line again on the track that is there (R33, `world/impact.rs`
`affected_lines` / `rederive_ops`). Nothing on the station path lays a crossover for a line it breaks
(`wasm/stations.rs` `station_ops_with` never calls `lay_line`). So the line is marked broken.

**There is no tram-only branch in this.** Tram and train lines lay crossovers, stub-turn and re-route through the same
code. The difference is a price:

- D1 (`wasm/turns.rs` `lay_input`, `lay_far_end`): a new crossover is laid only where the line has no round trip on
  existing track, or where one saves more than `XO_TIE_S` = 20 s.
- R73 (`stubturn.rs` `stub_at`, `wrong_way_extra_s`): wrong-way running past 450 m from the turn is capped at 40 km/h,
  and the router prices only the seconds that cap adds, at the **track's** speed (`edge_limits(e, v_cap(e))`).
- Her W is about 450-490 m past the 450 m throat. On tram track (75 km/h cap) the cap adds about 19-21 s, right at the
  20 s tie, so the far crossover is kept and none is laid near 171. On regular track (160 km/h) the same stretch costs
  about 30 s, so a train line gets a crossover near its end stop. That crossover is not on the stretch she later builds
  on, so her train copy kept running.

These numbers are worked out from the code, not measured. The test below pins the precondition (one crossover, a stub
turn to 171) so it does not rest on them.

So a train line breaks the same way wherever it turns back by a long stub turn (a slow piece, or a crossover the player
drew 450-600 m out). It is just much rarer.

## The rule that should hold

**An edit that adds a station or platform never leaves a running line broken while a crossover would fit. Every line it
would break gets its crossovers laid in the same edit, the way a line-add lays them (`lay_line`, D1, R80). Where none
fits, the edit is refused naming the two stations (`NoRoomForCrossovers`).** Tram and train lines go through exactly
the same code. They differ only where docs/track-rules.md gives trams a rule on purpose:

- R26: a train line never runs on tram track, while a tram line may also run on train track. This decides which track
  `lay_line` may lay on. It does not change whether it lays.
- R42: a station is refused where its platform would reach tram track meeting train track.
- R10: tram and train track cross flat.
- R92: tram tracks beside train tracks join one station.

None of these four has anything to do with this case. Nothing new is needed for trams.

Removals keep R33 as it is: removing a station, a crossover or track may break a line (R35, t5830, t6666, R63).

## Simplest model

**One owner for "an adding edit re-lays the lines it would break".** That step exists already, but only for platform
lengthening (E32): `wasm/stations.rs` `lengthen_op` sketches the resized station, calls `lay_line` for each line on the
crossovers it moved, and refuses with `NoRoomForCrossovers` when a joined line no longer joins. Move that loop into one
helper. Station placement (`station_ops_with`, which covers new stations and platforms added to a station through
`join_op`) and lengthening both call it. Then delete lengthen_op's own copy.

- Helper, for example `TrackApi::relay_broken(ops, built) -> Result<Op, Issue>` in `wasm/turns.rs` beside `lay_line`:
  1. Sketch `ops`.
  2. Take every rail or tram line that was running and now fails `check_line` / `runs_join`.
  3. For each, `lay_line(l, built, MidRun::UntilClosed, refuse = true, ..)` into one `Laid`.
  4. If a line still does not join, return `Err(NoRoomForCrossovers { line, from, to })` with `LayErr::stops`, as
     lengthen_op does now.
  5. Clean up unused turnbacks (`sketch_cleanup_turnbacks`).
  6. Unsketch and return `Op::Batch(ops + laid)`.
- Only with automatic crossovers on (`turnbacks_enabled`, as E32). Off, the edit stays as now: the line is marked
  broken (R33).
- New crossovers are laid built like their host and charged at the crossover's price, as E32 does ("replaces needed ones
  at full price").
- Why not the other models:
  - Letting W run on past a station the line does not stop at would keep her line running with nothing laid. But it
    changes the stub table for every line in every save, which affects held saves and figures. It also keeps a 900 m
    wrong-way tram run through a platform, which is the odd part to begin with.
  - Lowering D1's tie only for trams would add a tram-only number and still leave train lines with long stubs open to
    the same break.
  - The one-owner fold is a small change with one less copy, and it makes the station tool behave like the line tool
    and the lengthen tool.

Cost: one landing.

## What the player will see

- Placing a stop between two stops of a line on track with room: the line keeps running and turns at its old end stop.
  If the line turned back by a long run against the track's way, a turnback crossover appears near that end stop, within
  450 m of its platform (R80). The station's price includes that crossover, and the ghost shows the same price (R36:
  the preview is a dry run of the edit).
- With no room for a crossover: the station tool refuses with the existing "no room for crossovers" refusal naming the
  two stations (`issues.ts` `noRoomForCrossovers`).
- The new stop is not added to the line. She adds it with the line tool, as before.
- No player text is added or changed.

## Track rule rows

- **R33, changed**: "A line the edit touched is routed again; an edit that adds a station or platform lays the
  crossovers a line then needs, as a line-add would, and is refused where none fits; otherwise the line is marked broken
  and not running when no cycle remains." Code: add `wasm/turns.rs` `relay_broken`. Check: add
  `wasm/tram_tests.rs` `t7002_stop_between_stub_turned_tram_stops_keeps_the_line` and the train twin.
- **E32, removed and folded into R33**: "With automatic crossovers on, lengthening removes all obstructing crossovers,
  replaces needed ones at full price and names affected stations if a running line would break." Lengthening keeps
  removing the crossovers its platform reaches (`reached_crossovers`, `drop_turnback_ops`). Its re-lay is the R33 step.
  The removal half could stay as a shorter E32 ("lengthening removes the crossovers its platform reaches") if the
  landing prefers to keep a row for it. Its checks move to R33.
- D1, R26, R73, R80: unchanged.

## Production files

- `trainworld/sim/src/track/wasm/turns.rs#relay_broken` (new; beside `lay_line`, `sketch_cleanup_turnbacks`)
- `trainworld/sim/src/track/wasm/stations.rs#station_ops_with` (call the helper before `attempt_with`)
- `trainworld/sim/src/track/wasm/stations.rs#lengthen_op` (replace its relay loop with the helper)
- `trainworld/sim/src/track/wasm/stations.rs#reached_crossovers` (unchanged, still lengthen's)
- `trainworld/docs/track-rules.md` (R33 reworded, E32 folded)

Not changed: `stubturn.rs` (W still ends at the first station), `world/impact.rs` (R33's re-route on existing track),
`net/validate.rs`.

Watch: station placement is answered on a fast path (`edits.rs` `run_answered` -> `commit_local`, T-4272). The helper
has to run in the op builder before that, as lengthen does, so the answer and the preview see the same op. It only
needs to sketch when a line on the touched pieces stops joining, so placements that break nothing stay as fast as now.

## Tests

1. `wasm/tram_tests.rs` `t7002_stop_between_stub_turned_tram_stops_keeps_the_line`, shaped like her save:
   - Double tram track 1043 m + 77 m + 183 m, crossover 77 m between the two inner joints.
   - Island stops at 143 m on the long piece and at 45 m on the short end piece. A tram line between them, added the
     game's way (line-add / `cycle_line`).
   - Assert the precondition: the line runs, its only crossover is the middle one, and it turns at the far stop by a
     stub turn (`stub_w` on its path).
   - Place an island station with `add_station_as` (`TEMPLATE_ISLAND`) at 558 m on the long piece.
   - Assert the line still runs (`check_line` ok, not `line_broken`) and has a crossover within 450 m of the first
     stop's platform.
   - On master this ends `LinePath`, as in her save.
2. The same fixture on regular track (train line), asserting the same outcome. On master it should already pass. It
   shows the two go through one rule.
3. Existing E32 checks (`wasm/tests/reach_tests.rs` `t6315_*`, `t6340_*`, `t6437_terminal_scissors_move`) keep passing
   unchanged after the fold.

Budget row: trip figures, sim. Rust tests (`agent_cargo.py test`). The full suite is the landing's (routes move only for
lines an adding edit used to break). No figure diff in the tree.

## Estimate

About 120-150 minutes, going by T-6315 (lengthen relay, about 135 min), T-6340 (about 100 min) and T-6932 (about
95 min plus a rerun).

## Odd numbers (for the record)

`XO_TIE_S` = 20 s, together with R73's 40 km/h cap priced at the track's own speed, is what lets a 75 km/h tram line
run 900 m against its track's way instead of getting a turnback near its end stop. That is legal under today's rules,
but probably not what a player expects of a tram. Not changed here. The fix above makes it harmless for station edits.

VERDICT: simplest
