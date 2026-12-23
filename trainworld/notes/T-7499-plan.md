# T-7499 plan: a line never counts its trains from a round trip on over-full track

**Added while building (orchestrator, 12-22 and 12-23):** the weekend limits read each day's own trains and rates (`weekend_limits`, `occ_at` with `LineSchedule`, `line_row_limits_rest`): the review's second finding, approved. Approved expected results: the junction example at 300 s (80% full), both weekend tests' stale lines [local, express]. Added 12-23: the cut no longer hands over to `reshare_full`, which moved 32 New York lines that weren't on over-full track by up to 0.10%; the congestion test allows 0.05 trains under (0.001 over) until T-7517, since an edit's own sharing stops there, on master too.

Written from reading the code; nothing was run.

## Context
Two planned lines set to every 4 minutes get 45 trains each when constructed, on track that takes one train every 4 minutes. Changing the headway to 2 minutes and back gives 5 each. The player pays for 90 trains, not 10.

**Goals (GOALS.md):** none further away. No refusal, rollback or undo is added. T-7499 carries no goal tag.

## Cause
All in `trainworld/sim/src/track/world/settle.rs` unless named.

1. **Blueprint.** A planned line uses no track capacity (`capacity.rs:395` takes running lines only). Each line settles at its full 15 trains an hour as if alone.
2. **Construct.** Both lines start running with those rates, so the track is asked for 30 an hour and takes 15: 200% full. `kingman` (`capacity.rs:315`) then adds about 900 s of queue at every full place, and the round trip grows to about 3 hours.
3. **Count.** `auto_counts` (:660) divides that round trip by 240 s. 45 trains means a round trip of 10,613 to 10,854 s.
4. **Nothing cuts the rates.**
   - A headway line runs `trip / headway` trains (`running_trains`), so 45 trains at 15 an hour over 3 hours match exactly and its shortfall is 0.
   - `settle_counts` calls `fill`, which cuts rates to what track takes, only when some line is off its fleet (:1152-1155). Here none is.
   - The two passes for edited lines miss it too. `none_at` wants a line that ran nothing before; `reshare_at` wants a changed headway or count (`world.rs:319-351`).
5. **Trim gives up.** `trim_auto` (:708) keeps every train on track over 100%.

**Why setting 4 minutes again does nothing:** the headway is unchanged, so `reshare_at` names no line and the settle finds the same balance.

**Why 2 minutes and back works:** the headway changed, so `reshare_full` shares the track out. Rates drop to 7.5 each, the queue goes, and `trim_auto` leaves 5.

**Age:** T-7137 didn't cause it. Its removed clamp did nothing on over-full track, and `trim_auto` already skipped such track.

## The rule
**"A line never runs, or buys, more trains than its track can carry."** `wiki/line-capacity.md` already says the first half.

| Exception | Keep? | What a player would lose without it |
|---|---|---|
| Switching between count and headway keeps the trains (T-752) | keep | A switch would buy or sell trains |
| Exact daily timetables aren't cut | keep | The departures they typed |

**In code:** rates are brought within capacity before any count is worked out.

## Simplest fix
**One new function, `cut_to_capacity`, run at the start of every settle.**

1. Read `bottlenecks_of` for the settled lines in scope. If none is over `2.0 - FULL_RHO` (the limit `trim_auto` uses), return.
2. Run the existing `fill_rates` on the over-full levels, then `update_scoped` on the lines that moved. Round trips lose the false queue.
3. Add the over-full lines and levels to `settle_reshare`, merged and sorted by line. The existing `reshare_full` then gives fair shares.

**Two call sites:**
- `settle_unpaced`, before `auto_counts`
- `settle_weekend_with`, after `settle_reshare` is taken and before its first `settle_counts`

**Loading weekends:** a load keeps saved weekend rates as they are. `stale_weekend_lines` also returns a line whose saved weekend rate is over `weekend_limits(true)` by more than 0.01%. That test goes before its `count_fleet` step, which skips headway lines.

**Why not something smaller:**
- Treating a constructed line as new fixes Construct only, not the other paths below.
- Making `settle_counts` active on over-full track fixes the total. But a count line's rate would come from the 3 hour trip, so it would get too small a share beside a headway line.
- Trimming on over-full track hides the count and leaves the rates wrong.

## Paths

| Path | Same fault today? |
|---|---|
| Construct, one line or several, and its price quote | **Yes.** One line alone does it if its headway is under the track's limit. The quote runs the same settle |
| Track, stop, turnaround or train length edit that lowers what full track takes | **Yes**, for headway lines |
| Exact daily trains added on track a headway line fills | **Yes** |
| Weekends with their own headways | **Yes**, on the same edits |
| Loading, switching running side | **Yes**: a load keeps the bad balance |
| Redo of a bad Construct | Puts back what was stored. History isn't saved, so no new case after the fix |
| Setting a different headway or count | No, `reshare_full` runs |
| Setting the same headway | Doesn't cause it, doesn't repair it |
| Copy | No, a copy starts at 0 trains an hour |
| Undo | No, it restores what was there |
| Lines on train counts only | No, the longer trip moves them off their fleet, so `fill` runs |
| Buses and ferries | No, they share no track |

The "Yes" rows other than Construct are from reading. Only Construct was seen in the game.

## Existing saves
- **On load the line drops to the trains that can run** (45 to 5) and its real headway shows (every 8 minutes, not 4).
- **No cash moves.** Extra cars stay owned as spares for the next line that grows, the existing rule (T-631).
- **Running costs fall** because fewer trains run. Waits get longer, so riders can change.
- **It has a precedent:** T-7203 lowers counts for free when an older save loads.
- The changelog line gives the reason. No refund and no new message.

## What the player will see
Constructing the two lines buys 5 trains each. The set headway stays at 4 min with "Runs every 8 min" under it (T-7470). No new text, control or refusal.

**Changelog:** area `scheduling`, `--fix`: "constructing lines on shared track no longer buys trains the track has no room for. saves with too many are corrected on load, and the extra cars stay as spares".

## Edit time and derived state
- **Edit time:** one more `bottlenecks_of` per settle, over the lines in scope. `settle_counts` already does one each round. More work only when track is over full.
- **Load:** one more pass over the track limits, only on saves with their own weekend rates.
- **Derived state:** none added.

## Production files
- trainworld/sim/src/track/world/settle.rs#cut_to_capacity (new)
- trainworld/sim/src/track/world/settle.rs#settle_unpaced
- trainworld/sim/src/track/world/settle.rs#settle_weekend_with
- trainworld/sim/src/track/world/settle.rs#stale_weekend_lines
- trainworld/docs/track-and-service.md ("Capacity limits in the clock worker", "Headway mode")

**Test file:** trainworld/sim/src/track/wasm/t1071_tests.rs

**Can be deleted:** no code. `trim_auto`'s over-full exception is still needed where exact daily trains alone overfill the track.

**Docs:** "A headway line takes the trains its headway needs, whatever the limit" is rewritten to the rule above.

## Checks
**One Rust test, `t7499_constructed_lines_buy_only_trains_that_fit`**, on `long_line()`, whose ends turn one train every 4 minutes:

1. Set the built line to 0 trains. Add a planned stop with `station_midway`.
2. Make two planned lines over `[west, mid, east]`, 180 s turnaround, and `run_every` 240 s on both.
3. `construct_all`. Assert:
   - each line has 5 trains a row
   - together they run what one line alone runs, within 1%, in equal shares
   - `last_train_charge` is the price of those trains
4. Set both to 120 s and back to 240 s. Counts are the same as in step 3.
5. Write the bad state (15 an hour, 45 trains) into both lines, save and load. Counts are as in step 3; cash and cars owned are unchanged.

**Run it on master first and record the counts.** They should be near 45. The extra stop could make the right count 6: pin the number step 4 gives. If master doesn't show at least double, stop and report the shape you need.

**Commands:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `test --full` (capacity moves)
- `node trainworld/checks/held-saves.mjs`, since this touches loading; take master's result first
- `node trainworld/checks/gates.mjs --change fix`

**At landing, for the orchestrator:** the real New York save's total trips and the lines that move most.

**Stop and report if:**
- any existing test's expected number changes
- the New York save moves a line that wasn't over full

## On the edge
**Exact daily trains that fill the track by themselves.** `fill` then leaves other lines 0 trains an hour. Count lines already get that today. With this fix headway lines do too, where they now keep running on track with no room. It follows the rule, but such a line keeps too many trains, because `trim_auto` still skips it. Few players should meet it. I'd leave it out and have the worker report whether any held save has it.

## Overlap
- **T-7500:** no shared files (`runs.rs`, `vias.rs`). Both change what a load gives, so land them one at a time and rerun `held-saves.mjs` on whichever is second.
- **T-7511:** its plan doesn't name `settle.rs`.

## Estimate
**45-70 minutes of one agent, one landing**, about +90/-10 lines with the test. Similar finished work:
- T-7203, the same settle code: 70 min
- T-7470: 32 min
- T-7106: 20 min for its build

**Builder:** Opus. A wrong share here would look plausible.

## Questions for Anita
None. Tell her after landing that saves with too many trains are corrected on load, with no refund and the cars kept as spares.

VERDICT: simplest
