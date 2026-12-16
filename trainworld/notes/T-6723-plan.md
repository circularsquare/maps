# T-6723 plan: settling on nearly full track reaches rest in fewer rounds

**Call made mid-build, 12-16 09:21 (orchestrator, to t6723):** Approved: any fixture laid the game's way (scene library or the player's tools) whose shared track settles in the 99-99.99% band. Raise trains or tighten headways on y_junction, or pick another scene, until one pair lands there; a test that fails on master's probe and passes on yours. Then the real check, which the plan names: on World Sandbox day 73 (copy at artifacts/trainworld/scratch/t6723/fetched/trainsworld-world-sandbox-day-73.save; T-6603's probe steps are in fetched/T-6603.md), run master's probe and yours in the same native run: settle rounds and time for the Embajadores station removal (remove_station(520) + settle_owed), and rounds per update. Then the full Rust suite (agent_cargo.py test --full) and check. Report those numbers. Stop rule per plan: fewer rounds than master's probe in the same run, rounds per update within 1.2x. Ask with question.py before changing any test's expected result.

**Call made mid-build, 12-16 10:00 (orchestrator, answering t6723's question 1):** Continue to the full suite and check: the edit result passes (125 vs 407 rounds, 1.0 vs 5.7 s), and cheaper rounds are fine, the 1.2x rule only guards against slower ones. But the load is a real regression: World Sandbox load 465 to 653 rounds, 8.1 to 11.3 s. Before you report, find why the same probe change makes the load settle take more rounds (the load is a settle too, so it should converge faster, not slower), and measure load rounds and time on master vs yours in the same run for Korea day 1737 and game day 324 as well (copies in artifacts/trainworld/held-saves/saves/; ask for fetched copies if agent_cargo refuses that folder). Fix it if the cause is in your change; if not, report the cause. Question: "World Sandbox removal passed the resumed stop rule, 407 to 125 rounds and 1.044 to 1.050 rounds per update, 5.662 to 0.998 s. Plan check fix 3 instead compares seconds per update, 8.205 to 5.417 ms, a 1.51x improvement but outside 1.2x symmetrically. Load rose 465 to 653 rounds and 8.07 to 11.33 s. Continue full suite and check per resume or stop for review per fix 3? I recommend continuing since edit cost improved and reporting the load regression."

**Call made mid-build, 12-16 10:33 (orchestrator, answering t6723's question 2):** Agreed: leave the approved probe as is; don't reorder Capacity::fill in this task. Finish your checks and report. In the report give the follow-up as a task (line, title, context, goal): Capacity::fill counts a line as fixed at its full rate on one crossing before cutting it elsewhere, so crossing resources hand an unheld line zero and settling loops (World Sandbox load 465 -> 653 rounds here, also on master). Include the World Sandbox, Korea and day 324 round counts and seconds, master beside yours. Question: "Traced all 7 new capped World loads and the 1 master cap. In rounds 69-80 only line 24 is unheld and off fleet. Capacity::fill counts line 4 twice as fixed at 60 tph before cutting it to 5.1 tph elsewhere, so Crossing resources 1370/1371 report fixed=4 and give 24 zero. Next round 24 sees no bottleneck and asks again. Held lines keep stepping while 24 asks. The new zero rise makes held 1 oscillate 0.496 to 0.510, changing its binding resource, so no whole-state repeat. Master also has this fault but repeats sooner. Korea 73 to 72 rounds, 345.59 to 331.99 s and day324 143 to 135, 195.94 to 177."

**Call made mid-build, 12-16 10:45 (orchestrator, answering t6723's question 3):** Stop for design: don't change the probe direction. A probe that goes one way when cutting service and the other when adding is a second branch on a settled part of the plan, and your earlier finding (Capacity::fill counting a line as fixed at full rate on one crossing before cutting it elsewhere) may be the same fault behind these three failures. Trace the three failing tests only enough to say which of the two causes each one shows (at most 2 runs), write that in notes/T-6723.md, and report with Fate: left. Change no test and no production code beyond what is there now. Question: "Full suite 2139 passed 3 failed. whole_line_counts_include_congestion_and_odd_fleets expects 3 +/- .001 on two identical lines and got 1.765439. t4032_cut_runs_as_split and t3961_split_station_merged_as_anchor expect matching curved single-track trips within relative 2e-5, got 2398.56 vs 2004.08 and 2542.18 vs 2542.29. I suspect zero rise for a pinned line OVER its fleet sends it too far down and the next round bounces back to full. Recommend trace the three individually then if confirmed use an in-capacity downward 1 percent probe on full track when reducing service, retaining upward fill for"

**Call made mid-build, 12-16 12:21 (orchestrator, to t6723):** Review findings: artifacts/trainworld/gemini/t6723-review.md (Neon). Its PLAN CHANGE is accepted as an orchestrator call, since it is the design's own invariant (the slope is read on the side the step goes): guard rise on a same-direction bump, frac * signed.signum() > 1.0 - FULL_RHO, instead of frac.abs(), so an upward bump that fill_rates pushes below old (round-0 overfull track, or a tram squeezed at a train crossing) never reads the downward slope. Check the other findings against the code and fix them. Then the design's stop rule: the three tests (whole_line_counts_include_congestion_and_odd_fleets, t4032_cut_runs_as_split, t3961_split_station_merged_as_anchor) passing unchanged, the paired same-binary native comparisons (old probe vs new under a temporary toggle, removed before reporting: World Sandbox load rounds and seconds, Embajadores removal, Korea day 1737 and day 324 load rounds), and the full Rust suite. General rule: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 12:41 (orchestrator, to t6723):** Neon diagnosis: notes/T-6723-diagnosis.md in your tree. t3961 is not a tolerance problem: lines sharing track below capacity were probed in opposite directions at once, so one line's downward bump made the other's upward probe read a falling trip, rise clamped to 0, the line overshot twice and froze on SWING_TURNS short of the fixed point. Orchestrator call, from the design's own reason (the slope differs by side only at the capacity corner): probe down only for a line that is over its fleet AND on full track (at[j][lev].1 == -1 && on_full_track); every other line probes up as master did. Still one formula with the sign chosen there. Then the three tests unchanged, the paired same-binary native comparisons (World Sandbox load rounds and seconds, Embajadores removal, Korea day 1737 and day 324 load rounds, old probe vs new under a temporary toggle removed before reporting), and the full Rust suite. General rule: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 13:15 (orchestrator 12, to fresh worker t6723c):** The load-time stop that ended run 2 (World Sandbox load 3.327 -> 3.344 s, +0.5%, 17 ms) is run noise; per trainworld/CLAUDE.md a single run is a sanity check and only a figure at least twice as bad stops work. Rounds fell on every save (16 -> 11, 44 -> 36, 27 -> 27, 38 -> 30). Keep the code as it is; run the full Rust suite once and report.

Design round, 12-16. Written against master c99f73227 (settle.rs last changed 555c13cb1). Paths are under
`trainworld/sim/src/track/` unless they start otherwise. Nothing here was run; the numbers quoted are T-6603's and T-4239's.

## 1. Why settling near full track takes many rounds
`settle_counts` (world/settle.rs:956) is a fixed-point loop. Each round, every line off its fleet takes a Newton step on its
rate (:1116-1127): `new = old - residual / (trip + rise)`. The fill then cuts the rates to capacity (:1133-1138), and one
`update_scoped` works the round trips out again (:1142). `rise` comes from a probe (:1087-1105): every stepped line's rate x
1.01, then `probe_trips`, then `rise = (probe - trip) / 0.01`.
- **The probe runs full track past full.** On track at or within 1% of capacity, the +1% bump takes `rho` over 1. There
  `kingman` adds the overload queue (capacity.rs:399, `OVERLOAD_WINDOW_S / 2 * (1 - 1/rho)`, about 18 s a train at 1% over),
  on top of its steep straight part above 90% (:397). No settled state can be there: the fill (T-517) never lets `rho`
  pass 1. So `rise` is measured in a regime the line never reaches, and it comes out about as large as the round trip.
  The step then closes only part of the gap: T-4239 measured held lines on full track creeping "a little over half the
  way a round" to 1e-4 trains (`SETTLED`), about 15 of a 32-round load (notes/T-4239.md, "What is left").
- **What overshoots.** A line over its fleet steps down by only part of the way. On full track the true effect of its own
  rate on its round trip is about 0, because the fill gives the room it frees to the others. Held lines step up toward
  their fleets (`off` includes them, :1078), and the fill cuts the whole track in proportion. That can cut the line that
  stepped down below its fleet, or open a sliver of room. The `held` test (:1037, `on_full_track`, `FULL_RHO` 0.9999)
  then flips for every line on that track: an unfilled track wakes every short line (:1079), the next fill fills it again,
  and the group circles, the lines' round trips moving with it.
- **Held one at a time.** A circle is caught once a line turns back to one side `SWING_TURNS` (3) times at 80% of its
  first turn there (:103-133). That takes at least 6 rounds a line. `hold_circles` (:141-158) holds one line per shared
  track per round, because two lines circling each other may be one line's doing (T-4239 review 1(c)). So k circling
  lines on one track take 6k rounds or more.
- **To the cap.** The loop stops early only on a whole-state repeat over every line in scope (:998-1010). Groups that
  circle with different periods never repeat together, so the settle runs its 80 rounds (`SETTLE_ROUNDS`, :12).
- **Settles multiply.** An edit's `settle_train_counts` (:253) runs `settle_unpaced` 1 + `PACE_ROUNDS` times. Each run
  is up to 5 `auto_counts` + settle rounds, a `trim_auto` settle, and up to 5 `cap_counts` settles (:554-571). Then
  `retime` adds up to `OWN_END_ROUNDS` (2) more (world/load.rs:363-382). Every count change re-shares the track. With
  T-6722's 3-10 trains on lines 0, 1, 16 and 22, World Sandbox has more near-full track, so each loop runs to its count:
  29 settles averaging 50 rounds, against 19 averaging 21 on master. Cost per round is unchanged.

From the code alone I can't split the 1,459 rounds between the probe's crawl and the circles from real jumps in the round
trip (passing waits, T-4239). The edit-time run below counts both. The first is the only one this plan removes.

## 2. Simplest model
**Invariant: a probe never runs track past full, the same as the settle never does.** The rise of a line's round trip is
measured only over rates the fill allows.
- The probe's bumped rates go through `Capacity::fill` first, at each active level, as the round's own step does. A line
  gets rise = (probe - trip) / its own bump (got / old - 1).
  - The fill pins a line on full track at its rate. Its rise is then 0, so its step goes straight to its fleet's rate,
    `runs * 3600 / trip`, and the round's fill cuts all of them in proportion in that same round. This is exactly what
    the weekend settle already does (no probe there, so rise is 0: :1086, :1117).
  - On nearly full track the bump is cut at capacity, so the rise is the secant up to full and the step is close to
    Newton's.
  - Elsewhere the fill leaves the bump alone, and rise stays today's `(probe - trip) / 0.01` to the bit.
- **The rest is the same kind.** T-517's held rule, `FULL_RHO`, the swings and the cap are untouched, so the states
  that count as rest are today's. Only the path changes: a settle that steps full or nearly full track ends at the
  fill's proportional share of the fleets, instead of where the crawl or the 80th round left it.
- **Rest counts and rates.** Where no probe crossed capacity, a settle is identical to the bit. Expected identical: NYC
  (T-4239: its settles end in 1 round), and any load from saved rates whose levels don't step. Where a settle steps full
  track, rates move toward the exact proportional share. Counts follow only through `trim_auto` (headway lines,
  :671-693) and `cap_counts` (:621), and only where a share moves by a whole train. Expected movement: World Sandbox,
  Korea day 1737 and day 324, whose loads settle repaired lines.
- **How a figure diff shows it.** Total rail trips a day stay within noise. The lines that move are all on full or nearly
  full track (`full_track(level)`). Within a group they move in opposite directions: lines held below their share gain,
  and the lines that had taken the room lose.

Rejected:
- **The share computed directly, `rates = fill(fleet rates)`, as the rest.** The fleets come from counts that `trim_auto`
  and `cap_counts` lower to the share plus one train. A direct share would feed back through them every pass and push
  every full track toward equal trains per line, whatever the player set. The same feedback already shows in lines 0, 1
  and 16 losing trains each pass (T-6722-plan.md §1), only slower. It moves figures everywhere.
- **All circling lines held at once.** This reverses T-4239's reviewed choice and leaves the crawl.
- **No overload queue in `kingman`.** It still prices track over-full from fixed rates outside a settle's scope (trim_auto's
  `2 - FULL_RHO`).

## 3. Landing: one task, T-6723 "The settle's probe stays within capacity"
### Changes
- **world/settle.rs `settle_counts`**, probe block (:1087-1105):
  - After bumping, for each active level, run `self.svc.cap.fill(&self.net, &want, lev)` over the `ids` at their rates
    now, as :1134 does, and write the cut rates back.
  - Keep per bumped line and level `frac = got / old - 1`, or exactly 0.01 where the fill left it as bumped.
  - Then run `probe_trips`, or the `update_scoped` for `full`, unchanged.
- **Step (:1118):** `rise = if frac > 1e-6 { ((probe - trip) / frac).max(0.0) } else { 0.0 }`. A pinned line (frac 0, or
  a hair under from the fill's f32 floor) gets rise 0.
- **docs/track-and-service.md:1560-1562:** the probe sentence gains one clause: "...rise from the capacity solve alone, with
  the bump cut by the fill, so a line on full track steps straight to its fleet's rate and the fill shares the track."
- Temporary, removed before landing: a `#[cfg(test)]` thread-local toggle that restores the old probe, so master's step can
  be measured in the same binary, plus the one-off native test below.

### Readers, from a search
- The probe and `rise`: settle.rs:1087-1105 and :1116-1127 only. `probe_trips`: one caller (settle.rs:1101; def
  service/build.rs:1043). `Capacity::fill`: settle.rs:1135 and :1319 (reshare_full, untouched); capacity.rs:330.
- What reads the rates it moves, unchanged code: `trim_auto` settle.rs:671, `cap_counts` :621/`over_cap_counts` :595,
  `TrackApi::waiting` wasm/service.rs:764, `full_track` wasm/service.rs:449-528.
- Weekends: `settle_weekend` calls `settle_counts` at :920 and :926 with `svc_week` set, so there is no probe and no change.
- Tests bounding rounds (`SETTLE_UPDATES`): world_tests.rs:144-157 (at most 20), :433-435 (more than 1: "the settle
  stepped"), wasm/tests/fleet_tests.rs:306-312 (London; skipped if absent). Printed by bin/edit_bench.rs:82 and
  wasm/snapshot.rs:278. If one fails, stop and ask, per CLAUDE.md, with what it expected and got.

## Deletes
None in production. The fixed `/ 0.01` stays for every bump the fill leaves alone. Closes T-4239's "held lines creeping
to their shares" item (notes only).

## What the player will see
An edit near busy shared track shows up faster (World Sandbox's station removal is the measured case). Lines sharing full
track can end up with slightly different trains an hour after a settle steps there: each now takes its exact share of the
track in proportion to its fleet. A headway line there can run a train more or fewer where its share moves by a whole
train. No new text and no control. The rule a player reasons about (full track shared in proportion to fleets, the rest
waiting at the ends) is unchanged, so no ack is needed. Changelog: one performance item with the measured seconds,
"Removing a station near full shared track shows up faster".

## Edit time
Native, World Sandbox day 73 (`artifacts/trainworld/held-saves/saves/trainsworld-world-sandbox-day-73.save`):
`remove_station(520)` + `settle_owed` with `scans::take_steps`. The one-off ignored test goes in wasm/load_timing_tests.rs.
- **Columns.** A, on master: the old probe (toggle) and the new one, back to back in one binary under one core hold.
  B (optional): a second agent tree (`checks/agent-tree.mjs`) with
  `artifacts/trainworld/scratch/p6722/fetched/t6603-committed.patch` and `-uncommitted.patch` applied, old probe and new.
  If `git apply --check` fails, skip B and say so; T-6722's check 3 measures it after rebasing.
- **Print per column:** `sc.calls`, `sc.rounds`, `sc.update_scoped` (calls and seconds), `stc.unpaced`,
  `rt.own_end_settle`, settles that ended at the 80-round cap, and probes the fill cut. Also every rail line's counts and
  HIGH rates after load and after the edit, to name the lines that moved.
- **Stop and report, without tuning:**
  - if A's new probe doesn't take fewer rounds than A's old one;
  - if rounds per update differ by more than 1.2x between columns;
  - if B's new probe is still over 2x A's old-probe rounds (her performance bar). Then list each capped settle's circling
    lines (period, shortfall size, holds skipped for a mate held that round): that is the jump-circle part, and it needs
    its own design.

## Derived state
None. Rates, counts, swings and `settle_kept` are stored as now; the probe is scratch within a round.

## Production files
- `trainworld/sim/src/track/world/settle.rs#settle_counts`, `trainworld/docs/track-and-service.md`.
- Tests: `trainworld/sim/src/track/wasm/tests/fleet_tests.rs` (new test).

## Tests and done command
1. **`t6723_nearly_full_trunk_settles_in_few_rounds`** (wasm/tests/fleet_tests.rs; `scenes::y_junction()`):
   - Give M and B counts that load the shared trunk at HIGH to between 99% and 99.99%: near full, not held. Read
     `full_track`/rho to check.
   - Add a station on `main_piece` with the station tool. That lengthens M's round trip, so M is over its fleet. Then
     `settle_owed`.
   - Count `SETTLE_UPDATES` across the edit. Assert at most 6, and the T-517 rest: every line at or under its fleet, and
     no resource over 1.
   - Run it with the toggle on (master's probe) first: it must take more than 6 there. Print both counts.
   - If no count pair puts the trunk in that band, or master doesn't exceed 6 in 2 shapes, stop and report the shapes.
2. The edit-time run above. Numbers go in notes/T-6723.md.
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (rates on full track move)
  - `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". The orchestrator runs the NYC figure diff (expected identical) plus World Sandbox (rail/day
  and the lines that move most), and asks a builder for one `perf_bench compare` on World Sandbox and NYC (a speedup).
- **Estimate:** about 12 lines of production code, one test, a toggle and a native run on one or two trees, plus the full
  suite. About 75 min, Astra (gpt-6.3-astra). That is under 90, so no split.

## Track rules
docs/track-rules.md: no rows added, removed or changed (service settling, not track).

## 4. Order against T-6722
Either can land first. There is no shared code file: T-6722 changes world/load.rs, wasm/saves.rs, wasm/mend.rs and
service/build.rs. The only overlap is adjacent lines of docs/track-and-service.md (:1560-1562 here, :1562-1564 there), a
trivial rebase. **T-6723 should land first.** Then T-6722 lands measured against it, and its `Ask Anita:` about a 3-4x
slower edit goes only if its check 3 still shows the removal over 2x master's rounds. T-6722's stop rules need two
edits:
- "line 22 is 8/8/9" becomes "line 22 equals check 1's one-pass load and runs more than 2 at every level", since the
  settle's endpoint on full track moves;
- the 3.6x ratio becomes 2x against master with T-6723, in the same run.

If T-6722 must go first, this plan applies unchanged, and B is measured on master.

VERDICT: simplest. One rule, inside the one function that has the fault: the probe sees the same capacity the step does.
The rest set, holds and caps are unchanged, so figures move only where a probe crossed capacity. Two things are left for
later, only if B's column shows them: the circles from real jumps (`hold_circles` one at a time), and the
`auto_counts`/`trim_auto` raise-and-trim loop.
