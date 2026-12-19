# T-7103 design: prove a stop order unroutable before its capped searches

Design round d7103, 12-19, master ff489b831 (WASM built 09:27). Read and Node probe only. Slot numbers are
notes/T-7103.md's (candidate order). Paths are under `trainworld/sim/src/track/`.

## Simplest model
- **A reachability pass over the search's own moves, with costs, turn state and start dropped.** States are (entry,
  layer), each visited once: no heap, no labels, no cap. It asks only whether any closing move exists.
- **Where:** `price_slots`, for a slot priced while there is no best and no `initial` (its route and proposal would
  both run unbounded). One pass with the proposal's candidates also covers the route's moves. If nothing closes, the
  slot is skipped. Otherwise master's searches run unchanged. Open lines only: a loop's lap 1 needs lap 0's answer.

## Why nothing cheaper is exact (Seoul probe, artifacts/trainworld/scratch/d7103/)
- **Order-free fails:** Daebang appended after Seoul routes on existing track, so the same stop set closes in some
  order (one strongly connected piece). Slots 13 and 14 fail on order: between Geumcheon-gu Office (pinned, platform
  2) and Seoul the train may reverse only at the stop it is aiming for.
- **Per-hop fails:** a new line Geumcheon-gu Office, Yeongdeungpo, Daebang, Seoul routes (crossovers off). L14 fails on
  the whole line's state (the pin included), so the test must follow the order stop by stop.
- **A cached network fact fails** the same way (order-free) and would need repair after every track edit.

## Invariant and proof
- **Invariant:** a skipped slot is one where master's route and its fallback proposal both return None, so master hits
  `continue` there. That `continue` touches nothing (no best, no memo, no `skipped`): every later slot sees the same
  state, and the pick is master's.
- **Proof, a projection:** map master's state (start, entry, layer, turn state) to (entry, layer). Every step either
  search takes is one the pass allows:
  - turns at the aimed stop; elsewhere at a track end, or a turn point where the stretch can lend (`lends[k] != 0`);
    `no_partway` ignored, circle locking kept;
  - shunts wherever not at a stop; every stub step and `shunt_out` (both `from_shunt` cases);
  - every candidate the first proposal pass may offer (through, turn, into), none disabled, `mid` ignored, under the
    same room tests (`turn_fits`, `xo_room`), which depend only on the entry;
  - closing onto any start entry. Costs, `ub`, the cap, dominance and the repeat-segment rule only remove steps.
  So a cycle master finds is a path to a closing move in the pass; none means both searches return None.
- **Same inputs:** built on the slot's split base (`simple_split`, one helper shared with `route_on_track_fresh`) and
  on `unrouted(base)` for the proposal; if their `CycleInput`s differ (tram from the cleared path), both must fail
  to close. A pass that cannot be built skips nothing.
- **Checked in every test:** under `Bound::Check` a skipped slot still runs master's two searches, asserting both None;
  the On/Off pick assert compares picks as now (Off passes no gate).

## Cost per click and derived state
- Runs on each slot before the first routable one, plus that one (it stops at the first close). Daebang: 3 passes
  (slots 14, 13 proven, slot 0 closes). Once a best exists it never runs.
- Size: Seoul has 3,215 tracks (97% one-way) and 9 track ends; a pass is at most about 5,000 entries x 30 layers of
  light states, against 400,000 heavier states per unroutable slot now. Estimate 5-15% of one capped search.
- **Derived state: none.** Storing "unroutable" would need a key of order, pins and track, repaired on every edit;
  recomputing costs one pass per unrouted slot.

## Measured and expected on Seoul
- **Node, master WASM, clicks without a hover:** L14 Yongsan 7.09 s (refused, no room 91:91), L14 Geumjeong 6.79 s and
  L15 Yongsan 7.69 s (LinePath), L14 Daebang 6.62 s (accepted, Daebang after Seoul). L14's stops set slot by slot:
  Daebang and Yongsan between Geumcheon-gu Office and Seoul are refused, matching T-7103.md's three unroutable slots.
- **Not measured: the skip.** Helpers may not copy the sim crate, and Node cannot reach the search; the Rust probe is
  the builder's first step.
- **Expected:** 6 of the 9 capped searches skipped, no pick changed. Daebang's click: 4 searches, 800,000 of 2,679,557
  settled states, about 30% of its 6.56 s native wait if time follows states (2.0 s), 9% (0.6 s) by T-6934's 0.15 s
  per capped search; the passes cost a fraction of that. Yongsan: 2 searches, 15% of its states.

## Stop rules (probe on master first)
- The pass closes on any of the three slots: stop. That slot routes beyond the cap; no exact test can skip it.
- A pass costs over 25% of the searches it replaces: stop and report its state count.
- Any Seoul answer, or any Asia pair's tier, code, issues, runs or path, differs from master's: report.

## What the player sees
Stop clicks where some places on the line can't be reached show up sooner (Seoul: Daebang and Yongsan on line 14).
Every answer stays the same. No new text. Changelog only at 10% or more off one wait: "Adding a stop to a long line
shows up faster".

## Production files
- trainworld/sim/src/track/net/cycle.rs#Pass#can_close (new, about 45 lines; reuses `next`, `stops`, `past_vias`, `cands`, `into_cands`)
- trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track_fresh#split_base (new shared helper)
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7103_unroutable_slot_is_not_searched
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t7103_seoul_slot_probe (temporary)
- trainworld/docs/track-rules.md (E34 Check cell); trainworld/notes/T-7103.md (figures)

## Size
About +70/-10 lines plus the probe. Similar: t6932 (+143/-64, 95 min), t6974 (+251/-127, 58 min). With the master
probe, full suite, one Seoul run and the Asia sweep: **about 75 min**, Gemini Neon. Track rules: 0 rows changed.

VERDICT: buildable
