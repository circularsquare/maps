# T-7103 design: prove a stop order unroutable before its capped searches

d7103, 12-19, master ff489b831. Read and Node probe only. Slot numbers are notes/T-7103.md's (candidate order).

## Simplest model
- **A reachability pass over the search's own moves, with costs, turn state and start dropped.** States are (entry,
  layer), each visited once: no heap, no labels, no cap. It asks only whether any closing move exists.
- **Where:** `price_slots`, a slot priced with no best and no `initial` (both searches unbounded). Nothing closes: the
  slot is skipped; else master's searches run unchanged. Open lines only: a loop's lap 1 needs lap 0's answer.
- **Order, so a routable slot ends fast:** depth first, a stack, the deepest layer first, ties by `rest` (the search's
  own straight-line bound), stopping at the first closing move. Stage 1 uses existing-track moves only; a close there
  ends the pass with no candidate built. Stage 2 runs only when stage 1 is exhausted: it goes on from stage 1's
  states, adding candidate steps. A capped pass would also be sound (it skips nothing); none planned.

## Why nothing cheaper is exact (Seoul probe, artifacts/trainworld/scratch/d7103/)
- **Order-free fails:** Daebang after Seoul routes on existing track, so the same stop set closes in some order.
  Slots 13 and 14 fail on order: the train may reverse only at the stop it is aiming for.
- **Per-hop fails:** a new line Geumcheon-gu Office, Yeongdeungpo, Daebang, Seoul routes (crossovers off); L14 fails on
  the whole line (its pin to platform 2 at Geumcheon-gu Office included). A cached network fact would be order-free too.

## Invariant and proof
- **Invariant:** a skipped slot is one where master's route and fallback proposal both return None, so master hits
  `continue`, which touches no best, memo or `skipped`: later slots see the same state, and the pick is master's.
- **Proof, a projection:** map master's state (start, entry, layer, turn state) to (entry, layer). Every step either
  search takes is one the pass allows:
  - turns at the aimed stop, a track end, or a turn point where the stretch can lend; `no_partway` ignored;
  - shunts wherever not at a stop; every stub step and `shunt_out` (both `from_shunt` cases);
  - every candidate the first proposal pass may offer (through, turn, into), none disabled, `mid` ignored, under the
    same room tests (`turn_fits`, `xo_room`), which depend only on the entry;
  - closing onto any start entry. Costs, `ub`, the cap, dominance and the repeat-segment rule only remove steps, so a
  cycle master finds is a path to a closing move in the pass.
- **Same inputs:** built on the slot's split base (`simple_split`, one helper shared with `route_on_track_fresh`) and
  on `unrouted(base)` for the proposal; if their `CycleInput`s differ (tram from the cleared path), both must fail
  to close. A pass that cannot be built skips nothing.
- **Checked in every test:** `price_slots` itself runs under On or Off, never Check, so the assert keys on
  `check_price` (true only on `choose_runs_in`'s Check run): there a skipped slot still runs master's route and
  proposal, asserting both None. The On/Off pick assert compares picks as now (Off passes no gate).

## Cost per click, derived state, Seoul figures
- Runs on each slot before the first routable one, plus that one (stage 1 usually ends it). Daebang: 3 passes. A pass
  is at most about 5,000 entries x 30 layers of light states (Seoul: 3,215 tracks, 97% one-way, 9 track ends),
  against 400,000 heavier states per unroutable slot now: estimate 5-15% of one capped search. **Derived state:
  none**; storing "unroutable" would need a key of order, pins and track, repaired on every edit.
- **Node, master WASM, clicks without a hover:** L14 Yongsan 7.09 s, L14 Geumjeong 6.79 s, L15 Yongsan 7.69 s, L14
  Daebang 6.62 s; L14's stops set slot by slot refuse the three slots T-7103.md names. The skip is not measured (helpers
  may not copy the sim crate): the Rust probe is the builder's first step.
- **Expected:** 6 of 9 capped searches skipped, no pick changed. Daebang: 800,000 of 2,679,557 settled states, 30% of
  its 6.56 s native wait if time follows states (2.0 s), 9% (0.6 s) at 0.15 s per capped search, minus the passes.

## Stop rules (probe on master first)
- The pass closes on any of the three slots: stop. That slot routes beyond the cap; no exact test can skip it.
- A pass costs over 25% of the searches it replaces: stop and report its state count.
- A fast routable click slower than master's in the same run (L15 Yongsan and L14 Geumjeong, seconds and settled
  states), or the builder's one NYC `edit_bench` run slower than master's: report the pass's states per click.
- Any Seoul answer, or any Asia pair's tier, code, issues, runs or path, differs from master's: report.

## Test
`t7103_unroutable_slot_is_not_searched`: Seoul in miniature, a 4-track corridor A-B-C of one-way express and local
pairs, the line A to C pinned to an express platform at A, D with local platforms only between B and C, the only
express-to-local crossover past C. Clicking D: test-only `SLOT_PROVEN` (beside `SLOT_CUTS`) is 1 under On, 0 under Off,
`take_search_counts().0` lower under On, picks equal. No such fixture in 2 runs: stop and report the shape needed.

## Done command
`agent_cargo.py test t7103_seoul_slot_probe -- --ignored --nocapture` on master first, then on the tree; `agent_cargo.py
test --full`; the Asia sweep (asianita-day633, 31 pairs); `node trainworld/checks/gates.mjs --change fix`; the
temporary probe removed. Budget row "Edit speed": one NYC `edit_bench` run asked of the orchestrator.

**Player sees:** stop clicks where some places on the line can't be reached show up sooner (Seoul: Daebang, Yongsan).
No answer changes, no new text; changelog only at 10% off one wait ("Adding a stop to a long line shows up faster").

## Production files and size
- trainworld/sim/src/track/net/cycle.rs#Pass#can_close (new, about 50 lines; reuses `next`, `stops`, `past_vias`, `cands`, `into_cands`)
- trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track_fresh#split_base#SLOT_PROVEN
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7103_unroutable_slot_is_not_searched
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t7103_seoul_slot_probe (temporary)
- trainworld/docs/track-rules.md (E34 Check cell); trainworld/notes/T-7103.md (figures)
- About +80/-10 lines plus probe and fixture (t6932 +143/-64 took 95 min): **about 85 min**, Gemini Neon. Track rules: 0.

VERDICT: buildable
