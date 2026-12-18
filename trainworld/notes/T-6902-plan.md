# T-6902 plan: "A" turns trains on both tracks at a terminal

**Call made mid-build, 12-17 19:25 (orchestrator, to t6902):** Opus review PASS (trainworld/notes/T-6902-review.md on master; read it for any minor notes). Now finish: the full suite (agent_cargo.py test --full), agent_cargo.py wasm, node trainworld/checks/held-saves.mjs, the changelog item, docs/track-rules.md R93's Code and Check columns only, gates.mjs --change fix, and report Fate: done. Ask with question.py before changing a test's expected result, loosening a check, or changing a rule.

Written against master f9da20e16. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `app/`.
Diagnosis and the probes on her save: notes/anyplat-leeds-2026-12-17.md. One landing, builder Gemini Neon, budget row
"Trip figures, sim". Revised after Neon's check (notes/T-6902-check.md, PASS WITH FIXES); all its fixes are taken
(see the end).

## What is wrong (from her save)
- Line 3 (exact stops) ends at Regent St, a Terminal, with track carrying on east past it. Its end stop is stored on
  side 1, arriving from the east: trains run past on track 1, turn beyond, come back and stop on track 2 (682.9 s round trip).
- She pressed A on that side. On an exact line A writes `Pin::Any`, and `RunStop::stand` turns `Pin::Any` into a
  fixed arrival side (`Stand.side`). So the router can change the platform but never the side.
- Her double crossover works. With the end moved to side 0 (arriving from the west), the round trip is 587.6 s, and A on
  that side lights with both tracks.
- On a normal line A writes `Pin::Auto`, which fixes no side, so the same button already works there. The two kinds of
  line mean different things by A.

## Simplest model and invariant
- **Invariant:** a stop set to A holds only its station. The router picks the side and the platform track (quickest
  round trip, R100), on exact and normal lines alike.
- **Model:** `RunStop::stand` stops turning `Pin::Any` into a side. Only a stop the player set one-way (`one`) keeps
  a side hold.
  - The A stop keeps storing the side it last turned from, for display. `settle_auto` already writes the routed side
    and place back to it and leaves it as Any.
  - So the stored side follows the route, and A lights on the side trains now turn from with no new code.
- **Why freeing it in `RunStop::stand` is safe** (Neon's check, confirmed in the code):
  - **Rings never keep `Pin::Any`.** `open_end` offers no A on a closed lap that isn't a balloon. `settle_auto` turns
    any Any stop that isn't the last stop of a turning run into Pinned.
  - **The `balloon && Pin::Any` case in `settle_auto`** only keeps a balloon's first copy from being pinned. That
    copy's stand is never read: `append_layers` and `serve_walk` both skip stop 0.
  - **So Any lives only at the last stop of an open run or of a balloon lap.** At a balloon's turning end, normal-line
    A already writes Auto (no side). Dropping the side for Any makes exact and normal A the same at every turning end.
  - The other `.stand()` callers read `pinned` only, or build an Auto or Pinned stop.
- **Why not "store no side" (side 2 for an A end):** it would need every display reader to work out the routed side from
  the path, and her save would stay stuck on side 1. With the stand change, her save turns west on its next route.
- **Track rules:** adds 0 rows, removes 0, and R93's wording stays as it is (the orchestrator's call). Only R93's Code
  column changes.
- **Goals:** none made less true. Track 6 ("Anything you pick ... stays as you picked it") holds, because her pick is
  "any": a side change under A is within that pick. A pinned platform still holds its side through `Stand.pinned`.

## Changes
1. **runs.rs `RunStop::stand`:** `Stand.side` comes from `one` only. The `Pin::Any` part of that condition goes.
2. **wasm/platforms.rs `open_end`:**
   - Keep the `stop.side == side` test in `arrivals`, so the A row stays on the side the end stop is stored on (which
     now follows the route). There is still one A per end, never one per side; `t6543_exact_end_uses_all_turning_room`
     checks that.
   - The gate "two or more places" counts the platform tracks reachable from either side (`reachable_places` of
     sides 0 and 1). Today it counts the stored side only, so an end stored on a side that reaches one track gets no
     A even where the other side reaches two.
   - The `places` returned for each side's platform buttons stay per side.
3. **No change** to `plan_click` (it still writes Any on exact lines and Auto on normal ones), `stand_list`,
   `settle_auto`, or the save.
4. **docs/track-rules.md R93:** the Code column adds `runs.rs` `RunStop::stand`, and the Check column the new test. Its
   wording is unchanged.

## The test (wasm/plats_tests.rs)
- **Fixture:** `scenes::double_line()`. It has her shape: double track running 300 m past East (2700) to an open track
  end (3000), East a Terminal with its scissors on the west side. No save fixture is needed.
- **`t6902_any_end_turns_from_the_quicker_side`:**
  - Set the line exact. Click East's side 1 platform (arriving from the east, turning past the platform at the track
    end), so the end is pinned the way hers was. Read the round trip.
  - Click A on side 1.
  - **Must show:** the end stop's stored side is 0, A is lit on side 0 with both tracks reachable, and the round trip
    is shorter than with the side 1 pin (master's figure for that pin, in the same run).
  - After save and load: the same.
  - Clicking A again removes the stop (R93).
- **Stop rule:** if two tries can't pin `double_line`'s end on side 1 (for example, a 300 m tail too short to turn
  on), stop and report the shape needed. Don't lengthen the scene without asking.

## Tests that must still pass unchanged
- `wasm/plats_tests.rs` `t6543_exact_end_uses_all_turning_room`, `t6543_normal_end_clears_pick_then_removes`,
  `t6543_only_turning_ends_with_extra_room`. The last one shows a ring gets no A; the new gate must keep that.
- **Balloon ends**, now without a side hold on an A closing stop: `wasm/balloon_tests.rs`
  `t5788_balloon_first_stop_stands_at_arrival`, `t6544_end_loop_runs_both_ways`, `t6544_end_loop_one_way_track`.
- **Pins and moves:** `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`,
  `wasm/stand_in_tests.rs` `t6669_sister_platform_moves_one_run_and_keeps_picks`, `t6205_real_saves_invariant_every_lit_platform_has_visit`.
- If any of these changes its expected result, stop and ask (CLAUDE.md "A failing test").

## Readers, from a search
- **`Pin::Any`:** runs.rs:107 (`RunStop::stand`, the side hold this plan removes), runs.rs:838 and :859
  (`settle_auto` keeps Any), save/blocks/late.rs:381 and :444 (save bit 32, read back), wasm/platforms.rs:1141
  (`plan_click` writes it). Owner: `plan_click` writes it; `settle_auto` keeps it.
- **`Stand.side`:** runs.rs:82 (`stand_on`, the only reader; it rejects a side only where `can_one_stop`). Built only
  by `RunStop::stand` (runs.rs:103).
- **Callers that build stands through `stand_list` / `run_stands` (all see the change):** net/cycle.rs:342
  (`append_layers`, route search), :407, :1310; net/validate.rs:755 (stops only, no exact rows: unaffected), :821;
  service/build.rs:95; runs.rs:850 (`settle_auto`); wasm/platforms.rs:609.
- **`.stand()` on a single stop:** runs.rs:264 and :272 (`platform_set`, `end_platform_set`, read `pinned` only),
  wasm/platforms.rs:181 (`platform_passes`, built from a Pinned stop), wasm/order_table.rs:54 (Auto stop); test only:
  wasm/cycle_price_tests.rs:19, wasm/plats_tests.rs:417.
- **Stored side of an end stop:** wasm/platforms.rs:129 (`open_end` row side), :216 (`move_target`), runs.rs:380
  (`matches_plat`), net/cycle.rs:345 (`append_layers` pref, a 0.05 s tie-break only, `AUTO_MOVE_TIE_S`), runs.rs:826
  (`settle_auto` `in_unknown`, departing copy). All read the side `settle_auto` wrote from the route. Owner: `settle_auto`.

## Deletes
- The `|| self.pin == Pin::Any` part of the side condition in `RunStop::stand`.

## What the player will see
A line with exact stops on A at an end station turns back where its round trip is quickest, on either side of the
station. At her Regent St, trains arrive from the west, turn at her double crossover and use both platform tracks, and
stop running past the station to turn east of it. The round trip there drops from about 683 s to about 588 s, so the
line needs fewer trains for the same frequency. The A button lights on the side trains now arrive from. Lines on A in
other saves, balloon ends included, may move their turn the same way where it is quicker. Normal lines don't change
(A already worked there). No new text, no new control. Changelog: one fix item (lines on A at an end station turn back
on the quicker side).

## Not asked for
- None. Her task "A shows the platforms it uses, faded, with the stop number" is a separate task, not built here.

## Edit time and derived state
- **Edit time ok:** one condition fewer in `RunStop::stand`, plus at most one more `reachable_places` call per end in
  `open_end`, only at a line's end station. No whole-world scan, no skipped cache.
- **Derived state:** none new. The A stop's stored side is already rewritten from the route by `settle_auto`.

## Production files
- `trainworld/sim/src/track/runs.rs#RunStop::stand`
- `trainworld/sim/src/track/wasm/platforms.rs#open_end`
- `trainworld/sim/src/track/wasm/plats_tests.rs#t6902_any_end_turns_from_the_quicker_side`
- `trainworld/docs/track-rules.md` (row R93, Code and Check columns only)
- Read only: net/cycle.rs, runs.rs `settle_auto`, save/blocks/late.rs, wasm/tests/scenes.rs.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move, so the full suite: her 12-08)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (held-saves runs on the track WASM)
- `node trainworld/checks/held-saves.mjs`: the change reaches loaded lines on A. A route that moves there is an
  accepted change, pinned with its reason, never by re-pinning the baseline.
- `node trainworld/checks/gates.mjs --change fix`
- The orchestrator runs the NYC figure diff at landing, beside it.

## Neon's check, finding by finding
1. **Simpler exists (drop Any from `RunStop::stand`):** right. Rings never keep Any, and a balloon's first copy's
   stand is never read, so nothing needs Any's side. The fix moves from `stand_list` to `RunStop::stand`.
2. **Done command missing the WASM build:** right. Added before held-saves.
3. **Contradictory `open_end` wording:** right. "Finding the end by station" is gone; `arrivals` keeps its side test.
4. **R93 wording change dropped** (the orchestrator's call): done. Only the Code and Check columns change.
5. **Two test-only `.stand()` callers missing from the readers:** added.

## Estimate
- **Similar work:** T-6543 (A itself, +158/-63 lines) took 22.7 min (Astra). T-6825 (an end-turn fix) took 7.5 min
  (Astra) after a 15.5 min Opus plan. T-6669 took 32.1 min (Astra).
- **This change:** about 20 lines of code plus a 40-line test. The full suite, the WASM build and held saves take
  most of the time.
- **Neon:** 45-60 min, with Gemini's rebase, WASM queue and continuation overhead.

VERDICT: simplest
edit time ok
derived state: none
visible: exact lines on A turn back on the quicker side; her Regent St turns at her double crossover on both tracks
gaps: held-saves may show other A ends moving (balloon ends included), accepted with reasons
