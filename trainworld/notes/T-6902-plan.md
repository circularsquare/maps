# T-6902 plan: "A" turns trains on both tracks at a terminal

Written against master f9da20e16. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `app/`.
Diagnosis and the probes on her save: notes/anyplat-leeds-2026-12-17.md. One landing, builder Gemini Neon, budget row
"Trip figures, sim".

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
- **Invariant:** an open line's end set to A holds only its station. The router picks the side and the platform track
  (quickest round trip, R100), on exact and normal lines alike.
- **Model:** the A end keeps storing the side it last turned from, for display. Routing stops reading it.
  - `stand_list` already builds each stop's stand from the stored stops and knows each one's index.
  - For the last stop of an open run (not `exact_closed`) with `Pin::Any`, the stand gets no side.
  - `settle_auto` already writes the routed side and place back to an A end and leaves it as Any. So the stored side
    follows the route, and A lights on the side trains now turn from with no new code.
- **Why not simpler:** freeing the side inside `RunStop::stand` alone can't tell an open end from a ring or balloon
  stop. A balloon lap's A stop does need its side: `settle_auto` treats `balloon && Pin::Any` specially. `stand_list`
  has the run, so the test sits there, once.
- **Why not "store no side" (side 2 for an A end):** it needs every display reader to work out the routed side from
  the path, and her save would stay stuck on side 1. With the rule in `stand_list`, her save turns west on its next
  route, and nothing is stored twice.
- **Track rules:** adds 0 rows and removes 0. R93's wording is sharpened (below). It is the only sane reading of
  "any platform", so it is not a new rule; the new wording goes to Anita before launch.
- **Goals:** none made less true. Track 6 ("Anything you pick ... stays as you picked it") holds, because her pick is
  "any": a side change under A is within that pick. A pinned platform still holds its side.

## Changes
1. **runs.rs `stand_list`:** a stop that is the last of an open run (`!exact_closed(exact)`) and has `Pin::Any`
   gets `Stand.side = None`. `RunStop::stand` is unchanged, so one-way stops (`one`) and balloon or ring A stops keep
   their side.
2. **wasm/platforms.rs `open_end`** (finding the end by station):
   - The A row stays on the side the end stop is stored on, which now follows the route.
   - The gate "two or more places" counts the platform tracks reachable from either side (`reachable_places` of
     sides 0 and 1). Today it counts the stored side only, so an end stored on a side that reaches one track gets no
     A even where the other side reaches two.
   - The `places` returned for each side's platform buttons stay per side.
3. **No change** to `plan_click` (it still writes Any on exact lines and Auto on normal ones), `settle_auto`, or the save.
4. **docs/track-rules.md R93:** the new wording, plus `runs.rs` `stand_list` in Code and the new test in Check.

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
- **Balloon ends:** `wasm/balloon_tests.rs` `t5788_balloon_first_stop_stands_at_arrival`, `t6544_end_loop_runs_both_ways`,
  `t6544_end_loop_one_way_track`.
- **Pins and moves:** `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`,
  `wasm/stand_in_tests.rs` `t6669_sister_platform_moves_one_run_and_keeps_picks`, `t6205_real_saves_invariant_every_lit_platform_has_visit`.
- If any of these changes its expected result, stop and ask (CLAUDE.md "A failing test").

## Readers, from a search
- **`Pin::Any`:** runs.rs:107 (`RunStop::stand`, side hold), runs.rs:838 and :859 (`settle_auto` keeps Any),
  save/blocks/late.rs:381 and :444 (save bit 32, read back), wasm/platforms.rs:1141 (`plan_click` writes it).
  Owner: `plan_click` writes it; `settle_auto` keeps it.
- **`Stand.side`:** runs.rs:82 (`stand_on`, the only reader; it rejects a side only where `can_one_stop`). Built only
  by `RunStop::stand` (runs.rs:103), reached through `stand_list` (runs.rs:117).
- **`stand_list` / `run_stands` callers (all get the new rule):** net/cycle.rs:342 (`append_layers`, route search),
  :407, :1310; net/validate.rs:755 (stops only, no exact rows: unaffected), :821; service/build.rs:95; runs.rs:850
  (`settle_auto`); wasm/platforms.rs:609.
- **`.stand()` on a single stop (unaffected; no end context):** runs.rs:264 and :272 (`platform_set`,
  `end_platform_set`, read `pinned` only), wasm/platforms.rs:181 (`platform_passes`), wasm/order_table.rs:54 (Auto stop).
- **Stored side of an end stop:** wasm/platforms.rs:129 (`open_end` row side), :216 (`move_target`), runs.rs:380
  (`matches_plat`), net/cycle.rs:345 (`append_layers` pref, a 0.05 s tie-break only, `AUTO_MOVE_TIE_S`), runs.rs:826
  (`settle_auto` `in_unknown`, departing copy). All read the side `settle_auto` wrote from the route. Owner: `settle_auto`.

## Deletes
- None.

## What the player will see
A line with exact stops on A at an end station turns back where its round trip is quickest, on either side of the
station. At her Regent St, trains arrive from the west, turn at her double crossover and use both platform tracks, and
stop running past the station to turn east of it. The round trip there drops from about 683 s to about 588 s, so the
line needs fewer trains for the same frequency. The A button lights on the side trains now arrive from. Lines on A in
other saves may move their turn the same way where it is quicker. Normal lines don't change (A already worked there).
No new text, no new control. Changelog: one fix item (lines on A at an end station turn back on the quicker side).

## Not asked for
- None. Her task "A shows the platforms it uses, faded, with the stop number" is a separate task, not built here.

## Edit time and derived state
- **Edit time ok:** one index check per stop in `stand_list`, plus one more `reachable_places` call per end in
  `open_end`, only at a line's end station. No whole-world scan, no skipped cache.
- **Derived state:** none new. The A end's stored side is already rewritten from the route by `settle_auto`.

## Production files
- `trainworld/sim/src/track/runs.rs#stand_list`
- `trainworld/sim/src/track/wasm/platforms.rs#open_end`
- `trainworld/sim/src/track/wasm/plats_tests.rs#t6902_any_end_turns_from_the_quicker_side`
- `trainworld/docs/track-rules.md` (row R93)
- Read only: net/cycle.rs, runs.rs `settle_auto`, save/blocks/late.rs, wasm/tests/scenes.rs.

## R93 wording (to Anita before launch)
- Old: "At a turning end with multiple places and arrival buttons, A opens the end to any platform and clicking it lit removes the stop (R22, R67, R71)."
- New: "At a turning end with multiple places and arrival buttons, A opens the end to any platform it can turn at, from either side, and clicking it lit removes the stop (R22, R67, R71)."

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move, so the full suite: her 12-08)
- `node trainworld/checks/held-saves.mjs`: the change reaches loaded lines on A. A route that moves there is an
  accepted change, pinned with its reason, never by re-pinning the baseline.
- `node trainworld/checks/gates.mjs --change fix`
- The orchestrator runs the NYC figure diff at landing, beside it.

## Estimate
- **Similar work:** T-6543 (A itself, +158/-63 lines) took 22.7 min (Astra). T-6825 (an end-turn fix) took 7.5 min
  (Astra) after a 15.5 min Opus plan. T-6669 took 32.1 min (Astra).
- **This change:** about 30 lines of code plus a 40-line test. The full suite and held saves dominate.
- **Neon:** 45-60 min, with Gemini's rebase, WASM queue and continuation overhead.

VERDICT: simplest
edit time ok
derived state: none
visible: exact lines on A turn back on the quicker side; her Regent St turns at her double crossover on both tracks
gaps: R93 wording goes to Anita before launch; held-saves may show other A ends moving, accepted with reasons
