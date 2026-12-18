# T-6965 plan: her Leeds line on A still uses one Regent St platform

Written against master 34d2ef4fa (T-6902 b02a28b3a and T-6901 9c8a89162 both in, both on 8800). Paths are under
`trainworld/sim/src/track/` unless they start with `docs/` or `sim/`. Read only: nothing was run. Save:
`artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save` (written 12-17 18:38, before T-6902; the only Leeds save
she has, so it is what 8800 loads). One landing, builder **Gemini Neon**, budget row "Trip figures, sim".

## Verdict on the question
**A bug left by T-6902, not a routing bug and not a rule gap.** Both platforms is what the rules give; her save keeps a
route stored before T-6902, and nothing ever routes it again.

- **Why runs_on is true at Regent St.** Run 1's end copy is stored on side 1 (arriving from the east). The stored cycle
  runs east past the platform on track 1, reverses partway on the tail east of the station (endTurns [21], a reversal
  inside run 1, not at a stop), comes back west and stops on track 2. Run 0 then leaves west with no reversal at Regent
  St, so `LineSvc::runs_on(1)` (service.rs: run 1's last segment and run 0's first don't turn back) is true. Not a loop.
  `build_on` then marks run 1 as carrying on (one place), `terminal_alt_ends` skips it, and the inspector and T-6901's
  faded marks show track 2 only. All three read the stored route correctly.
- **Why T-6902 didn't move it.** T-6902 freed an A end's side for the next route (`RunStop::stand`). Its plan said "her
  save turns west on its next route"; none comes:
  - on load, `TrackWorld::settle_lines` (world/load.rs) routes an exact line again only when `stops_off_path`; the old
    path still serves every stop (side 1 is still a legal stand), so it stays;
  - R32 keeps the stored cycle of every line an edit didn't touch; docs/track-and-service.md: "A pick steers only a
    fresh route (a stop edit, a reroute)";
  - she can't ask again: A is already lit there, and clicking a lit A removes the stop (R93).
- **What the rules give once the line is routed.** R93 (A opens the end to any platform; T-6902 reads it as either
  side), R21 and R100 (one router, quickest round trip with the turnaround): turning at her west crossover is 587.6 s
  against 682.9 s now (notes/anyplat-leeds-2026-12-17.md). E30 and E7 (a turn opened to any platform at a Terminal takes
  every platform track), D2 (her scissors are on the new arrival side). So: both tracks, no running past.
- **Rule tension, settled without a row.** R32 and the old-saves habit (a save loads as it was) are about lines nobody
  asked to change. Here the A stop is her act (precedence 1), and T-6902 changed what that stored act means. Saves
  written before a change to a stored pick's meaning get a one-time conversion, as `ONES_LEVEL` (T-6029) and
  `OLD_CYCLES` / `far_end_lines` already do. Held-saves pins any moved route with its reason (docs/orchestrator/landing.md).
- **Today, with no build:** in Edit stops on Line 3, click Regent St's west-arrival platform, then click A there. That
  routes the line again: both tracks, about 95 s off the round trip.

## Simplest model and invariant
- **Invariant:** a line's stored cycle is one the router could return for its stored picks under the current meaning of
  those picks. Today that holds for every line except exact lines with an A end saved before T-6902, where A still held
  the arrival side.
- **Model:** one-time load conversion. A save below a new level has each exact rail line holding a `Pin::Any` stop routed
  once on existing track (`write_cycle_runs` with `force`, the same writer edits and load repairs use), then kept only
  if no more broken and every Pinned stop unchanged (`undo_worse`). Nothing new is stored; the new level just means
  "A ends were saved under T-6902's meaning".
- **Why nothing simpler:** routing on every load breaks R32 and costs whole-save work per load (Performance 2).
  Changing what `runs_on` or `terminal_alt_ends` read would paint two platforms over a route that uses one (a second
  copy of the truth). Leaving it means every pre-T-6902 save with an A end keeps the slow route until the player happens
  to re-pick it, with no hint why.
- **Why existing track only:** laying a crossover while loading would put new track in her save (Track 1). The A click
  itself prices new crossovers; the conversion doesn't. Where no better route exists on existing track the line keeps its
  stored one (write_cycle_runs returns the same cycle).
- **Selector:** `Pin::Any` lives only at the last stop of an open run or a balloon lap (T-6902 plan, checked in
  `settle_auto`), and only exact lines write it (`plan_click`). So "exact line with any `Pin::Any` stop" is exact.
- **Track rules:** adds 0 rows, removes 0. R93's Code column adds `wasm/mend.rs` `old_any_end_lines`; its Check column
  adds the new test.
- **Goals:** none made less true. No refusal or rollback a player meets. Track 6 holds: Pinned stops are guarded by
  `undo_worse`, and an A pick is "any". Track 1 holds: no track laid. Performance 2: only old saves, only lines with an A
  end, one route each.

## Changes
1. **sim/save-levels/T-6965.level** (new): one line, "A ends stored under T-6902's meaning (no new bytes); older saves
   route exact lines with an A end once on load". Level goes 100 to 101.
2. **save.rs:** `ANY_SIDE_LEVEL` beside `ONES_LEVEL`, a doc line naming T-6965 and `old_any_end_lines`, and the
   `LEVEL >=` const assert the neighbours have.
3. **wasm/mend.rs:** `old_any_end_lines(&self) -> Vec<u32>`: rail lines that are `line_ok`, not broken, exact, with a
   path, holding a `Pin::Any` stop in either run. Shaped like `far_end_lines`.
4. **wasm/saves.rs `TrackApi::load`**, in the "line repairs" step after `stop_every_pass` and before the
   `if !changed.is_empty()` block: when `level < save::ANY_SIDE_LEVEL`, call `write_cycle_runs(l, true, None)` for each
   of `old_any_end_lines()` and push each rewritten line onto `changed`, so the existing `settle_net` and `undo_worse`
   guard cover it (`was` is taken before; that block's own `write_cycle_runs(l, false, None)` skips them, their runs
   joining).
5. **docs/track-and-service.md**, the exact-stops paragraph: "an end set to A ... keeps only its station and arrival
   side (R24)" is stale since T-6902. Rewrite to "keeps only its station; the route picks the side and platform track",
   plus one sentence: saves before level 101 route such lines once on load.
6. **docs/track-rules.md R93:** Code and Check columns only.

## Readers, from a search
- **`Pin::Any`** (owner: `plan_click` writes, `settle_auto` keeps): runs.rs:822, :843 (`settle_auto`);
  save/blocks/late.rs:381, :444 (LRS1 flag 32); wasm/platforms.rs:1147 (`plan_click`). The new selector reads it.
- **`write_cycle_runs`** (owner wasm/turns.rs:629): crossovers.rs:1597, saves.rs:230, turns.rs:692, :714, :719. Adds
  one caller, unchanged.
- **`undo_worse` / `lines_before_repairs`** (owner wasm/mend.rs:271, :278): saves.rs:217, :235. Unchanged.
- **Load-time level gates** (owner save.rs): saves.rs:180, :213, :246, :260; save/decode.rs:58-69; late.rs:472. The new
  gate sits with saves.rs:246's `OLD_CYCLES` relay. `LEVEL` comes from `sim/save-levels/` (save.rs:431; save/tests.rs:169
  checks the app takes the same number).
- **What the converted line's stored runs feed** (owner `settle_auto` via `CycleInput::on_track_with`): `LineSvc::runs_on`
  (service.rs:503; readers service/build.rs:525, wasm/crossovers.rs:1479, wasm/runrows.rs:89, :92), `terminal_alt_ends`
  (crossovers.rs:1455; readers platpic.rs:538, polylines.rs:611, platforms.rs `line_platforms`), `open_end` (A row side).
  All read the stored route; none changes.

## Deletes
- None. (Doc: the stale "and arrival side" clause in docs/track-and-service.md.)

## What the player will see
Opening a save made before 12-18 with an exact line set to A at an end station: the line turns back where its round trip
is quickest, on either side of the station. In her Leeds save, Line 3 stops running past Regent St; trains arrive from
the west, turn at her double crossover and use both platform tracks, the map and the station inspector show Line 3 on
both, and Edit stops shows both faded with the stop number. The round trip drops by about 95 s, so the same trains run a
little more often. Other lines don't move. No new text, no new control. Changelog: one fix item (lines area): lines set
to A in older saves now turn back on the quicker side, as new ones do.

## Not asked for
- Clicking a lit A routes the end again instead of removing it? Today the only way to "re-ask A" is a platform click
  then A. Changes R93; not built.
- The same once-on-load routing whenever a future change alters what a stored pick means: a landing checklist item in
  docs/orchestrator/landing.md ("a change to a stored pick's meaning ships its conversion")? An idea for the orchestrator,
  not a game change.

## Edit time and derived state
- **Edit time ok.** No edit or preview changes. Load: only saves below level 101, one existing-track route per exact line
  with an A end (a handful at most), inside the existing repairs step. No whole-world scan in a loop, no skipped cache.
- **Derived state: none.** The route is written once through the normal writer; the level marks the meaning.

## Production files
- `trainworld/sim/save-levels/T-6965.level`
- `trainworld/sim/src/track/save.rs#ANY_SIDE_LEVEL`
- `trainworld/sim/src/track/wasm/mend.rs#old_any_end_lines`
- `trainworld/sim/src/track/wasm/saves.rs#TrackApi::load`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6965_her_leeds_any_end_turns_on_both_tracks`
- `trainworld/sim/src/track/wasm/plats_tests.rs#t6965_old_any_end_routes_once_on_load`
- `trainworld/docs/track-and-service.md` (exact-stops paragraph), `trainworld/docs/track-rules.md` (R93 Code, Check)
- Read only: wasm/turns.rs `write_cycle_runs`, runs.rs `settle_auto`, wasm/crossovers.rs `terminal_alt_ends`.

## Tests, fixture, done command
- **`t6965_old_any_end_routes_once_on_load`** (plats_tests.rs), fixture `scenes::double_line()` with the east-tail
  crossover T-6902's test lays. Pin East on side 1 (round trip read), then set that end stop's pin to Any directly in
  the runs without routing (the shape an old save holds), save. Must show:
  - loaded at level 100: the end is now stored on side 0, `terminal_alt_ends` has an entry at East, and the round trip
    is shorter than the side-1 figure from the same run;
  - loaded at level 101: the route is the saved one (side 1), unchanged;
  - a line with no A end in the same save keeps its stored path at both levels.
- **`t6965_her_leeds_any_end_turns_on_both_tracks`** (mend_tests.rs, `#[ignore]`, real save, the `t6825_her_berlin_end_at_turn`
  pattern with `save_net` and `set_load_level`): Line 3's Regent St end on side 0, `runs_on` false there, a
  `terminal_alt_ends` entry for Regent St (node 15), round trip below the stored one.
- **Stop rule:** if the forced route on her save still runs past Regent St (runs_on true), the cause is in the router,
  not stale state: stop and report the two round trips. Don't change the scene or the save.
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move on load)
  - the ignored Leeds test by name
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/held-saves.mjs`: any held save with an exact A end may move; pin each with "T-6965: A end
    saved before T-6902 routed once", never re-pin the baseline
  - `node trainworld/checks/gates.mjs --change fix`
- The orchestrator runs the NYC figure diff at landing, beside it (NYC likely has no exact A end: expect no change).

## Estimate
- **Similar work:** T-6902 (6 lines + test, Neon, full suite, WASM, held-saves) launched 00:04 and landed 03:54 with
  review; T-6668 (old-save load change, Astra) 16.3 min; T-6825 7.5 min (Astra).
- **This change:** about 25 lines of Rust, a level file, two tests, two doc edits; the full suite, WASM and held-saves
  take most of it.
- **Neon: 50-70 min**, with Gemini's rebase, WASM queue and continuation overhead.

VERDICT: simplest
edit time ok
derived state: none
visible: her Leeds Line 3 turns at her west crossover on both Regent St tracks after load; other old A ends may move the same way
gaps: held-saves may show other A ends moving, accepted with reasons; until it lands, her fix is a platform click then A
