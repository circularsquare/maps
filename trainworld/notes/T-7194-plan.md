# T-7194 plan: old saves' lines through passing tracks re-route once at load

**Call made mid-build, 12-20 02:24 (orchestrator, to t7194):** Orchestrator: t7128 (T-7128) also edits sim/src/track/save.rs (its BODY_LEVEL and maybe a save-levels file). t7128 keeps it and lands first; you land second. Carry on as planned. Before you report, if t7128 has landed, rebase (node trainworld/checks/agent-tree.mjs rebase t7194; resolved conflicts with agent-tree.mjs continue t7194), keep both changes, and take your save level as the next free one after master's at that point rather than a fixed 104.

**Call made mid-build, 12-20 02:43 (orchestrator, to t7194):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7194-review.md (Opus, PASS with one should-fix). Fix the should-fix (saves.rs, the settle after your picker: check the guard again after settle_net, or derive instead of settling, so no line changes outside the guard), and any other findings it lists that you agree with after checking the code. Then: if t7128 has landed on master, rebase (node trainworld/checks/agent-tree.mjs rebase t7194) and take the next free save level; if not, stay at 104 and say so. Run your full tests (agent_cargo.py test), node trainworld/checks/held-saves.mjs per your plan, gates.mjs --change fix, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule; fix everything else and carry on.

Written 12-20 against master 2f45ab049, read-only. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Nothing was run.

**Cost verdict: small.** The load already has a "line repairs" step for exactly this shape (`reroute_against_ways`,
`stop_every_pass` in wasm/saves.rs): pick lines, route each again on existing track with `CycleInput::on_track`, push
it to `changed`, and the step settles, rewrites runs and puts back any line it made worse (`undo_worse`). This adds one
more picker of about 25 lines, gated on a new save level like T-7118's `MET_PAIRS_LEVEL`. No new state, no rule rows,
no new UI. New saves skip it entirely.

**Slightly broader than her words (9c):** the picker reads passing tracks as track (`passes_beside_track`), so a
passing loop with no station on it is fixed too. The T-7119 tie is the same there; adding a station condition would
be more code for no player reason.

## Simplest model and invariant
- **Invariant: after a load, no rail line runs onto a passing stretch by a turnout's side when the straight move from
  the same track end also runs onto that stretch, unless it stops on that piece.** Saves at the new level already hold
  it, because every route searched since T-7119 does; saves below it get it once on load.
- Stored routes stay the one copy (R32); the load writes the new route once, as an edit would, and the save keeps it.
- Why nothing simpler: re-routing every line at load moves lines nobody touched for unrelated reasons (old router
  choices). Splicing the through track into the stored path would mean rebuilding parts, runs and return by hand,
  which `on_track` already does. A guard keeps the re-route to track choice only: the new route must visit the same
  pieces in the same order and directions as the stored one, or the line keeps its stored route.
- Track rules: **rows added 0, removed 0, rewritten 0.** R32 is about edits; this is a load conversion like the others.

## Changes
- **wasm/saves.rs**
  - New free fn `reroute_off_passing_sides(net, changed)` beside `reroute_against_ways`, same skips as
    `stop_every_pass` (not ok, bus, ferry, exact). For each line, over its stored path and its stored return path:
    a step entering a new piece with 2+ tracks is picked when its move is bent (`moves_from_bent` from the step
    before), a non-bent move from that same entry also lands on that piece, the entered track passes beside another
    (`passes_beside_track`, built track only), and none of the line's stops is anchored on that piece (`anchor_of`).
    A picked line runs `CycleInput::on_track` on a copy of its data; it is set and pushed to `changed` only where that
    closes and the guard holds (same (piece, direction) sequence, consecutive repeats folded, for path and return).
  - `TrackApi::load`: in the "line repairs" step, after `reroute_against_ways` and before `stop_every_pass`, call it
    when `level < save::THROUGH_TRACK_LEVEL`. Everything after (settle, `write_cycle_runs`, `undo_worse`, relay) is
    the existing handling of `changed`.
- **save.rs**: `THROUGH_TRACK_LEVEL` (104 once the file below exists), a doc comment in the style of
  `MET_PAIRS_LEVEL`'s, and its `const _: () = assert!(LEVEL >= ..)`.
- **trainworld/sim/save-levels/T-7194.level**: one line, "Lines through passing tracks that take the side track
  without stopping are routed again once on load (no new bytes)."
- **wasm/mend.rs** `lines_before_repairs` doc comment names the new repair too.
- **trainworld/docs/track-and-service.md**, Passing tracks bullet, after "trains keep the straight track": a save from
  before this has each line that takes a passing stretch's side track without stopping there routed again once on load.

## Readers, from a search
- `moves_from_bent` (owner compile.rs:1055): net/cycle.rs:795; tests oneleg_tests.rs:337-338, passloop_tests.rs:481,
  :483, :529, :531. Read only; unchanged.
- `passes_beside_track` (owner compile.rs:1098): compile.rs:1092 (`passes_beside`), passing.rs:149. Read only.
- `anchor_of` (owner net/stations.rs:482). Read only.
- `CycleInput::on_track` (owner net/cycle.rs:277): production callers passing.rs:229, wasm/crossovers.rs:1137,
  wasm/mend.rs:302, wasm/saves.rs:71, world/load.rs:113, :274, :295, :342, :840. Unchanged; one more caller.
- The load's `changed` list (owner `TrackApi::load`, wasm/saves.rs:218): saves.rs:219-220 (writers), :221-240
  (settle, `write_cycle_runs`, `undo_worse` from `lines_before_repairs` at :217), :245 into `relay_load_lines`
  (wasm/mend.rs:189).
- Level gates of the same kind: save.rs:473-474 (`MET_PAIRS_LEVEL`), read at wasm/saves.rs:263 and
  wasm/mend_tests.rs:1443, :1474. The new constant is read only at the new gate and its assert.
- checks/held-saves.mjs:17-18, :28: a `save-levels/` file or `save::...LEVEL` in the diff makes the landing run
  held-saves.

## Deletes
- Nothing. The repair is one more conversion; it can go when saves below 104 no longer need to load as they ran.

## What the player will see
Opening a game saved before this update, an express that ran on a passing station's side track without stopping
there moves to the straight through track, so the local stopping there waits on the passing track and the express
gets by, as on a line drawn today. Only that track choice changes: the line keeps its stops, its pieces and its
trains. Lines that stop at the station, lines with picked tracks (exact lines) and games saved from this update on
are left as they are. No new text or control. Changelog (builder adds), area trains, `--fix`: "Lines in older saves
also keep to the through track at stations with passing tracks." `--note "extends T-7119"`.

## Not asked for
1. Should the save update card list the lines moved to the through track, as it lists lines that stopped? I'd skip it.

## Goals
No goal gets less true. Track 6 holds: exact lines and vias are kept (`on_track` keeps vias), and a line that doesn't
stop at a station has no picked platform there. Performance 2 (loading within 20% of 0.4.7): the work runs once per
old save; see below.

## Edit time and load time
- Edit time: none. Nothing runs outside a load below level 104.
- Load time, scan: one pass over every rail line's stored entries, calling `moves_from_bent` only where a step enters a
  2+ track piece. Milliseconds on NYC; on the Asia stress save a fraction of a second at most.
- Load time, repair: one `on_track` search per picked line (only expresses that take a side track), then the step's
  existing settle and relay, which already run whenever any load repair changes a line. Paid once; the next save is
  at 104 and skips it.

## Derived state
None. The new route is stored like any edit's; nothing must be kept in sync.

## Production files
- trainworld/sim/src/track/wasm/saves.rs#reroute_off_passing_sides#load
- trainworld/sim/src/track/save.rs#THROUGH_TRACK_LEVEL
- trainworld/sim/save-levels/T-7194.level
- trainworld/sim/src/track/wasm/mend.rs#lines_before_repairs
- trainworld/sim/src/track/wasm/passloop_tests.rs#t7194_old_express_moves_to_the_through_track
- trainworld/docs/track-and-service.md

## Tests and done command
- **wasm/passloop_tests.rs** `t7194_old_express_moves_to_the_through_track`, on T-7119's scene (`straight_on` with
  `api_rich_side`, A 500, B 4000, C 7500, passing tracks bought at B, Local A-B-C and Express A-C, constructed), right-
  and left-hand. Make the old-save shape: set the express's stored path and return to the local's (the side track at
  B) through `set_line`. Then save; load with `set_load_level(save::MET_PAIRS_LEVEL)` and load again at the current
  level. Must show: below 104, the express enters B with no bent move in both runs (T-7119's assert), its stops and
  its (piece, direction) sequence are unchanged, and the local's paths are unchanged; at the current level the forced
  side-track path stays as saved. Old saves test only conversion (trainworld/CLAUDE.md), so no edit is tested here.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7194 -- --nocapture`, then `... test --full`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs
  --new <tree>/trainworld/app/src/wasm/track` (load path changes; no rail length may change).
- `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim": the orchestrator's NYC figure diff at
  landing; it moves only if NYC has an express on a side track.
- **Stop and report** if held-saves shows rail length changed or any change other than a line's track inside a passing
  stretch (save, line, pieces). Lines that only moved to the through track are listed for the orchestrator to pin with
  "T-7194: moved to the through track"; the worker doesn't pin.
- **Stop and report** if `set_line` refuses the forced path in the test (the scene can't hold the old shape).
- **Stop and ask** before changing any existing test's expected result.

## Estimate
- About 30 lines of code, a 60-line test, a level file and one docs sentence.
- Similar: T-7118 landing 2 (load heal at a new level, +27/-23, fixture test) took 63 min launch to landing
  (launches.jsonl:1760, landings.jsonl:1258); T-7119 (+32/-7, router tie and scene test) took about 100 min
  (launches.jsonl:1764, landings.jsonl:1260).
- **60-75 min, Gemini Neon**, including the WASM build and one held-saves run.

VERDICT: simplest

## Plan check fixes (notes/T-7194-check.md, build these)
- **Out of the relay.** The picked lines do not join `changed` / `routed`, since `relay_load_lines` -> `mend_one` -> `lay_line` can lay crossovers and rewrite runs past the guard. The picker runs after `pair_met_ends`, right before `rebuild_service`, with its own moved list, then `settle_net` and `undo_worse` when that list is non-empty. That also puts it after `stop_every_pass` and the old-join pairing.
- **No no-op moves.** A picked line whose new path and return equal the stored ones is not set or listed.
