# T-6671 plan: the quickest round trip picks where a turnback goes (candidate 11; R80 + R83 become one row)

**Call made mid-build, 12-15 21:08 (orchestrator, to t6671):** Opus review: artifacts/trainworld/review/T-6671-opus-review.md (PASS WITH FINDINGS). Mid-build call (orch 20): (a) far_cand's loop is a hand copy of spot_on_side_ex's walk and has drifted from it four times; make it one walk function on Network that both callers use, each with its own spot test, so the proposer prices every spot the placer takes, crossover host pieces included (finding 2); (b) add a node-station copy of the t6390 scene as a test of past_platform_start (finding 1); (c) the start step steps with the same pairing every later step uses (nit 3). Then check the review's question 3: why L36 at Shihoro now turns past the platform instead of before it (print its first-round candidates at node 619), and give L91's -54 km its own reason. The 4 mend-order cascades are not this task's to fix (a rule change for Anita); report them as they come out after (a). Then agent_cargo.py test --full, held-saves.mjs, gates, and report with the pin list split as before. A failing test: fix your own code; ask before you change any expected result.

**Call made mid-build, 12-15 22:13 (orchestrator, to t6671):** One item left, from my mid-build call: print L36's first-round turnback candidates at Shihoro (node 619) on trainsworld-game-day-324.save, in your tree and, from the same code path, what master's would be. Use temporary prints, then remove them so production code is back to your green state, and rerun agent_cargo.py check (no full rerun needed if only prints were added and removed). Answer: which candidates the before-the-platform side offers and why it isn't taken (no room on the arriving part, price, or something this change did). If this change wrongly drops a before-side spot, say so and fix it in this run. Write the answer in notes/T-6671.md and report with Fate: done; the 63 pins are the orchestrator's.

Written 12-15 against master as of 2f0b4ffee (read, not run). Paths are under `trainworld/sim/src/track/` unless they
start with `docs/`. A removal: no new control; one small widening of where a past-the-platform turnback may go,
within what the proposal's rule says ("up to 450 m along the line's own tracks, on either side").

## What the code does today (why this is mostly a fold)
- The proposer already prices both kinds side by side: `net/propose.rs` `build_cands` offers, for a turn at a stop,
  the crossover before the platform and `far_cand`'s crossover past it, and the router takes the cheaper. Past costs
  the run past and back plus the reversal (about 25 s and up), before costs only its S, so before wins wherever a
  candidate before exists and the placer lays it. **R83's "only when none fits before the station" is that price, not
  a gate**: there is no code that checks it.
- What differs is the **walk** that says where a spot may be:
  - before the platform, the placer walks up to 450 m (`THROAT_MAX_M`) through the throat, past merges, and past
    junctions along the line's own path (`lay_turn` with `[Walk::Throat, Walk::PastMerge, Walk::PastJunction]`, R80);
  - past the platform, `far_cand` walks with `track_step(.., Through::Plain)`, which stops at an existing crossover
    or merge and has no 450 m cap, and the placer walks `Walk::Throat` only, capped at 450 m. The two can disagree:
    a spot `far_cand` priced 600 m out is refused by the placer, and a crossover just past the platform ends the
    proposer's walk while the placer's `pair_on` steps past it.
  - Where the walk starts past the platform is worked out twice, the same way: `far_cand`'s opening `match` and
    `wasm/turns.rs` `far_start`.

## Simplest model and invariant
- **Invariant: on each side of the platform one walk lists where a turnback may go: along the line's own tracks,
  within 450 m of the platform's end. The proposer and the placer use the same walk, and the router's seconds pick
  the side.**
  - Past the platform the walk is `Walk::Throat` then `Walk::PastMerge` (`pair_walk.rs`). `Walk::PastJunction` needs
    the line's own path beyond the branch, and past an end the line has none, so it stops at a junction there.
  - One start: `Network::past_platform_start` (new, in `shunt.rs` beside `far_turn_run`), returning the piece, the end
    it runs toward, the chainage and the slots. `far_cand` and `far_start` both call it.
  - `far_cand` walks with `Walk::step` and stops at 450 m from the platform's end, as `spot_on_side_ex` does, and
    skips what the placer skips (crossover host pieces, spots `far_turn_run` refuses).
  - The price formula and `far_turn_run` (how far the train runs past before reversing) are unchanged.
- **Why nothing simpler:** a docs-only fold would leave a row the code does not quite keep (past-side spots beyond
  450 m priced and then refused; spots past an existing crossover never offered). Storing the placer's exact spot on
  the `Candidate` (so the placer never walks again) is the store-once version of this, but it is a second landing:
  the before-side candidate is priced at the part start today and the placer picks its spot later, and that is not
  wrong in seconds (where on the approach the train changes track costs nothing extra). Not needed for the rule.
- **Rows:** removes R80 and R83, adds one. Net -1.

## Track rules (approved at planning)
- **R80** removed. **R83** removed.
- **New row** (in R80's place in "Turnbacks and auto-laid crossovers"; it can take id R80):
  "A line's turnback crossover goes on its own tracks within 450 m before or past its platform, where its round trip
  is quickest." (22 words, no condition)
  Code: `net/propose.rs` `build_cands`, `far_cand`; `shunt.rs` `past_platform_start`, `far_turn_run`; `pair_walk.rs`
  `Walk`; `wasm/turns.rs` `lay_candidate`, `lay_turn`, `far_start`; `wasm/crossovers.rs` `spot_on_side_ex`; `throat.rs`
  `throat`. Check: `wasm/turns_tests.rs` `t6323_a_line_turns_back_past_short_passing_tracks`,
  `t6313_a_line_turns_back_past_a_junction`, `t6390_a_line_turns_back_past_the_platform`,
  `t6671_a_turnback_past_the_platform_steps_past_a_crossover`.
- The detail R80 carried ("past branches other than a single track branching off") stays in track-and-service.md, the
  page the rows summarise; "its own tracks" says it in the row.

## Changes
- **shunt.rs:** new `Network::past_platform_start(n, e, dir, slots)`: the body of `far_cand`'s opening `match` (the
  anchor case, else one step off the station's node), using `Walk::Throat` for the step.
- **net/propose.rs `far_cand`:** start from `past_platform_start`; step with `Walk::PastMerge` alone (it tries
  `pair_on`, the Throat step, first). The two `track_step(.., Through::Plain)` pairs go. The platform-node and
  `turn_end` stops stay. The loop body follows `spot_on_side_ex`, so the proposer prices only spots the placer takes:
  - a crossover host piece (`is_crossover_host`) is walked past, never priced (the placer lays no plain S on one);
  - the S width (`gap`) is worked out on each piece from that piece's `slots`, since a step past a merge renumbers
    them (today it is worked out once before the loop);
  - where `far_turn_run` gives None for a spot (an existing crossover or cut too close beyond it), the walk goes on
    to the next piece instead of the whole `far_cand` giving None, as the placer's `valid_in` refuses that span and
    looks further;
  - the 450 m cap is on the S's near end, as the placer's `near_limit` is: a piece is priced only while the distance
    walked to its start is at most `THROAT_MAX_M`, and the walk stops once it passes that.
- **wasm/turns.rs:** `far_start` becomes a call to `past_platform_start` with `need`'s fields. In `lay_candidate`'s far
  branch the walk list is `&walks[..2]` (Throat, PastMerge), the same two `far_cand` uses.
- **docs:** track-rules.md as above; track-and-service.md "Crossovers" (:461-462): the two sentences become one
  paragraph on the one walk and the price, keeping the branch detail.

## Readers, from a search
| Thing | Defined | Readers | Owner |
|---|---|---|---|
| `far_cand` | net/propose.rs:161 | propose.rs:153 `build_cands` | propose.rs |
| far-side `track_step(Through::Plain)` | net/propose.rs:172-173, :209-210 | `far_cand` only (go) | - |
| `far_start` | wasm/turns.rs:321 | turns.rs:286 `lay_candidate` | turns.rs, through `past_platform_start` |
| `Walk` | pair_walk.rs:30 | turns.rs:280 (near list), :286 (far slice), :648 `ensure_terminal_scissors`; crossovers.rs:1401 `spot_on_side_ex` | pair_walk.rs |
| `spot_on_side_ex` | wasm/crossovers.rs:1359 | turns.rs:355 `lay_turn` | crossovers.rs (unchanged) |
| `lay_turn` | wasm/turns.rs:337 | turns.rs:295, :648 | turns.rs (unchanged) |
| `far_turn_run` | shunt.rs:42 | propose.rs:197 (its `?` becomes "walk on"), crossovers.rs:1275, turns.rs:20 | shunt.rs (unchanged) |
| `is_crossover_host` | compile.rs:838 | crossovers.rs:1379 `spot_on_side_ex`; new: propose.rs `far_cand` | unchanged |
| `THROAT_MAX_M` | throat.rs:29 | crossovers.rs:565, :1373; stubturn.rs:70, :265, :321; throat.rs:93, :125, :145; new: propose.rs `far_cand` | throat.rs |

## Deletes
- `far_cand`'s own opening `match` and its `Through::Plain` steps; `far_start`'s copy of the same start.
- Rows R80 and R83.

## What the player will see
1. She ends a line at a station on double track. Where a turnback fits before the platform, it goes there, as now:
   that is the quicker round trip nearly always, because turning past the platform adds the run past and back.
2. Where nothing fits before, the turnback goes past the platform, as now (T-6390). New: it may now go past an
   existing crossover or a merge just beyond the platform, where today the game said "No room for crossovers".
3. A turnback past the platform never goes more than 450 m beyond it (today the proposer could price one farther,
   which the placer then refused).
No new player text. Changelog (track, `--fix`): "A line ending where no turnback fits before the station can now turn
back past an existing crossover beyond it."

## Edit time and derived state
- **Edit time ok:** `far_cand` now stops at 450 m where it had no cap, so it walks less on long plain track; past a
  merge it may try one more piece. It runs once per turn candidate in the router (`cands` caches per pass), as now.
- **Derived state: none.**

## Production files
- sim/src/track/shunt.rs#past_platform_start
- sim/src/track/net/propose.rs#far_cand
- sim/src/track/wasm/turns.rs#far_start#lay_candidate
- sim/src/track/wasm/turns_tests.rs#t6671_a_turnback_past_the_platform_steps_past_a_crossover
- docs/track-rules.md; docs/track-and-service.md

## Tests and done command
- **New, shown failing on master first (about 10 min):** `t6671_a_turnback_past_the_platform_steps_past_a_crossover`
  in turns_tests.rs, copying `t6390_a_line_turns_back_past_the_platform`'s scene and adding a manual crossover laid
  about 30 m past the platform between the two tracks. On master the stop edit is refused (No room for crossovers);
  after, the line runs, turning back past that crossover within 450 m of the platform, with the new S on plain
  track beyond the crossover's host piece (not on it), and the proposer's priced piece is the one the placer lays on.
- **Unchanged guards:** t6390, t6323, t6313, `reach_tests.rs` `t6410_lengthen_turns_past_the_platform` and the rest of
  turns_tests.rs and crossover_tests.rs. A test whose turnback moves sides: stop and report it with the seconds of both.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes change), then
  `node trainworld/checks/gates.mjs --change refactor`. The orchestrator's NYC figure diff at landing should show no
  line moving (old lines keep their crossovers).

## Plan check answers
- "450 m cap alignment" (require the whole S inside 450 m): not taken. The placer caps the S's near end, not its far
  end (`spot_on_side_ex` passes `near_limit`; `spot_on_piece_ex`'s `valid_in` refuses only a near end past it), so
  requiring the whole S inside 450 m would make the proposer stricter than the placer. The plan caps the near end.

## Estimate and builder
- Similar: T-6390 (far_cand and the placer's far branch, +144/-74) landed about 75 min after launch. This is smaller in
  code but has the master-first test and the placer-matching loop (host skip, per-piece S width, walk on past a
  refused run): **about 80 min**. Builder: Gemini Neon.
- Overlap: T-6667 edits wasm/turns.rs `ensure_terminal_scissors`, T-6666 `drop_auto_crossover`, T-6668 `try_turns`:
  same file, other functions (a rebase only). docs/track-rules.md is shared with T-6665..T-6670 (other rows).

VERDICT: simplest
edit time ok
derived state: none
visible: as asked; past-the-platform turnbacks may also step past an existing crossover or merge (inside the proposal's "along its own tracks", no question)
