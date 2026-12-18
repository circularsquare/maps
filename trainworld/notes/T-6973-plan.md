# T-6973 plan: A at Leeds Regent St still turns on one track

**Call made mid-build, 12-18 12:12 (orchestrator, to t6973):** review findings: artifacts/trainworld/claude-reviews/t6973-review.md (FIX - 3). Mid-build call on finding 1 (PLAN CHANGE): not in this task. Placement's fan step (PastJunction(Some(line))) choosing pairs by a different rule than pair_through_joint is not a regression and goes to T-7000 (one owner for which platforms a turning end uses); do not change placement here. Fix findings 2 and 3, then run your full tests (agent_cargo.py test --full, since this moves which turnbacks are found), add the D2 Code/Check entries to docs/track-rules.md if t6609 has landed (else name them in your report for the orchestrator), changelog, gates --change fix, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-18 12:25 (orchestrator, to t6973):** T-6609 has landed (c48ee3763, the track rules trim). Rebase your tree (node trainworld/checks/agent-tree.mjs rebase t6973; resolve with agent-tree.mjs continue t6973), add your two tests to row D2's Check column in docs/track-rules.md, rerun gates --change fix, and report. No other changes.

Written against master ddffc18e1 by p6973, read only (nothing run). Diagnosis: notes/T-6973-diagnosis.md (Neon, on her
save). Paths are under `trainworld/sim/src/track/` unless they start with `docs/`. One landing, builder **Gemini Neon**,
budget row "Trip figures, sim" (with `--full`: placement of D2 scissors can move). **Starts after T-6934** (it edits
`pair_walk.rs` and `wasm/crossovers.rs`, both T-6934's). Touches nothing of T-6955's (`compile.rs`, `wasm/polylines.rs`).

## What is wrong, in one line
Routing is right (587.65 s, turns at her west double crossover). The **one walk that finds a Terminal's scissors**,
`crossover_on_side_info_net`, steps with `pair_on`, which refuses a track with two partners. 32 m west of Regent St each
of the two tracks splits in two onto a 4-track piece (node 20: slot 0 to 0 and 1, slot 1 to 2 and 3), so the walk stops
before her legs 29 and 46 (joining slots 1 and 2, 52-110 m out). `terminal_alt_ends` then drops Regent St, and the map,
station picture and Edit stops show track 0 only, while capacity (2 places) and the train bays already use both.

## Simplest model and invariant
- **Invariant:** the scissors finder follows the line's pair of tracks across any plain joint where the track count
  changes, inside the throat (R80's 450 m), so every existing arrival-side scissors there is found by every reader.
- **Model:** one new pair step in `pair_walk.rs`, used by the finder and by `terminal_alt_ends`' Step A in place of
  `pair_on`:
  - `pair_past_merge` as it is (unique partners, or a narrowing joint), else
  - **at a widening fan** (`plain_joint_other` has more tracks), `connected_pair` keeping only targets that are lateral
    neighbours (slot index 1 apart) of a target of the other track on the same piece. Her fan: {0,1} and {2,3} leave
    exactly (1,2). Where the rule leaves not exactly one each, the step fails, as today.
- **Why this, and not the route.** The brief asked whether the lookup could ask the question placement and routing
  already answer. Placement already asks it with this same function (`throat_crossover`, `ensure_terminal_scissors`,
  `line_scissors`, `lay_turn`'s mate all call `crossover_on_side_info_net`), so the drawing isn't a second walk; the
  shared walk is what's broken, and placement misses her scissors too. The route can't replace it: it crosses only
  leg 29. Leg 46 and the alt track across the fan are on no route, so reading them off the route needs its own walk
  from it, a second finder that could disagree with placement's. Routing's path search names no scissors.
- **Why not the diagnosis's fallback as written** (branching over pairs, or preferring the arrival path): a route input
  makes the finder depend on which route was stored, and branching adds a search. The neighbour rule is deterministic,
  reuses `connected_pair` (already the fan machinery of `pair_past_junction`), and needs no route.
- **Placement's own walk (`Walk::Throat`, used to pick where new crossovers go) is unchanged**, so the finder sees
  everything placement could lay, plus scissors past a fan or merge (hers were laid manually). Letting placement cross
  fans is under "Not asked for".
- **Track rules: adds 0 rows, removes 0.** It is the only sane reading of D2 ("a Terminal always gets arrival-side
  scissors") with E7/E30 (a turn opened to any platform takes every platform track): existing scissors in the throat are
  the Terminal's scissors whatever the joints between. D2's Code column adds `pair_walk.rs` `pair_through_joint`; its
  Check column adds the two new tests. No wording changes.
- **Goals:** none made less true; no refusal or rollback. Serves Lines 4 and Track 3 (trains drawn, and turning, where
  the map shows them): today the train bays use both platforms while the map shows one.

## Changes
1. **pair_walk.rs, `placement` module:** new `pair_through_joint(net, e, w, slots)`: `pair_past_merge`, else the
   neighbour-pair fan step through `connected_pair`. Doc line: a pair crosses a plain joint where the track count
   changes; at a fan, onto the neighbouring pair.
2. **wasm/crossovers.rs `crossover_on_side_info_net`:** step with `pair_through_joint` instead of `pair_on`. The
   anchor, distance, `seen` and node-crossover checks stay as they are. `crossover_at_node_info`'s host-chain `pair_on`
   stays (host pieces don't fan).
3. **wasm/crossovers.rs `TrackApi::terminal_alt_ends`, Step A:** step with `pair_through_joint`, so the alt rows run
   from the alt platform across the fan to both legs' hosts (her save: edge 32, 17, 15 on track 1, then edge 33 and 28
   on slot 2), and Step C adds leg 46 (29 is on the route).
4. **docs/track-rules.md D2:** Code and Check columns only.

## Readers, from a search (owner of each in bold)
- **`crossover_on_side_info_net`** (**wasm/crossovers.rs:270**): crossovers.rs:1500, :1503 (`terminal_alt_ends`);
  turns.rs:485 (`lay_turn` mate: now finds a leg past a fan and lays the other alongside it as an X, T-5462);
  turns.rs:796 `throat_crossover`, read by turns.rs:673 `cycle_has_terminal_scissors`, :779 `ensure_terminal_scissors`
  (today it tries to lay a second scissors at a fanned Terminal on each re-route), :821 `line_scissors`, which feeds
  turns.rs:262 (crossover users), :801 `line_crossovers` (readers crossovers.rs:1108, :1362, :1412, :1589, :1942,
  :2006; links.rs:251; stations.rs:1569; turns.rs:285, :293 `droppable`). Today those miss leg 46, so an automatic
  blueprint leg past a fan reads as unused by its line and can be cleaned up.
- **`terminal_alt_ends`** (**wasm/crossovers.rs:1455**): polylines.rs:611 (map alt rows), platpic.rs:538 (station
  picture), platforms.rs:311 then :1423 (Edit stops' faded "used by A" mark, pin 2); tests crossover_tests.rs:170,
  :180, :231, :240, :250; plats_tests.rs:20.
- **`pair_on`** (**pair_walk.rs:29**), unchanged for: crossovers.rs:209, :220 (host chain); propose.rs:217; shunt.rs:174,
  :175; turns.rs:19; pair_walk.rs:61, :91 (`Walk::Throat`, placement).
- **The spread decision** (**capacity.rs:624 `turn_spreads`**), unchanged: capacity.rs:630, :733; crossovers.rs:1484;
  runrows.rs:76, read by app/src/map/terminalBays.ts:304 (train bays).

## Same fault elsewhere (route, drawing and capacity disagreeing)
- **Fixed here:** all of the first two reader lists. One finder, so the map, picture, Edit stops, D2's placement check,
  scissors cleanup and crossover users all see scissors past a fan or a narrowing joint.
- **Not fixed, follow-up (worth an ack, not sure it's worth a task):** capacity (`turn_places`) and the train bays
  (`SPREADS`) decide "both platforms" from the Terminal flag alone; the three drawers also need scissors found. They
  still disagree wherever the finder finds none: scissors beyond 450 m (R80 "else the nearest place that fits"), past a
  junction, or none laid for lack of room. Then capacity counts two places and trains stand at both bays while the map
  shows one, against Lines 4 and Track 3. The one-owner fix is a single "end spreads" function (Terminal, not set, and
  scissors found) read by capacity, `line_run_rows` and `terminal_alt_ends`; it moves capacity figures and adds a
  clause to E7, so a separate landing.
- **Not fixed, listed:** a Terminal with 3 or more platform tracks: E7 counts every one, the drawers show the partner
  only (`other_platform_slot`, one `alt_track`).
- **Not fixed, listed:** `pair_past_junction`'s fan keep with no line (propose.rs:191, R80's far-turn candidates) keeps
  every target on the piece, so it also stops at a fan where each track splits. Switching it to the neighbour rule
  moves route proposals (T-6934's file).

## Deletes
- None.

## What the player will see
In her Leeds save, once Line 3's Regent St end is on A, the map draws Line 3 on both Regent St platforms: track 1 runs
west from the platform across the 2-to-4 track joint to her double crossover, and its second leg is drawn too. The
station picture shows Line 3 on both platforms, and Edit stops shows platform 2 faded as used by A. The round trip
(587.65 s) and capacity don't change: the game already counted both platforms. The same happens at any Terminal whose
scissors sit past a joint where the track count changes. No new text, no new control. Changelog: one fix item (lines
area): a line turning back at a Terminal whose crossovers are past a widening of the track is now drawn on both
platforms.

## Not asked for
- Let D2's automatic scissors be placed past a fan too (`Walk::Throat` using the same step), where none fit between
  the platform and the fan? It would move where new Terminal crossovers go. Not built.
- The "end spreads" follow-up above: capacity and the train bays counting the second platform only where its scissors
  are found? Changes E7 and capacity figures. Not built.

## Edit time and derived state
- **Edit time ok.** `terminal_alt_ends` runs per line per draw, the finder per Terminal per re-route. The new step adds
  two `tracks_into` reads at a joint, only where `pair_on` failed. No whole-world scan, no skipped cache.
- **Derived state: none.**

## Production files
- `trainworld/sim/src/track/pair_walk.rs#pair_through_joint`
- `trainworld/sim/src/track/wasm/crossovers.rs#crossover_on_side_info_net#TrackApi::terminal_alt_ends`
- `trainworld/sim/src/track/wasm/crossover_tests.rs#t6973_scissors_past_a_fan_turn_on_both_platforms`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6973_her_leeds_regent_st_on_both_tracks`
- `trainworld/docs/track-rules.md` (D2 Code, Check)
- Read only: net/conns.rs (`tracks_into`, `track_partner_inner`), wasm/turns.rs, capacity.rs, wasm/platforms.rs,
  wasm/platpic.rs, wasm/polylines.rs.

## Tests, fixture, done command
- **`t6973_scissors_past_a_fan_turn_on_both_platforms`** (crossover_tests.rs). Fixture: a 2-track stub about 250 m with
  a Terminal station, joined about 30 m past its platform to a 4-track piece drawn onto it last, so each track splits in
  two (the `chain_routes` / `set_route_join` way in wasm/tests/scenes.rs); scissors joining slots 1 and 2 of the
  4-track 50-110 m out, both legs on the same nodes with `add_crossover` (diamond_tests.rs:210-213); a line from a far
  station. Assert first that each stub track has two targets at the joint (`tracks_into`), else the shape is wrong.
  Must show: `terminal_alt_ends` has the station, with rows on the 4-track's slot 2 and the leg the line doesn't cross;
  `throat_crossover` finds both legs; `picture_line_platforms` is 2; turning Terminal off and on again lays no new
  crossover (singles count unchanged). It fails before the change.
- **`t6973_her_leeds_regent_st_on_both_tracks`** (mend_tests.rs, ignored, real save, the `t6825_her_berlin_end_at_turn`
  pattern; save from env `T6973_SAVE`, default `artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`). Make
  her clicks: `platform_stop(2, 15, 0, 0)`, then `platform_stop(2, 15, 0, ANY_PLACE)`. Must show: `terminal_alt_ends`
  has node 15 with the track keyed 1 on edge 32 and rows including leg 46; `line_platforms` has Regent St side 0 place 1
  with pin 2; `line_crossovers` holds 29 and 46; the round trip equals master's figure in the same run (587.65 s).
- **Stop rule:** if the walk still stops before leg 29 on her save, stop and report the joint, both tracks' targets and
  what the neighbour rule kept. If the fixture's joint doesn't split each track in two within 2 tries, stop and report
  the shape, and land on the Leeds test alone only with the orchestrator's yes.
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - the ignored Leeds test by name with `-- --ignored --nocapture`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
  - `node trainworld/checks/gates.mjs --change fix`
- The orchestrator's NYC figure diff at landing: expect none (capacity unchanged; only placement where a scissors past a
  fan exists).

## Estimate
- **Similar work:** T-6904 (Neon, 145+38 lines) launched 12:02, landed 13:07: 65 min. T-6902 (6 lines + test, full
  suite, WASM) 230 min with review and queue, an outlier. "Trip figures, sim" median 25 min of agent time (agent_tokens).
- **This change:** about 25 lines of Rust, two tests (one needs a new scene shape), a doc cell. **Neon: 50-70 min.**

VERDICT: simplest
edit time ok
derived state: none
visible: her Line 3 drawn, pictured and marked on both Regent St platforms; same at any Terminal with scissors past a track-count joint
gaps: capacity and train bays vs drawers still disagree where no scissors are found (follow-up, ack); 3+ platform Terminals; R80 far-turn walk at split fans
