# T-6932 plan: a stop click that needs a crossover with no room says so

**Call made mid-build, 12-18 02:57 (orchestrator, to t6932):** The watch flags t6932_short_crossover_room_refusal_names_stations: 3 runs without a pass. One more try at most: if it still fails, stop editing, and report the exact failure, the fixture shape you built, and what shape you think the test needs (or whether the code is wrong). Don't change the test's expected result to make it pass.

**Call made mid-build, 12-18 03:16 (orchestrator, to t6932):** The Opus diagnosis says your test fixture is wrong, not the code: read trainworld/notes/T-6932-diagnosis.md in your tree and change the test only as its last section says (build the line as t6080 does, never click a platform a stop already stands at; assert room under s_len(TRACK_PITCH_M, curve_speed(MIN_RADIUS)), about 19.6 m, and drop least/S_LEAST_V; A and C about 270 m from B, reading node x after placing). If it still fails after 2 runs, stop and report the shape you need. Then finish the plan's remaining steps: full Rust suite (agent_cargo.py test --full), npm run check, wasm if needed, the game run, the gates, and report with every in-game string old -> new.

**Call made mid-build, 12-18 03:27 (orchestrator, answering t6932's question 1):** Option 1: the westbound button's crossover really is a turnback at end stop C, so (C, C) is the right answer by T-6933's rule. Assert why=2 on every B button, (A, B) for eastbound and (C, C) for westbound, with a one-line comment saying why. Then finish the remaining steps and report. Question: "In t6932_short_crossover_room_refusal_names_stations (1048/1049 full Rust suite passed; only this last assert failed), add_stop refuses with NoRoomForCrossovers:l:A:B, click_path is [12, A, B], and platform_reach at B has why=2 for every button, but the westbound button at B returns pair (C, C) instead of (A, B). Why: clicking one side of B makes a one-way stop on run 1 ([A, C] / [C, B, A]), so run 0 reaches end stop C on the express track and reverses at C onto the westbound track, where T-6933 no_room_stops rightly returns turnback (C, C). Options: (1) keep the 3-station fixture and assert w"

**Call made mid-build, 12-18 03:34 (orchestrator, to t6932):** The watch flags 3 full-suite runs in a row without a pass. Stop editing now and report: which tests fail and why, what you changed between the runs, and your read of whether your code or the test is wrong. Don't change an existing test's expected result.

**Call made mid-build, 12-18 03:34 (orchestrator, to t6932):** Your reading is right: the assert keyed buttons by side only, and B has three buttons. Check each of the three by (side, place): one-way track side 0 -> (C, C), two-way side 0 -> (A, B), two-way side 1 -> (C, B), with a one-line comment on the turnback one. Run that test once, then the full Rust suite once, wasm, the plan's game run in a fresh Berlin game, and the gates, and report with every in-game string old -> new. If anything else fails, stop and report; no more reruns of the same test.

**Call made mid-build, 12-18 03:39 (orchestrator, to t6932):** Swap the two side-0 arms as your report says (one-way key -> (A, B), two-way key -> (C, C)), keeping the comment true to which button is the turnback. Then the full Rust suite once, wasm, the Berlin game run and the gates, and report. If anything fails, stop and report; no further reruns.

**Call made mid-build, 12-18 03:58 (orchestrator, to t6932):** Opus review findings: artifacts/trainworld/claude-reviews/t6932.md (FIX, 5 findings). Call on its 'PLAN CHANGE alternative' (pricing short candidates behind every strict cycle so one search answers both): not taken; keep the plan's model. Fix the five findings, then run the full Rust suite once, npm run check, wasm, the Berlin game run and the gates, and report. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

Written 12-17 against master 6ddeb4219, {after:T-6933} (uses its `crossing_at` and `stops_beside`). Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Nothing here was run. Diagnosis:
notes/discord-seoul-refusals-2026-12-17.md, fault 1.

## Simplest model and invariant
- **Invariant:** a stop click refused because no cycle closes says why it didn't close, from the search that failed:
  if the same proposer closes a cycle once crossovers may be short of room, the refusal is `NoRoomForCrossovers`
  between the stations either side of the first such crossover; only otherwise the track walks (`no_route`) decide.
- **Where the reason is lost today:** the proposer's room gate (`build_cands`, net/propose.rs: `tight <= room`) drops a
  crossover silently. With every candidate dropped, `propose_cycle` returns None, then
  - a station click: `price_slots` (wasm/platforms.rs) drops every slot, `best_runs` is None, and `refuse_no_insert` /
    `no_route` (wasm/lines.rs) re-diagnose from the line's first stop, ignoring crossovers: `LinePath`;
  - a platform button: the placer (`plan_crossovers_for_edit_inner`, wasm/crossovers.rs) gets no proposal, says
    `Unreachable`, and `commit_order` turns it into `PlatReach::NoRoute`.
  The placer's own room check (`lay_candidate`) already reports `NoRoom`; only the proposer's earlier gate doesn't.
- **The model:** one function, `TrackApi::short_room(inp)` (wasm/turns.rs): `propose_cycle` once with
  `Candidates.any_room` set; a candidate the gate would have dropped is kept, marked `short`, priced as the tightest S.
  If the cycle lays a short candidate, return `stops_beside` at its crossing (`crossing_at`, T-6933). Both refusal
  paths call it before giving up.
- **Why nothing simpler works:**
  - Relabelling `no_route`'s fall-through `LinePath` as "no room" costs nothing but is a guess: the same fall-through
    covers a duplicate line, bad waypoints and tram track, and it can't name where the crossover goes.
  - Removing the gate (letting the placer judge room) changes routes and prices on every edit, and the gate keeps two
    turns in one short part from colliding.
  - Returning a reason out of `price_slots` per slot still needs the relaxed search to know a crossover would close it.
- **Track rules:** the preamble ("refused with its reason"), R36 and E25 (the hover previews the refusal), D4
  (`best_runs`). Rows added: none. Rows removed: none. E25's test column gains the new test.

## Changes
- **net/propose.rs:** `Candidates` gains `any_room: bool` (default false; `propose_on`'s copy carries it). `Candidate`
  gains `short: bool`. `build_cands`, under `any_room`, keeps a candidate with `tight > room`: `short`, span `tight`,
  time `tight / curve_speed(r_min)`. `far_cand` and `into_cands` unchanged (into_cands copies `short` through `..c`).
- **net/cycle.rs:** `Pass` takes `any_room` from the Candidates it is built with, since `cands` caches `build_cands`
  with defaults.
- **wasm/turns.rs:** new `short_room(inp) -> Option<(u32, u32)>`.
- **wasm/crossovers.rs `plan_crossovers_for_edit_inner`:** where it would say `Unreachable` with nothing laid and no
  refusal, `short_room(&inp)` first: `NoRoom { from, to }`. Covers platform buttons and waypoint edits (vias.rs:85, :95).
- **wasm/lines.rs**
  - `refuse_no_insert` takes the line data and the candidate runs the caller priced. After the tram check, it takes the
    shortest candidate (by passage length, `price_slots`' order) that settles, and refuses `NoRoomForCrossovers` where
    `short_room` finds one on it; else `no_route` as now. `add_stop_with` passes `slot_cands` (rebuilt only on refusal);
    the one-way stop path (lines.rs:565) passes its `one_cands` and `end_cands`.
  - `click_path`: output becomes `[tier, a, b, edges...]`. New refusal tier 12 for `NoRoomForCrossovers`, a and b its
    stations; tier 4 keeps a as its reversal node; b is -1 elsewhere. Doc comments of `click_path` and `stop_tiers`.
- **app/src/map/lineToolAhead.ts:** read the third number, edges from index 3; `hoverTier` returns `[tier, a, b]`.
- **app/src/map/stopMarkers.ts:** `TIER_NAMES` and `StopTier` get "room" at 12; the hover's switch: "room" shows
  `noRoomForCrossovers(a, b)` (app/src/game/issues.ts). Header comments at :8 and :115.

## Readers, by grep (owner: track-rework, this task, unless named)
- `refuse_no_insert`: lines.rs:565, :1127. `no_route`: lines.rs:1115, :1139 (unchanged).
- `PlacerOutcome` from the placer: crossovers.rs:1993; platforms.rs:1094 then :1098-1101 (an earlier `OneTrackStop`
  wins only over `NoRoute`, so the new `NoRoom` wins over it, as the placer's own `NoRoom` does now); vias.rs:85, :95.
- `Candidates` built: propose.rs:268; turns.rs:67-73; detour.rs:96; vias.rs:355; cycle.rs:1067; stubturn_tests.rs:55
  (all default, `any_room` false). `Candidate` built: propose.rs:147, :184, :201, :232.
- `click_path` output: app lineToolAhead.ts:29-42, stopMarkers.ts:1142-1160, clockQueries.ts:19 (passes it on); tests
  stop_edit_tests.rs:136-139, route_tests.rs:47-51, :142-150, :173-181 (edges and length move from 2 to 3);
  stop_edit_tests.rs:264-288 and runs_tests.rs:139, buildings.rs:243, edit_fuzz.rs:372 read [0] or nothing.
- The issue's readers are T-6933's list; the platform hover (stopMarkers.ts:526) already shows `NoRoom`.

## Deletes
- Nothing. `no_route` and `first_blocked` stay for unjoined and one-way track.

## What the player will see
- Line 14 hovering Geumjeong, before: "No track joins it to this line". Line 15's Yongsan platform buttons, before:
  "No route to this platform". After, both, on hover and click: "No room for crossovers between Geumjeong and Anyang."
  (the stations either side of where the crossover goes; the likely pair, the save decides).
- New player text: none; the string is in the game already (reused, `issues.noRoomForCrossoversBetween`). No
  changelog item (an alert's wording).
- **Not asked for:** clicks the placer already refused for room (line 14 at Yongsan) showed the bulk tier on hover,
  usually "Click to add"; the new tier 12 makes their hover say the refusal too (R36). Waypoint edits with no room
  now say so instead of their current refusal.

## Edit time
- Successful hovers and clicks do nothing more: `short_room` runs only inside the two refusal paths. A refused click
  adds one proposer search (capped at `CYCLE_SETTLE_MAX`, like each of the many `price_slots` already ran for it) and
  one `slot_cands`; where it explains the refusal, `no_route`'s walks are skipped. T-6934 (slow hovers on that save)
  is unaffected either way.

## Derived state
- None. `short` lives only on candidates of one relaxed search.

## Production files
- `trainworld/sim/src/track/net/propose.rs#Candidates#Candidate#build_cands`
- `trainworld/sim/src/track/net/cycle.rs#Pass`
- `trainworld/sim/src/track/wasm/turns.rs#short_room`
- `trainworld/sim/src/track/wasm/crossovers.rs#plan_crossovers_for_edit_inner`
- `trainworld/sim/src/track/wasm/lines.rs#refuse_no_insert#add_stop_with#click_path#stop_tiers`
- `trainworld/app/src/map/lineToolAhead.ts#hoverStop#hoverTier`
- `trainworld/app/src/map/stopMarkers.ts#TIER_NAMES`

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; one game run with play.mjs on its own Vite (hover
  and click the fixture's station); `node trainworld/checks/gates.mjs --change fix`.
- **Step 1, before coding:** in the fixture, confirm the slots fall at `propose_cycle` returning None with the gate
  dropping the candidate (a test-only count is enough). If they fall elsewhere (`settle_edit`, `new_dup_refused`, the
  stand filter in `into_cands`), stop and report which: the model above would not cover it.
- **Fixture** (wasm/tests/reach_tests.rs or stop_edit_tests.rs): scene 9 `straight(3, ...)` (wasm/tests/scenes.rs),
  three stations; the middle one with platforms on two of the three tracks (`Build::station`'s count, as scene 5
  `four_track`) and its platform lengthened until less than the tightest S is left at either end (`t6340`'s
  `least`); an express line on the third track stopping at the outer two. Asserts:
  - `add_stop` refuses with `NoRoomForCrossovers:{l}:{a}:{b}`, a and b the stations beside the spot, not `LinePath`;
  - `click_path` is `[12, a, b]`; `platform_reach` for the middle station's buttons has why 2 and the same pair;
  - with the platform at its first length the click succeeds (the control).
- route_tests.rs:142-150 keeps tier 3 for a truly unjoined station.
- Budget: "Trip figures, sim" plus one game run; no `--full` (normal routing is untouched: `any_room` is false on every
  other search). US packs are offline; the fixture needs none.

## Goals
- Refusal text only; the clicks it touches are refused today. Track 8: no new row. Performance 1 and 2: one more search
  only on refused clicks, far from the about 2x step that counts. No goal gets less true.

## Estimate
- About 120 changed lines across sim and app plus one test. Similar: T-6340 (refusal in turns.rs, about 15 min of
  builder runs); T-6821 (sim and app, Astra 42.8 min). **55-70 min**, builder **Astra** (app code too).

## One task or two
- One landing is better: T-6932 needs T-6933's `crossing_at` and `stops_beside`, both change what the same refusal
  names, and they share the fixture and the string review. Merged: about **75-90 min**, Astra.

VERDICT: simplest
edit time ok (refusal paths only)
derived state: none
visible: "No track joins it to this line" and "No route to this platform" become "No room for crossovers between X and Y." where a crossover would close the route
