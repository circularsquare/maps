**Mid-build call (orchestrator 4, 12-13, from artifacts/trainworld/claude-reviews/t6395-review.md, PLAN CHANGE):** `opened_spreads` keeps master's refusal (refuse only on the S curve itself); `Push::throat` stays the one boundary for branch placement (the slide) and the overlap checks. Widening the edit-time refusal to the whole throat would refuse edits at junctions players already have 0-20 m past a curve (track-rules precedence: existing rails staying put). This also clears t6115's 4-to-1 refusal, which came from the slide aiming at exactly the throat edge. The new StationThroatRoom text stays on the extend-into-a-junction path only.

**Check findings taken (orchestrator 4, from notes/T-6395-check.md, Neon, PASS WITH FIXES):** (1) `opened_spreads`: compute `partner` before splitting carry from refusal, guard the carry on `push.d.abs() > 1e-6` (as draw.rs does), and refuse only when there is no partner and the spot is strictly inside `push.throat()`, so a plain one-to-one extension from a bare dead end 0-20 m past the S is never refused. (2) `t6115`'s slide prediction keeps `+ PLAT_TURNOUT_CLEAR` on the `platform_reach` seed and not on `p.throat()`, which already holds `SPREAD_CLEAR_M`. (3) Not covered here, on record: a plain joint 0-20 m past an S leaves the next piece without a Push, so a click on it within the clear is not seen by the throat readers.

# T-6395 plan: branching, extending and refusals agree on a station's throat

From notes/T-6304-diag.md cause A (forms 1, 5, 6). Written 12-13 against master a0ba0ee20, read only, nothing run. Paths
are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. One landing.

## Simplest model and invariant
- **Invariant:** a station's throat on each track it pushes runs from the platforms to that end's S plus
  `SPREAD_CLEAR_M` (20 m). No turnout node lies strictly inside it, except a crossover (E16) and a track carrying on
  one to one (R8). Every reader gets the extent from one function, `Push::throat` (new, in net/spread.rs):
  `[s0 - l0 - SPREAD_CLEAR_M, s1 + l1 + SPREAD_CLEAR_M]`.
- **Why 20 m and not 5:** `spread_group` lays each S so it ends `SPREAD_CLEAR_M` short of a junction
  (`fit_room(dist - SPREAD_CLEAR_M)`, spread.rs:1177). Today `branch_end` slides a branch only 5 m
  (`PLAT_TURNOUT_CLEAR`) past the S, and `opened_spreads` refuses only where the push is non-zero (0 m). So a branch
  can land 5 to 20 m past the S. The next re-spread of that station (a platform edit, a held side built) then shortens
  its S by up to 15 m, a sharper kink and a speed cap (form 6), or refuses it. Three boundaries (0, 5, 20 m) for one rule
  is cause A. One boundary, the one the S is laid against, makes them agree.
- **Store or compute:** compute. `Station::spread` already stores each push's span and S lengths, saved in `LSS1`. A
  stored throat would be a second copy. It would have to follow every place that rewrites pushes: splits
  (lateral.rs:282), frame rescale (save/frame.rs:132), the prune in `apply_raw` (world/ops.rs:518), the merges at
  world/ops.rs:734-762, encode and decode. A pure function of one push is one owner with nothing to keep in sync. The
  diag's `Network::throat(node)` is not needed either: every reader works per (piece, key), so the function sits on
  `Push`.
- **Nothing simpler:** dropping `SPREAD_CLEAR_M` to 5 m moves every spread's room rule, passing tracks (passing.rs:69)
  and their tests. Leaving the readers as they are keeps the 15 m gap that form 6 comes from.

## Changes
- **net/spread.rs:** `impl Push { throat }` beside `push_at`, with one comment line saying why the clear is in it.
  `spread_affected_by` reads it in place of its inline extent (the extra 1 m slack stays outside the call).
- **wasm/draw.rs `branch_end`:** in `edge_reaches`, the push arm uses `p.throat()` in place of S plus
  `PLAT_TURNOUT_CLEAR`. Platform-only reaches (end-node stations, anchors with no push) keep `PLAT_TURNOUT_CLEAR`:
  branch_tests.rs:70 and :123 pin that at exactly 5 m. The slide target, `owner_reach_on`, and the after-slide
  `hit_on_edge` check against other stations all read `edge_reaches`, so they follow. Update the doc comment above
  the function.
- **ends.rs `opened_spreads`:** in the per-push loop, keep `push_at > 1e-6` as the test for the one-to-one carry. The
  refusal branch tests "the node's chainage is strictly inside `push.throat()`" in its place. `has_own_push` and
  `connects_key` are unchanged.
- **world/ops.rs `spread_zone_hits`:** reads `q.throat()`, same values (a refactor). **`apply_spread_updates`:** in the
  `plan.opened` loop only, a strict `Err(NoRoomToSpread { node })` becomes `Err(StationThroatRoom { node })` before
  `record_result`. Placement, held sides and S-only refreshes keep `NoRoomToSpread`.
- **net.rs `Issue`:** new `StationThroatRoom { node: u32 }`, one doc line (form 5: a track carried on from a station's
  pushed end leaves its S no room). Add it beside `NoRoomToSpread` in wasm/copy.rs `named` and wasm/rebuild.rs
  `culprits`.
- **app/src/game/issues.ts** `TEXT`: `StationThroatRoom` -> `t("issues.stationThroatRoom")`. It goes in neither `ROOM`
  (issues.ts:205, station-tool room order) nor `LAYOUT_ISSUES` (toolParts.ts:55): it comes from the track tool.
- **app/src/i18n/messages/en.json** new key, and **context.json** its note: "Refusal of a track drawn on one to one
  from a station's pushed end, where a junction, ramp or station just beyond leaves no room for the station's tracks to
  curve back."
- **wasm/spread_tests.rs:** the t6115 slide prediction (:3356) reads `Push::throat` in place of `PLAT_TURNOUT_CLEAR`.
  Two new tests (below).
- **docs/track-rules.md:** R59 says where the throat ends. Draft: "A turnout on a station's pushed track, from its
  platforms to 20 m past its curve, is refused, except a crossover, a limit to lift after 0.5 (target: T-6121)." E29,
  draft: "A branch drawn from track inside a station's curve, or within 20 m past it, is laid 20 m past the curve."
  Add `net/spread.rs` `Push::throat` to both Code columns and the new test to their Check columns.
  **docs/track-and-service.md** around :680: for a pushed track the branch leaves `SPREAD_CLEAR_M` (20 m) past the
  curve, and the platform-only 5 m stays. Add the new refusal and its text beside "No room to spread".

## Readers, from a search
| Thing | Readers (file:line) | One owner after |
|---|---|---|
| A push's extent plus clear | draw.rs:1075-1076 (`edge_reaches`); world/ops.rs:499-500 (`spread_zone_hits`); net/spread.rs:582-584 (`spread_affected_by`); ends.rs:345 (`opened_spreads` refusal, by `push_at`) | `Push::throat` |
| Laying the S against the clear | net/spread.rs:1177, :1179, :1199 (`spread_group`, `dist - SPREAD_CLEAR_M`); :1106, :1152, :1172 (search reach) | params.rs:72 `SPREAD_CLEAR_M`, unchanged |
| Already agrees, left | passing.rs:69 (`l + SPREAD_CLEAR_M + 1.0`, a cut length, not a window) | `SPREAD_CLEAR_M` |
| S geometry only (not the throat), left | lateral.rs:282, net/spread.rs:1312 (`spread_clear`), :1609 (`slow`), :1749 (price), wasm/beside.rs:242, :255; loops.rs:218-229 and wasm/stations.rs:1667 (`RUN_OUT_M`, R74 turnback room); wasm/rebuild.rs:1439 (count-change cuts: R74's turn run-out governs those) | `Push`, `push_at` |
| `opened_spreads` | world/reroute.rs:106; world/load.rs:262, :272, :285 (old saves: a refused end is kept as saved, so a wider list keeps more old ends as saved); wasm/mend.rs:165 (`keeps_mend` rejects a mend that lays a turnout there); spread_tests.rs:3632 | ends.rs |
| `StationCurve` / `NoRoomToSpread` kinds | net.rs:1050-1052; world/ops.rs:209, :443; net/spread.rs:1022, :1074; wasm/across.rs:299; wasm/copy.rs:92; wasm/rebuild.rs:973-974; issues.ts:41-42, :205; toolParts.ts:55; en.json:1227-1228; context.json:1225-1226 | `Issue` |

**Saves:** nothing new is written. The throat is read from `Station::spread`, which `LSS1` already holds.

## Deletes
- The inline extents at draw.rs:1075-1076, world/ops.rs:499-500 and net/spread.rs:582 (each now calls `Push::throat`).
- `opened_spreads`' refusal test by `push_at` (the carry keeps it).
- The t6115 test's own copy of the slide rule (spread_tests.rs:3356).
- The "5 m past the spread curve" wording for pushed tracks in docs/track-and-service.md.

## What the player will see
A branch clicked near a station whose tracks are pushed apart now joins 20 m past where the tracks finish curving back,
15 m further out than today. Later platform edits to that station no longer shorten its curve because of that branch,
so no new kink or slow S appears there. A branch that would join 5 to 20 m past the curve slides out to 20 m, or is
refused "Track cannot branch off just past this platform..." (BranchNoRoom, unchanged) where a junction or another
station is in the way. Extending a station's pushed tracks one to one into a junction, ramp or station just beyond is
still refused, with a new reason. One new string:
- `issues.stationThroatRoom`: (new) -> "Too close to a station for its tracks to come back together."

"No room to spread out tracks here." stays for placing or editing platforms. "Track can't branch where a station is
curving tracks apart." stays: the slide catches every click, so this text now shows only for track drawn into the
throat some other way. Changelog: one fix item ("a branch near a station's curve no longer squeezes the curve when the
station is edited later"), plus the new refusal text.

## Edit time
No new scans. `Push::throat` is constant time. `branch_end` already walks `spreads.on(e)`, and `opened_spreads`
already walks pushes per laid end, with `spread_all` cached. No whole-save work per edit or preview.

## Derived state
None. The throat is worked out from the stored pushes on every read. The `spread_all` index is unchanged.

## Production files (for --files)
- trainworld/sim/src/track/net/spread.rs#spread_affected_by
- trainworld/sim/src/track/wasm/draw.rs#branch_end
- trainworld/sim/src/track/ends.rs#opened_spreads
- trainworld/sim/src/track/world/ops.rs#apply_spread_updates#spread_zone_hits
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/app/src/game/issues.ts
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/sim/src/track/wasm/spread_tests.rs, trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

**Overlap:** t6314 edits net/spread.rs (around :206, :803-820, :1136; this plan adds near :48-87 and edits :582), so
launch after it lands or expect a small rebase. t6391 edits wasm/rebuild.rs (this plan adds one match arm in
`culprits`). t6392 edits world/load.rs, which this plan only reads.

## Done command, tests, fixtures
**Step 0, about 10 minutes, on master before any change:** write the two tests and run
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6395`. Both must fail on master as described. If test 1
passes on master (the re-spread does not shorten the S), stop and report: cause A's claim is wrong for that shape.
1. `t6395_a_branch_past_a_station_curve_leaves_its_spread_as_laid`. Fixture: copy `make_fixture` from
   `t5880_branch_on_station_s_moves_past_it` (spread_tests.rs:1555: a double in two pieces, island at 900). Branch
   two tracks clicked 60 m past the platform. It must show (a) the junction is at or past the throat end of the
   pushed tracks it joins, and (b) `compute_station_spread_full` for the station gives the stored pushes back, each S
   length within 0.01 m. On master (b) fails: the S comes back about 15 m shorter.
2. `t6395_carrying_on_into_a_junction_just_past_a_station_says_why`. Fixture: the dead-end island "End" in the same
   test (spread_tests.rs:1665-1669, `route(&mut b, 2)`). Add a junction about 30 m past the dead end on separate track.
   A two-track one-to-one extension from the station's end node to that junction must be refused in preview and in the
   edit with `StationThroatRoom` and without `NoRoomToSpread`, and the station's spread must be unchanged. On master the
   kind is `NoRoomToSpread`.
- **Stop rules:** any existing test that fails after the change (t5880, t6115, t6070, mend_tests, branch_tests):
  stop and report it with expected and got. Don't edit its expectation, except the t6115 prediction line named above.
  A new test failing in a way step 0 didn't show: stop and ask.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change fix` (it runs checks/track-rules.mjs).
- **Budget:** the "Trip figures, sim" row, without `--full` (no routes or capacity move). No WASM build or game run is
  needed: the app change is one text mapping, and typecheck covers it.

## T-6121 after this lands
T-6121 ("a branch inside a station's spread", refused today by R59) becomes a change to what the throat allows, in the
two places that read it for turnouts (`branch_end`'s slide and `opened_spreads`' refusal). In their place: lay the
turnout and re-lay that station's S against it as a hard stop, the way `spread_group` already fits an S before a
junction, refusing only below the 40 km/h S. Without this landing T-6121 would have to change three boundaries that
disagree.

## Estimate
Builder Astra. About 130-170 lines with tests, i18n and docs. Similar Astra runs on this code: T-6197 27 min (+96/-99,
agent-tokens.jsonl), T-6315 22 min. The cargo suite is the long pole. **About 45-60 min**, with step 0 included.

VERDICT: simplest
edit time ok
derived state: none
visible: branches near a pushed station land 20 m past its curve (was 5 m); one new refusal string for form 5
gaps: R59/E29 wording changes with behaviour (orchestrator may file an ack: what track can be laid moved 15 m);
T-6394 (singles parting off a station) and T-6121 are separate landings
