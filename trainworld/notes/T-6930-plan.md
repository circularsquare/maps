# T-6930 / T-6935 plan: a line put back is put back verbatim

**Call made mid-build, 12-17 23:57 (orchestrator, to t6930):** Review findings: trainworld/notes/T-6930-review2.md (main tree). Fix finding 2: add write_line_with_service, put_line_with_service and RestoreLine to held-saves.mjs loadName. Skip finding 1 (undo_worse): the plan keeps it on the live set_line because it does not put the track back, so its stops must be worked out on the current network; leave it and say so in your notes. Then run agent_cargo.py test --full, agent_cargo.py wasm, and the held saves with --new (all 40 saves: L30 on helsinki-day-75 and day-77 must come out 588.9 m and nothing else moves), and the gates (--change fix). A failing test: fix your own code; ask (question.py) before changing a test's expected result, loosening a check or changing a rule. Report with the held-saves verdict lines.

## Model
Invariant (R102): applying an inverse hands every line back exactly as it was stored, `stops` and `runs` included,
whatever order the inverse batch puts track and lines back in. Only a live edit derives `runs` (`autofill`) and
`stops` (`sync_stops`).

Cause (o6930, notes/T-6930.md "Cause found"): the relay's unlay applies an inverse batch whose `Op::Line` comes before
the split track is merged back (`apply_raw` `Op::Split` returns `Batch([lines back, track back])`). `Op::Line` always
goes through `set_line_with_service`, which re-derives: `sync_stops` reads the half-restored network
(`simple_asymmetric`) and stores wrong stops; the next restore then trips the "runs same, stops changed" guess and
`autofill` rewrites run 0 round the loop (L30 588.9 -> 5383.7 m).

The inverse already holds the exact stored `LineData` (`line_data`, taken before any derivation). So the inverse
says it is a restore: `apply_raw` `Op::Line` returns `Op::RestoreLine { id, data }` instead of `Op::Line`, and
`RestoreLine`'s inverse is again `RestoreLine`. Every path that applies an inverse (restore/undo/redo, roll_back,
unsketch, take_back_local, the refusal rollback in apply_checked_core, apply_raw's own batch/split/delete rollbacks,
load.rs:359) gets it by construction, with no flag to pass and no mode on TrackWorld. Same model as T-5170's
`Op::Spread` (spreads restored as stored, never recalculated).

Not simpler: a `bool` on `Op::Line` (~116 constructors); a "restoring" argument through ~12 inverse entry points (a
missed one fails quietly); `sync_stops` deferred to derive (changes live edits); the build's `stops_from_runs`
(guesses from data, keeps mid-batch stops, false positives: review section 2).

## Changes
- `world.rs` `Op`: add `RestoreLine { id, data: Option<LineData> }`, doc: an inverse's line, put back as stored.
- `world/ops.rs` `apply_raw`: one arm for `Op::Line | Op::RestoreLine` (moves, daily, nudge handling unchanged);
  `Line` calls `set_line_with_service`, `RestoreLine` calls the raw writer; inverse is always `RestoreLine`.
  `sets_rates`: match both.
- `net/edit.rs`: split `set_line_with_service` into the live front (rail: autofill guess, `sync_stops`) and a writer
  `put_line_with_service(id, data, running)` holding everything else as today (line_runs_once clear, schedule checks,
  all `line_*` writes, `write_line_views`, touches). `set_line` unchanged (live).
- `world/impact.rs` `op_info`: match both (forward-only today; no silent gap if an inverse ever reaches it).
- `wasm/mend.rs` `mend_one`: its hand-built inverse (`unsketch(Op::Line { id: l, data })`) becomes `RestoreLine`.
  `undo_worse` stays live `set_line`: the track is not put back there, so stops must be derived on it.
- `_` arms checked (op_lines, only_counts, has_other_cost_op, held_spreads, move_plan_before, apply_host_edit's
  visit): each treats it as it treats `Line`; exhaustive matches the compiler names.

## Readers (grep, master)
| What | Where | Owner |
|---|---|---|
| set_line_with_service callers | net/edit.rs:442 `set_line`; world/ops.rs:716 `apply_raw` | net/edit.rs |
| inverse `Op::Line` built | world/ops.rs:717 (only place) | apply_raw |
| inverse readers | world/ops.rs:140 `sets_rates` (commit_local's inv); ops.rs:22 `op_lines`, history.rs:61 `only_counts` (`_`) | world/ops.rs |
| inverse appliers (no change) | history.rs:158,206,220 restore; :322,:369 roll_back; :463,:490,:497 unsketch; :618,:682 apply_and_derive(inv); :1263; ops.rs:565,919,977,990; load.rs:359 | apply_raw |
| hand-built inverse | wasm/mend.rs:279 | mend_one |
| live set_line (keep autofill+sync) | realsave.rs:352,470,492; late.rs:820; decode.rs:123,697; mend.rs:303; saves.rs:53,72; load.rs:65,121,274,291,304,777 | net/edit.rs |
| forward Op::Line builders (live, unchanged) | impact.rs:336-382, reroute.rs:344,365, load.rs:795, wasm crossovers/turns/copy/links/groups/rebuild/... | callers |

## Derived state and edit time
None new. Views (`line_plats`, `line_ones`, `line_beside`) are rewritten once after the batch by derive
(`update_line_views` on `t.lines`, derive.rs:335), edge lines by `rebuild_edge_lines`, services by `services_after`
on restore; `stops`/`runs` are the stored values. No scan added; restores skip `autofill` and `sync_stops`.

## Deletes
- runs.rs: `stops_from_runs`, `merges_back`, `stops_given` split (sync_stops back to master's).
- net/edit.rs: the build's autofill-condition change (master's guess stays, live only).
- wasm/crossovers.rs `spot_past_split`: the side-by-side tightening (master's); wasm/turns_tests.rs
  `t6930_wide_split_singles_get_no_crossover_offer`; track-rules.md R80 Check cell back to master's
  (`t6313_a_line_turns_back_past_a_junction` restored). Not needed for L30 (build's own run), and it refuses a short
  parallel neck before a fork.
- Kept: checks/held-saves.mjs loadName additions (T-6889 changed the relay's lay functions without held saves running).

## What the player will see
Helsinki Line 25 loads on its 589 m route again on both saves. A rolled-back preview or an undo hands lines back
with their stops exactly as before (rarely visible). No new control. No changelog item: it fixes unreleased T-6889.

## Production files
- trainworld/sim/src/track/world.rs#Op
- trainworld/sim/src/track/world/ops.rs#apply_raw#sets_rates
- trainworld/sim/src/track/net/edit.rs#set_line_with_service#put_line_with_service
- trainworld/sim/src/track/world/impact.rs#op_info
- trainworld/sim/src/track/wasm/mend.rs#mend_one
- reverted to HEAD: runs.rs, wasm/crossovers.rs, wasm/turns_tests.rs, docs/track-rules.md; kept: checks/held-saves.mjs

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (stop: any failure vs master's suite).
- `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new trainworld/app/src/wasm/track`: all 40
  saves; helsinki-day-75 and day-77 L30 "Line 25" 588.9 m; no other line differs. Anything else moving: stop, report.
- `node trainworld/checks/gates.mjs --change fix`.
- No new unit test: the fix is structural (an inverse cannot be an `Op::Line`), a fixture that flips
  `simple_asymmetric` on a split is slow to build, and held saves pin L30.

## Track rules and goals
Rows added 0, removed 0. R102 Code cell may gain `world/ops.rs` `apply_raw`. No refusal or rollback added; no goal less true.

## Estimate, builder
About 35-45 min. Resume o6930 in tree t6930 (it holds the trace), else Neon.

## Plan check
- simplest: the inverse says it is a restore; no flag, no guess, three helpers deleted.
- edit time: none added; restores skip two derivations.
- derived state: none new; views, edge lines, services refreshed once after the batch as today.
- visible: L30 back to 589 m on two Helsinki saves; nothing else.
- limits: `undo_worse` stays a live set (track not restored); forward batches that set a line before laying track still derive on the half-built net (not seen, not in scope).
- gaps: no unit test; held saves are the check.

VERDICT: simplest
