Size: about 70 min, one landing.

**Mid-build call (orchestrator 15, 12-13 18:35, on claude-reviews/t6430-review.md):** (1) a full-track refusal stays shown until the next accepted edit of any kind (no version stamp). (2) Changing a line's periods or hours (`Op::Rows`, `Op::Hours`, the game-wide `Rows { line: None }` for every line following the game's periods) is a schedule edit: refused when any edited line's trains go up in any of the five time slots (`trains_at` before and after) and that would lower another line; that one comparison may replace `ScheduleBefore::raised`'s branches. Her rule: raising one line never silently lowers another. (3) Joined follow-ups of a line edit (kind-change default headways, a new bus or ferry line's headways) stay unchecked: they belong to the line edit, which may lower counts by T-6412. (4) Add the trains-path refusal test from the fixture in notes/T-6430.md (A 1 to 2 lowered B from 6,6,6 to 5,6,6).

**Call (orchestrator 15, 12-13):** the plan check's fixes (notes/T-6430-check.md) are part of the plan. The two "Not asked for" items (count red at a line's own limit; naming the other line in the notice) are asked of her (a-2026-12-13-103, -104) and stay out of the build until she says yes.

# T-6430 plan: shared track at capacity stops a line's train count rising

Written 12-13 against master 693e99a9b, after T-6412 (2f4b0c0b2). Read only, nothing run. Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Her words: "we should build it like on live where we show a
red number and its clear like that something cant take more track"; "i dont think its good to silently lower other
lines' train counts". The rule is already in DECISIONS.md (Lines and scheduling, ack -54). Background: notes/T-6430.md.

## What happens today
- The panel still stops "+" at the line's own cap, read from the sim (`HELD_COL.cap`, `capsFrom`). At that cap one
  train waits and the headway shows red (`schedule.limitWait`), as on 0.4.7.
- On full shared track, raising A re-shares the track by fleets (`reshare_full`, T-3655). B's rate falls, so its cap
  falls, and `cap_counts` (settle.rs, from `settle_unpaced`) lowers B's hand-set count in A's edit. 0.4.7 kept B's count.

## Simplest model and invariant
- **Invariant: an edit that only sets schedules (counts, headways, their extra rows) never changes another line's
  hand-set count. If its settle would lower one, the sim refuses the edit and nothing changes.** T-6412's invariant
  stays: after any settle, no hand-set weekday count is above its cap.
- **Refuse, don't clamp.** For "+" the two are the same. A typed number is already clamped by the panel to the line's
  own cap. A clamp in the sim would need a trial settle per candidate count.
- **Track edits keep T-6412's rule** (a loop removed, a line cut back, a station removed, a new line on the track): each
  line whose cap that edit cuts is lowered in the edit, undone with it.
- **0.4's one extra train still holds**: `train_cap` is unchanged (whole trains that fit, plus one that waits). The
  edited line still reaches its own cap. A raise is refused only where another line would end over its own cap,
  meaning more than its one waiting train.
- Why nothing simpler:
  - Leaving B over its cap (0.4's state) breaks T-6412's invariant. The next track edit near B, or the next load,
    would then lower B with no warning.
  - Turning off the re-share for raises changes how every edit splits shared track.
- The cap keeps one owner (settle.rs `count_caps`), which the panel reads. No TS copy.

## Changes
- **world.rs `Op::schedule_lines`** (new): the lines the op sets, when the op is only `TrainCounts`, `AutoTrains`,
  `Extra`, or a `Batch` of those. Otherwise None.
- **world.rs `TrackWorld`**: `counts_lowered: bool` becomes `lowered: Vec<u32>` (sorted, deduplicated), filled by
  settle.rs `cap_counts`. load.rs `loaded` builds it empty. wasm/service.rs `take_counts_lowered` returns "was it
  non-empty" and clears it, so the wasm interface and clockMain.ts are unchanged.
- **world/history.rs `apply_priced`**: when `op.schedule_lines()` is Some, clear `lowered` before `commit_priced`.
  After the commit, before the cash check, look for a line in `lowered` that the op did not set. If there is one,
  `restore(inv)`, `set_phases(phases)`, and return `ChargeError::Issues([Issue::TrackFull])`, the cash refusal's
  rollback. The issue holds that line's limiting resource at the row it lost (`svc.cap.line_limits`, read before the
  restore; the place columns as wasm/service.rs `limit_place` gives them). `apply_off_history_priced` is unchanged.
  The builder greps `join` senders: if a player action sends a count or headway op joined, the same check goes there
  under `with_edit`, and the report says so.
- **net.rs `Issue::TrackFull { line, kind: u8, node, x: f64, y: f64 }`**. wasm.rs `issue_kind` writes
  `TrackFull:{kind}:{node or -1}:{x}:{y}`. copy.rs `named` lists it with the line issues. Other exhaustive matches as
  the compiler asks.
- **app game/capacityKinds.ts `limitWhat(kind, node, x, y, vehicle)`** (new): the place name LineInspector.tsx
  `limitsFrom` builds today (station by node, else `nearestStation`, then `fullParts(...).head`). `limitsFrom` calls it.
  game/places.ts is the alternative home if capacityKinds.ts would make an import cycle.
- **app game/issues.ts `describeIssue`**: `TrackFull:` gives `schedule.limit` with `full: true` and `limitWhat`. This is
  the notice `edit()` gives every refused edit.
- **app game/world.ts**: `refusedForCash` becomes `refusedRaise { id, levs, at, need: number | null, version }`, with
  `need` null for full track. `noteAnswer` sets it for `TrackFull:` as it does for `Money:`. Clearing is unchanged.
- **app ui/inspector/schedule.tsx `LevelCells`**: a row refused for full track (same world version) counts as `full`:
  the count is red and shakes, as a cash refusal's is, "+" sends nothing, and `tipUp` shows `limitText(limit)` (drop
  its `cap < MAX_TYPED_VEHICLES` guard). The headway branch reds its count the same way. `WeekendCells` is unchanged,
  because weekend counts are never lowered.
- **Docs**: in docs/track-and-service.md (:2027-2028) and docs/ui-inspectors.md (:363), "an edit that lowers a cap lowers
  ... including on other lines" becomes "a track edit lowers ...; a count or headway edit that would leave another line
  over its cap is refused, its count red, the hover and notice saying what is full".

## Readers, from a search
- `cap_counts`: world/settle.rs:557, :604.
- `counts_lowered`: world.rs:381; settle.rs:609; load.rs:17; wasm/service.rs:13-14; t1071_tests.rs:562-563, :572;
  app workers/clockMain.ts:769.
- `apply_priced`/`apply_paid`: wasm/edits.rs:64 (`run`: every count and headway edit), :294, :311; wasm/rebuild.rs:1963;
  spacing.rs:563 (a test).
- `refusedForCash`: app game/world.ts:317, :320, :324, :525, :578; ui/inspector/schedule.tsx:30, :151.
- `limitsFrom` naming: LineInspector.tsx:154-166. `schedule.limit`/`limitWait`: schedule.tsx:105, :183, :200, :263.

## Deletes
- `counts_lowered` (folded into `lowered`), the name `refusedForCash`, and the naming lines inside `limitsFrom`.

## What the player will see
On full shared track, raising one line's trains (or shortening its headway) stops where going on would push another
line past its own limit. The refused count turns red and shakes. The notice and the "+" hover say what is full
("Terminus at West is full"). No other line's count ever moves because one line was raised. At a line's own limit
nothing changes from today and from 0.4.7: one train waits and the headway shows red. Track edits still lower the
counts they cut. Strings: none new or changed. `schedule.limit` is reused as the refusal notice (marked reused).
Changelog: optional, "Raising a line's trains on full shared track stops with the count in red, and no longer lowers
other lines' counts", `--note "fixes unreleased T-6412"`.

## Not asked for
- At a line's own limit, should the count also go red (today only the headway does, as on live)?
- Idea: the notice could name the line that would lose trains ("Line B would lose a train"). That is one new string.

## Edit time and derived state
- One Vec cleared and read per schedule edit. A refusal costs one `restore`, as a cash refusal does. `line_limits` is
  read (kept limits) only on a refusal. No new scan in a loop and no whole-save work.
- Derived state: `lowered`, filled by `cap_counts` and read within the same `apply_priced` or load. Never saved.

## Tests (fixture: t1071_tests.rs `long_line` plus `copy_line`, two lines on one track as `t6412_an_answered_edit_lowers_after_its_owed_settle`; `row_caps`)
1. `t6430_raising_a_line_never_lowers_another`: set B to its row caps, then raise A one train at a time
   (`set_line_row_trains`) up to `row_caps(A)[0] + 2`. Must show all of:
   - B's counts never change;
   - after every accepted step, every line is at or under its caps;
   - at least one refusal, with `TrackFull:` in `issues()`;
   - a refusal leaves A's counts and the undo depth as they were.
2. `t6430_a_shorter_headway_never_lowers_another`: A on headways (`set_line_row_headways`) filling the track. B's
   counts are unchanged, whether the edit is accepted or refused.
3. The t6412 tests and `load_lowers_two_lines_together_for_free_off_history` pass unchanged.
- Stop rules:
  - Test 1 passes on master before the change: the shape is wrong, so stop.
  - No refusal in test 1's loop: stop, and report each step's counts and caps.
  - Tests now refused for a raise on shared track: name them, and change an expectation only where it tested
    T-6412's "a raise lowers another line".
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6430`, `test t6412`, `test --full`;
  `npm run check --prefix trainworld/app`; `agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city
  nyc`; `node trainworld/checks/gates.mjs --change fix`. Budget: "Trip figures, sim". Accepted edits settle as today,
  so no NYC figure diff is needed.

## Production files
- trainworld/sim/src/track/world.rs#Op#schedule_lines#TrackWorld
- trainworld/sim/src/track/world/settle.rs#cap_counts
- trainworld/sim/src/track/world/load.rs#loaded
- trainworld/sim/src/track/world/history.rs#apply_priced
- trainworld/sim/src/track/wasm/service.rs#take_counts_lowered
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/t1071_tests.rs#t6430_raising_a_line_never_lowers_another#t6430_a_shorter_headway_never_lowers_another
- trainworld/app/src/game/capacityKinds.ts#limitWhat
- trainworld/app/src/ui/inspector/LineInspector.tsx#limitsFrom
- trainworld/app/src/game/issues.ts#describeIssue
- trainworld/app/src/game/world.ts#refusedForCash#noteAnswer#setRowCounts#queueRowHeadway
- trainworld/app/src/ui/inspector/schedule.tsx#LevelCells
- trainworld/docs/track-and-service.md, trainworld/docs/ui-inspectors.md

## Estimate and builder
T-6412 was +165/-185 over Astra runs of about 27 min each, with its plan settled. This is about +120/-30, with no new
formula: **60-75 min**. Builder: Gemini Neon (track-rework line). A wrong call shows up as a refusal, not quietly.

VERDICT: simplest (the refusal reuses the cash refusal's rollback, and the cap keeps its one owner)
