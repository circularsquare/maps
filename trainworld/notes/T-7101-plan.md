# T-7101 plan: the stop-order check searches each station heading once

**Call made mid-build, 12-19 06:17 (orchestrator, to t7101):** Heads-up from the orchestrator: t6972 (T-6972) also changes order_table.rs quickest_runs (its current_best) and lands first, within the hour. Your plan edits only HopTable: keep quickest_runs unchanged if you can; if you must touch it, keep it small. When t6972 has landed I'll tell you to run node trainworld/checks/agent-tree.mjs rebase t7101 before you report.

**Call made mid-build, 12-19 06:30 (orchestrator, to t7101):** t6972 has landed (d6746acd8). Before you report, run node trainworld/checks/agent-tree.mjs rebase t7101 and resolve any conflict in order_table.rs keeping both changes (agent-tree.mjs continue t7101 for resolved files), then rerun your tests.

**Call made mid-build, 12-19 06:46 (orchestrator, to t7101):** Review: artifacts/trainworld/claude-reviews/t7101-code.md, VERDICT PASS; fix any non-blocking findings it lists. Remove the temporary Seoul probe test (t7101_seoul_order_check) as the plan says. Then run agent_cargo.py test --full and gates.mjs --change feature, add one changelog item if a player would notice the first stop click on a big save being faster, and report with Fate. Ask before you change any existing test's expected result or loosen a check.

Written 12-19 against master 5b58fdd81. Paths are under `trainworld/sim/src/track/wasm/` unless they start with
`trainworld/`. Read only: nothing here was run. Figures: notes/T-6972.md, notes/T-6934.md (native `agent` profile,
`Bound::On`, her Seoul save `artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`).

## Read first: where this differs from the task as filed
- **The hop table's build is not the cost.** T-6934's master probe split the L15 Yongsan click's `quickest_runs`
  (0.746 s) into `solve` 0.545 s and `hop_table` (`prepare_with`) 0.017 s. The time is inside the two passes. They
  call `HopTable::hop` for every pair a trial move makes adjacent, and each hop the table lacks runs a fresh search
  from scratch. The plan targets those repeat searches. A later click on the same line finds them already in the
  table, which is why it is quicker (the task's "as fast as later ones").
- **The probe comes first and can end the task.** No figure splits `solve` into its searches and its own loop. If
  the probe shows the searches are under half of the click's `quickest_runs`, the cost is the passes themselves (the
  improve loop) and needs another plan. Stop rule below.
- **A rare order can differ from master on a later click.** The table learns more hops per search, and the passes
  pick their 8 nearest from what the table knows. On master that already depends on which clicks came before (a warm
  table knows more than a cold one). Hop values never change; only which ones are known when a later click ranks.
  No saved line changes on load (R77 applies only at the next stop edit).

## Simplest model and invariant
- **Invariant:** within one hop table and radius, a station heading is searched forward on demand at most once;
  that search runs out to the radius, and the table then answers every hop from that heading, found or missed,
  without searching again. A search that ends at the radius or runs dry records its misses itself, whoever called it.
- **Now:** `hop` searches from `from` until it finds the one pair asked, recording the stops it passed. The next
  farther target from the same heading starts again from nothing, re-settling the same track. Misses are recorded
  only when the target was not found; prepare's searches that ran dry record none, so `hop` repeats them.
- **Change:** `search` takes an optional station cap in place of `target`: prepare keeps its 8 nearest; `hop` passes
  no cap and searches to the radius. When a search ends without its cap (radius or empty queue), it marks every stop
  pair from its start it did not reach as a miss at that limit (forward and reverse alike). `hop` then reads the
  table. Dijkstra settles each heading at its least time first, so every recorded hop has master's value.
- **Why nothing simpler works:**
  - Warm the table in the hover: moves the wait into the hover (4.0-4.4 s now) without removing it; E25 keeps the
    check out of the hover on purpose. Offered in "Not asked for".
  - Keep the table across lines or edits: the Seoul click is the first on line 15, and a first click after load or
    after any track edit is still cold.
  - A larger `NEAREST` in prepare: searches more for every station, needed or not, and is a guessed number.
  - A resumable search per heading (keep its queue and seen set): same answers, settles less on big saves, but
    stores a frontier per heading. Take it only if the Asia sweep shows the full-radius search costs more than master.
- **Track rules:** adds 0 rows, removes 0, rewrites 0. R77 is the rule served (its Code cell already names
  `HopTable`); E25 unchanged.

## Changes
- **order_table.rs `HopTable::search`:** `target: Option<Hop>` becomes a station cap (`Option<usize>`); the break on
  the target goes; the end-of-search miss marking moves in here, for searches that ended without reaching the cap.
- **order_table.rs `HopTable::hop`:** one uncapped forward search when the pair is neither known nor missed at this
  limit; its own miss loop goes (now in `search`).
- **order_table.rs `HopTable::prepare_with`:** passes the cap `NEAREST` to both its searches.
- **order_table_tests.rs:** new test (below); `check_cold_rows` deleted (no caller).
- **Temporary, test-only:** `scans::scope` / `scans::count` lines in `quickest_runs` (prepare, the clicked order's
  cost, `solve_near`, `solve_wide`, pricing) and in `hop` (searches, entries popped, distinct headings), plus an
  `#[ignore]` probe `t7101_seoul_order_check` in order_table_tests.rs (not load_timing_tests.rs, which T-6972's own
  probe uses). Shape: copy `t6972_seoul_stop_click_breakdown` from tree t6972 (`load_real` under `collect_breaks`,
  `allow_invariant_breaks`, `disable_reuse_check_for_timing`, `Bound::On`). Per Seoul target L15 Yongsan (15, 91)
  and L14 Geumjeong (14, 715): hover, click, then the same click again (warm table); print seconds per scope, hop
  searches and entries, the answer, and the line's runs after. Then the Asia 31 pairs (asianita-day633, lines 194,
  5, 44) with the same scopes and a runs/path digest. Removed after.

## Readers, from a search on master (each with its one owner after the change)
Owner of the table: world.rs `TrackWorld::order_table`, written only by `HopTable` (prepare, hop, search); dropped by
kept.rs `note_model_change` and world/load.rs.
- `order_table`: world.rs:402 (def); wasm/kept.rs:490; world/load.rs:41; order_table.rs:70, :71, :78, :469;
  order_table_tests.rs:73.
- `HopTable::search`: order_table.rs:130 (def), :92, :94 (`prepare_with`), :115 (`hop`). Only `hop` passes a target.
- `HopTable::hop`: order_table.rs:110 (def), :248, :249 (`Solve::step`); order_table_tests.rs:60, :61 (`round_trip`).
- `misses`: order_table.rs:24 (def), :73, :112, :120. Read only by `hop`; nothing ranks on it.
- `times`: order_table.rs:112, :116, :127, :155, :156 (written in `search`), :484 (`quickest_runs`' `neighbours`,
  the near lists and greedy pairs: the one reader whose result can move, as said at the top);
  order_table_tests.rs:128.
- `NEAREST`: order_table.rs:10, :132, :492; order_table_tests.rs:131.
- `searches` (test counter): order_table.rs:26, :75, :135; read by nothing today, read by the new test.
- `check_cold_rows`: order_table_tests.rs:126, no caller.
- Open trees: t6972 (T-6972 L2) edits `quickest_runs` in this file (its `current_best`), not `HopTable`; nothing
  here touches `StopMemo`, platforms.rs, lines.rs, crossovers.rs or edits.rs. No other open tree touches the file.

## Deletes
- `search`'s `target` parameter and its break; `hop`'s own miss loop and its "target not found" condition.
- `check_cold_rows` (dead; its one-search-per-row claim was about prepare only).
- The temporary scopes and the probe.

## What the player will see
A stop click on a long line shows up faster when it is the first on that line since loading or since a track edit.
On the Seoul save, line 15 at Yongsan spends about 1.0 s of its click (after the hover) in the stop-order check; this
removes its repeated searches, expected to bring it near the second click's figure, which the probe measures. No
answer changes on the clicks measured, no new player text. Changelog, only if the Seoul figure drops: "The first stop
click on a long line shows up faster" (`--note T-7101`).

## Not asked for
- Warm the hop table while the hover's answer is on screen (the hover leaves the order check out): the click would
  skip even the first search per heading, but the hover would wait for it. Worth trying after this lands?
- One table for all lines (keyed by tram and turn costs, not line): stations two lines share, as Yongsan is for
  lines 14 and 15, would be searched once. Worth its own task?

## Goals
Adds no refusal, rollback or undone edit; Track 4 and Track 9 untouched. Performance 1 (the wait grows with what
the edit touches) gets truer. No goal less true.

## Edit time and derived state
- **Edit time:** removes repeat searches from one heading. Added: an on-demand search no longer stops at its
  target, so a heading that needed one far hop settles out to the radius (the line's round trip). That is the same
  ceiling master already pays whenever a hop is missing; no whole-save scan, no cache skipped, nothing per preview.
- **Derived state:** the table only (times and misses), owned by `HopTable`, dropped as now on any track edit, on a
  line or turn-cost change, and on load. Nothing new to keep in sync.

## Tests and stop rules
- **New `t7101_far_hop_searches_its_heading_once`** (order_table_tests.rs, fixture `city_loop(true)` in the same
  file): after `HopTable::prepare`, asking every hop from one heading adds at most one search (`searches`), asking
  them again adds none, and each equals the hop a fresh table gives.
- **`t6283_table_hops_match_the_router`** and the route_tests R77 checks pass unchanged.
- **Full suite** (`agent_cargo.py test`).
- **Probe** on master first (before any production edit), then on the tree, same session.
- **Stop rules:**
  - On master, hop searches under half of the first L15 Yongsan click's `quickest_runs` seconds: stop before any
    production edit and report the split by scope.
  - The tree's L15 click `quickest_runs` not below master's in the same run: report.
  - Any Seoul answer or runs after a click, or any Asia pair's tier, code, issues or digest, differs from master's:
    report it with the line and both orders, never patched around.
  - The Asia sweep's `quickest_runs` total above master's in the same run: report it per line (the resumable search
    above is the fallback, as its own task).
  - A test whose expected result changes: stop and report (trainworld/CLAUDE.md "A failing test").
- **Report:** per Seoul target, master and tree, first click and repeat click: `quickest_runs` seconds (also as a
  percent of that click's wait), hop searches, entries popped; Asia totals.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `... test t7101_seoul_order_check -- --ignored
  --nocapture`, then `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Edit speed": Rust tests and one `edit_bench` NYC run asked of the orchestrator; no app change, no WASM.

## Production files
- trainworld/sim/src/track/wasm/order_table.rs#HopTable#search#hop#prepare_with
- trainworld/sim/src/track/wasm/order_table_tests.rs#t7101_far_hop_searches_its_heading_once#check_cold_rows#t7101_seoul_order_check (probe temporary)

## Order with T-6972, estimate and builder
- **T-6972:** no wait needed. Its L2 edits `quickest_runs`' `current_best` in the same file; this edits `HopTable`
  only, so whichever lands second rebases cleanly. The probe copies T-6972's probe shape but sits in its own file.
  If L2 lands first, the master run for the probe is that master.
- **Estimate:** about +40/-30 production lines plus the temporary probe. Similar: t6399 (+50/-19), t6932 (+143/-64,
  95 min), L1 of T-6972 (+160/-56, first report after 37 min). Two Seoul runs, the Asia sweep and the suite:
  **about 60 min**, under 45 if the probe stop rule fires. **Builder: Gemini Neon** (sim/ track work).

VERDICT: simplest
