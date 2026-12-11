# T-6094 plan: removing a stop takes it out of both runs

**Call made mid-build (orchestrator 2, after the Opus code-written review, artifacts/trainworld/claude-reviews/t6094-code-written.md):**
`end_line_at` removing by station dropped kept visits ([A,B,C,B,D] ended at C gave [A,C]). Ending a line at stops
index i keeps stops[..=i] and cuts every run by position (one helper, `keep_cut_run`, with `runs::drop_stops_where`);
it is the same R35 rule (an ended line keeps every stop before the cut, in every run), not a second rule.
`drop_stop` goes straight through `take_stop` (`removal_runs`), so the private `drop_stops` wrapper is gone.

Written against master b20425738 (T-6120 landed), read-only. Paths are under `trainworld/sim/src/track/` unless they
start with `app/`. Her save was run on master's built WASM (app/src/wasm/track, built 02:58 after b20425738) with a
scratch probe: `artifacts/trainworld/scratch/plan-t6094/probe.mjs` (outputs `out-*.txt` beside it).

## What her save shows on master
Her save (`artifacts/trainworld/scratch/t6073/fetched/her-helsinki-day-99-lines46-47.save`) holds the after-state:
Line 47 (id 52) is exact, asymmetric, stops Southwest Maekula, Southeast Harku, Maekula 3, run 0 going round the whole
ring (923 ... 934, 933, 923 ... 924), Southeast Harku one-way (run 0 only). Line 47a (id 53) is the same stops with a
reversal at 934. The four-stop line from her screenshot is not in the save, so it was rebuilt on its stations:

| Built as (on line 47's stations) | Maekula 2 out by | Result on master |
|---|---|---|
| `set_stops` [SW Maekula, Maekula 3, Maekula 2, SE Harku], simple | `drop_stop` (list x) | 3 stops, both runs at each, no ring |
| the same | `toggle_stop` (map click) | the same |
| five click orders (W32H, H23W, W3H2, WH32, 2W3H), simple | `drop_stop` and `toggle_stop` | no one-way stop in any of the 10 |
| `set_stops` as above, then exact on | `toggle_stop` | 3 stops, both runs at each |
| `set_stops` as above, then exact on | `drop_stop` | **run 1 still stops at Maekula 2**: one-way stop, line asymmetric |

Her two follow-ups also work on master, on the saved Line 47 as it is:
- Exact mode, clicking Southeast Harku's other platform (`platform_stop` side 0 place 1): both platforms on, line no
  longer asymmetric. `add_exact_stop_after` into run 1 also keeps run 0's stop (or is refused where it can't go).
- Simple mode (exact off), shift-click Southeast Harku (`one_way_stop`): served both ways again.

So her simple-mode report (ring plus one-way Southeast Harku) no longer happens. Her build was before T-6073 (17:59),
T-5687 (old stop router gone, 21:16), T-6102 and T-6120; T-5862's plan guessed the stop router, and T-5687 removed it.
What is left of the Goal is the last row: **`drop_stop` and `end_line_at` on an exact (or asymmetric) line take the
stop out of run 0 only**, so the removed stop stays as a one-way stop of run 1. The player reaches this from the group
view's stop cells (GroupInspector.tsx:307-308, `c.index` into the line's stops), and from the line panel's plain list
when an exact line has no visits yet (LineInspector.tsx:839). The index is also read in the wrong list: the callers send
an index into `line.stops`, while the exact branch reads it as an index into `runs[0]`; the two differ where `sync_stops`
merges a return-side one-way stop into `stops`.

## Simplest model and invariant
- **Invariant (R35):** removing a stop or ending a line at a stop takes those stations out of every run that stopped
  there, and leaves every other stop's runs as they were (a stop served both ways stays served both ways). The index
  `drop_stop` and `end_line_at` take is always into the line's stop list, the list every caller reads.
- **Model:** one removal for all three player paths. The map click (`take_stop`) already does it right with
  `removal_runs` (drop the station from both runs with `drop_station`, then refill a simple line from the stations
  left). `drop_stops` builds the same `removal_runs` from the stations at `stops[lo..=hi]`, and its own two branches
  (refill for simple lines, `remove_at` on run 0 for the rest) go.
- **Why nothing simpler:** nothing is derived and repaired here; the runs are stored once. The fault is a second removal
  path with its own index space and its own "simple" test (`!exact && !exact_asymmetric`, beside `routes_simply` in
  `removal_runs`). Deleting it is the fix.
- **One behaviour change to name:** on a loop that lists a station twice (every pass), the group view's x on one pass
  now drops every pass, as the map click already does (T-4114 "every visit of it"). The line panel already sends
  `setStops` for that case (LineInspector.tsx:835 `again`), so only the group view changes.

## Changes
- **wasm/lines.rs `drop_stops`:** bounds against `d.stops.len()` for every line (bus/ferry and range refusals stay);
  `gone` = the stations `d.stops[lo..=hi]`; `d.runs = removal_runs(net, id, &d, keep)` with keep false where
  `serves` or `node` is in `gone` (the shape `take_stop` uses); commit as now (`EditKind::Removal`, `allow_dup` true).
  Delete the `simple` flag, the `n` switch, the `refill` call and the `remove_at` loop.
- **wasm/lines.rs `drop_stop`, `end_line_at`, `drop_stops` doc comments:** say what is true: the stations go from both
  runs, the line is routed again by `commit_runs`, never refused for a reversal (R35). The "keeps the path" and
  "refused if a train turns back there" lines are stale since T-5416.
- **wasm/lines.rs `take_stop`:** unchanged (it is the model). If the builder wants one helper, `take_stop` and
  `drop_stops` may share a `runs_without(net, id, &d, &[stations])`; not required.
- **docs/track-and-service.md**, group view paragraph (around :1716): "`drop_stop(line, i)` takes a stop out of both
  directions, an exact line's too". **docs/track-rules.md R35:** code column adds `wasm/lines.rs` `removal_runs`, test
  column adds the new test; rule text gains "from every run that stopped there".

## Readers, from a search
| Thing | Readers | Owner |
|---|---|---|
| `drop_stop` | app: clockEdits.ts:463 (ops from GroupInspector.tsx:308, LineInspector.tsx:839; preview lineToolAhead.ts:78-81, index into `line.stops`); bins: edit_fuzz.rs:378, lanes_parity.rs:402; tests: runs_tests.rs:225, :397; oneleg_tests.rs:201, :234, :460, :916; quad_edit_tests.rs:289, :301, :325, :328; scan_tests.rs:99; tram_tests.rs:189; vias_tests.rs:492 | wasm/lines.rs `drop_stops` |
| `end_line_at` | app: clockEdits.ts:465 (GroupInspector.tsx:307, LineInspector.tsx:839); edit_fuzz.rs:381; tests: oneleg_tests.rs:464, :916; quad_edit_tests.rs:310-322 | the same |
| `removal_runs` | lines.rs:474 (`take_stop`), links.rs:1204 (station delete), stop_edit_tests.rs:630; after this, also `drop_stops` | wasm/lines.rs `removal_runs` |
| `refill` | lines.rs:345 (`drop_stops`, goes), :1521 (`removal_runs`, stays) | wasm/lines.rs |
| `remove_at` | lines.rs:348 (goes), platforms.rs:313 (`remove_exact_stop`, one visit by design), :837, runs_tests.rs:410 | runs.rs |

Tests that read the exact branch: runs_tests.rs:397 (`drop_stop(l, c_idx)` on an exact line, run-1-only B kept). Its
`c_idx` comes from `runs[0]`; there `stops == runs[0]` (B is not `one`, so `sync_stops` doesn't merge it), so the index
is the same and B is still kept (keep removes only C). It should pass unchanged; if it doesn't, stop and report.
runs_tests.rs:225 (`t5416_removal_never_refuses`, exact half) drops by index 1, 1, 0 on a symmetric line: unchanged.

## Deletes
- `drop_stops`: the `simple` flag (`!d.exact && !exact_asymmetric`), the `n` index switch, the `refill` call, the
  `remove_at` loop over run 0.
- Stale doc lines on `drop_stop` (keeps the path, refused at a reversal).

## What the player will see
Removing a stop from a line group's stop cells (or shift-clicking to end the line there) on a line with exact stops now
takes the station out in both directions. Before, the trains coming back still stopped there and it showed as a
one-way stop with a half dot. The map click and the line panel already did this. Her Line 47 case (a simple line
turning into a ring with a one-way Southeast Harku) no longer happens on master; nothing in this task changes it.
Changelog: one `--fix` item in the lines area ("Removing a stop in a line group's view takes it out in both
directions on lines with exact stops"). No new player text.

## Edit time
No new scan. `removal_runs` is what a map click already runs per removal: one pass over each run, and a refill only for
a simple line, as `drop_stops` does now. No cache skipped, no whole-save work per edit or preview.

## Derived state
None new. `stops` is still written only by `sync_stops` at commit.

## Production files
- `trainworld/sim/src/track/wasm/lines.rs#drop_stops#drop_stop#end_line_at`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6094_removing_a_stop_takes_it_out_of_both_runs`
- `trainworld/docs/track-and-service.md` (group view paragraph)
- `trainworld/docs/track-rules.md` (R35 row)

Read only: wasm/platforms.rs (`routes_simply`, `commit_runs`), runs.rs (`drop_station`, `sync_stops`),
app/src/ui/inspector/GroupInspector.tsx.

## Overlap with open trees
- **t6122** edits wasm/lines.rs `set_stops_data`, `set_line_with_trains`, `line_one_way_by_track`, docs/track-rules.md
  (E9, E13, E26) and docs/track-and-service.md ("One way by its track", :1824-1829). Same files, different functions,
  rows and paragraphs: no function overlap; a text rebase at most.
- **t6080** (ways, compile, net.rs, save): none.

## Test, done command, fixture
- **New test** `t6094_removing_a_stop_takes_it_out_of_both_runs` in wasm/stop_edit_tests.rs, fixture copied from
  `t5684_stop_edits_keep_the_order_given` in the same file (`scenes::straight(2, 4000.0, A..D)`, line A, B, C, D,
  `construct_all` if blueprint). For simple and for exact (`set_line_exact(l, true)`):
  - `drop_stop` at B's index in `line_stops`: B in neither run (`runs::stops_at` false), A, C, D each in both runs,
    `line_stop_runs(l)` empty, `line_exact_asymmetric(l)` false.
  - undo, then `end_line_at` at C's index: the stop past it (D) is in neither run, A, B, C in both.
  - Write it first and run it on the tree before the fix: the exact half must fail (run 1 keeps B); the simple half
    passes. If the exact half passes on master, stop and report.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the stop edit, runs, oneleg, quad_edit, exact and
    vias suites are the ones that read this; the full suite is not needed: no route or capacity rule moves)
  - `node trainworld/checks/gates.mjs --change fix`
- **Optional re-check on her save** (no WASM build needed for the verdict, already run on master): after
  `agent_cargo.py wasm` in the tree, `node artifacts/trainworld/scratch/plan-t6094/probe.mjs rebuild-exact` with
  the import path pointed at the tree's `app/src/wasm/track`: after `drop_stop`, `one_stops` is empty.
- **Budget:** "Trip figures, sim" without `--full`; no figure diff (only exact-line group-view removals change).

## Estimate and builder
Similar landings, launch to landing: T-6120 34 min (+47/-11, one comparator and a test), T-6029 59 min (+126/-109),
T-6102 99 min (+12/-9 plus a fixture from her ring). This is about -12/+6 production lines, two doc lines and one
test of about 30 lines: **about 40 min (30-60)**. Builder **Gemini Neon** (track rework).

VERDICT: simplest
edit time ok
derived state: none
visible: removing a stop in a line group's view on an exact line takes it out both ways (was left as a one-way stop); her Line 47 ring no longer reproduces on master
gaps: her original simple-mode path is not reproducible from the save (it holds only the after-state); ten rebuilds on her stations show no one-way stop on master, so the task's first half is closed by T-5687, T-6073 and T-6120 rather than by this landing
