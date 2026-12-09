I couldn't save the plan to a file: the Write tool is turned off in this session, so the full plan is below. I only read code; nothing was run, including the T-5529 test.

# T-5529 plan: a re-split never adds a partway reversal (left-hand toggle)

Written 12-09 against master `cf64e4926`. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `app/`. The task's line references are stale: the weak assert is now at `wasm/tracksel_tests.rs:74-75`, in `t3662_one_kerbside_piece_switched` (:61-83).

## Context
- T-5414 Exit A weakened t3662. After a one-way kerbside leg was set to two-way, left-hand `lines[1]` (`[p, n, s, q]`) broke, so line 75 only checks `line_broken == check_line().is_err()`.
- T-5484 and T-5674 both said to try the strict assert once. Neither recorded doing it (`notes/T-5674.md` has no t3662 entry). T-5484 is closed, so T-5529 is unblocked.

## What master does now (from reading the code)
- **The scene:** `kerbside(right_hand, 40.0)` at `tracksel_tests.rs:29`. Two one-way single legs run between double track. N is on the north leg, S on the south leg, and they are not linked into a complex.
- **Left-hand stored line:** the north leg runs east, which is run 0's way. So run 0 is `[p, n, q]`, run 1 is `[q, s, p]`, and the stops are `[p, n, s, q]`.
- **What `set_edge_oneway(north, 3)` does:**
  - `affected_lines` (`world/impact.rs:226-231`) finds the line stale and marks it `Why::Kept`.
  - `rederive_ops` then calls `resplit_routed` (`impact.rs:302`).
  - The writer `autofill_in` (`runs.rs:442-509`) puts N in both runs, because N is no longer way-limited (:490-491). S stays in run 1 only, because it is still a leg stop (:450-457).
  - The candidate run 1 is `[q, s, n, p]`. A westbound train can't stop at S and then N on the parallel leg without turning back. The router allows partway reversals on open lines (`net/cycle.rs:809-825`), so it shuttles via the track ends at P and Q.
- **The accept gate checks run 0 only** (`runs.rs:727`), so it takes that candidate. The result is either broken by `check_line` (the original report) or "unbroken" with two silly reversals.
- **Right-hand** is the mirror case: the north leg is run 1's, and the candidate is run 0 `[p, s, n, q]`. Step 1 shows which hand fails and how.
- **The kept runs stay valid after the switch.** `refresh_line_views` (`runs.rs:877`) runs on every derive and rebuilds `line_ones`. N is now in one run only and `can_one_stop(N)` holds, so the return-run check passes N (`validate.rs:419`, `perdir.rs:266-273`). N's settled side is 0 or 1 (`runs.rs:52`).

## 1. Simplest model and invariant
- **Invariant:** a re-split the game makes on its own (after a track edit, or on load) is kept only where the line then reverses partway no more often than the cycle it has now. Otherwise the line keeps its stored runs.
- **One owner:** `resplit_routed` (`runs.rs:714`). All three re-split callers go through it.
- **It is the rule the game already uses** for platform-only edits: `route_on_track` (`wasm/platforms.rs:427-442`, `runs_partway_reversals(...) <= now`). It also matches T-5681's ranking and E10's rule for loops.
- **Why nothing simpler works:**
  - **Store the run split once** and never re-split while the stored cycle still runs. This is simpler code, and T-5529 would go away. But it undoes E11 as T-5674 applied it on 12-08: a station whose platform now serves both ways gets both runs (`runs_tests.rs:664-665`, P-N-Q goes back to N in both runs). That is a rule change, not this task. The split is derived because R19 and E11 say so.
  - **Teach `autofill_in` about reach:** it only sees run 0's path. Reach needs the router, and `resplit_routed` already runs it.
  - **Validate only,** as `load.rs:150-154` does: a run that shuttles via P and Q is valid, so it would still be accepted.
  - **Compare cycle cost:** every added stop costs dwell time, so this would also refuse T-5674's P-N-Q case. Counting reversals tells "a stop on the way" apart from "a stop that needs turning back".

## 2. Steps
1. **Test first,** in `wasm/tracksel_tests.rs` `t3662_one_kerbside_piece_switched`:
   - Add a helper `fn reversals(a, l)`: `net.runs_partway_reversals(net.line_runs(l), [net.line_path(l), &net.back_path(l).unwrap_or_default()], net.line_balloon(l))`.
   - Record `reversals` for each line before the switch.
   - Change the switch call to `assert_eq!(a.set_edge_oneway(piece, 3), 0)`.
   - For every line, assert `!line_broken` (with `check_line` in the message) and that `reversals` did not go up.
   - For `lines[1]`, assert that no run lists both N and S.
   - Run it once on the unchanged code, both hands, with `--nocapture`, and write which assert fails per hand into `notes/T-5529.md`.
   - **If nothing fails:** land the test alone, skip steps 2-4, and T-5529 closes (T-5674 already fixed it).
   - **If `lines[1]` is broken with its runs unchanged** (no candidate was taken): the gate isn't the cause. Stop and report `check_line`'s issue and `line_ones(lines[1])`. The next suspect is the validator reading the derived `line_ones` (`net/store.rs:974`, `runs.rs:871`).
2. **`runs.rs` `resplit_routed` (:711-728):**
   - The parameter `path: Option<&[PathEntry]>` becomes `base: Option<[&[PathEntry]; 2]>`, the line's cycle now. The hint is `base.map(|b| b[0])`.
   - After `settle_auto` and before the existing fixed-point test, return None when every path of `base` still runs (`net.path_runs`) and the candidate has more reversals than the base. The candidate count is `net.runs_partway_reversals(&settled, [&cy_runs[0], &cy_runs[1]], d.balloon())`. The base count is `net.runs_partway_reversals(&d.runs, base, d.balloon())`.
   - A base that no longer runs (a broken line, an old save) gets no bound, as now.
   - Add the third accept condition to the doc comment.
3. **Callers:**
   - `world/impact.rs:302` passes `Some([&d.path, &old_back])`.
   - `impact.rs:350` passes `Some([&runs[0], &runs[1]])`, the old runs just routed.
   - `world/load.rs:145` passes `Some([&d.path, back])`, where `back = d.back.as_ref().map_or(&[][..], |b| &b.path[..])`.
4. **Docs:**
   - `docs/track-rules.md`, a new row after E11 (:113): `| E19 | A line keeps its stops per run where splitting them again would make it reverse partway more often than it does. | exception to R19 | runs.rs resplit_routed | wasm/tracksel_tests.rs t3662_one_kerbside_piece_switched |`
   - `docs/track-and-service.md:1553-1554`: "A re-split takes effect only where the line then routes on existing track, its new route splits it the same way, and it reverses partway no more often than before; otherwise the line keeps its runs and route."
5. **Changelog,** only if step 1 showed a break or added reversals: `tools/changelog.py add` in the closest area with `--fix`: "Setting one track of a split back to two-way no longer breaks a line that stops on both tracks, or sends it back and forth between them."

## 3. Readers (owner first)
- **`resplit_routed`** (`runs.rs:714`); all three callers change:
  - `world/impact.rs:302` `if let Some((cand, runs, ())) = resplit_routed(net, &d, Some(&d.path), cx, |ld| route_once(ld, lap1_only)) {`
  - `world/impact.rs:350` `} else if let Some((cand, runs2, ())) = resplit_routed(net, &d, Some(&runs[0]), cx, |ld| route_once(ld, lap1_only)) {`
  - `world/load.rs:145` `let hit = crate::track::runs::resplit_routed(&self.net, &d, Some(&d.path), &cx, |trial| {`
- **`resplit`** (`runs.rs:687`), unchanged, which the gate wraps: `runs.rs:721` and `:727`, `world/impact.rs:229` (the stale test), `runs_tests.rs:626` and `:773`, `wasm/stand_in_tests.rs:113`.
- **`runs_partway_reversals`** (`net/validate.rs:693`) gains one reader, `runs.rs` `resplit_routed`. The existing readers:
  - `wasm/platforms.rs:438` `net.runs_partway_reversals(&o.runs, [net.line_path(id), &back], o.balloon())`
  - `wasm/platforms.rs:442` `let fits = |rs| !moved || net.runs_partway_reversals(&base.runs, [&rs[0], &rs[1]], base.balloon()) <= now;`
- **The rule text:**
  - E19, new, beside E11 (:113), which also names `resplit_routed`.
  - `track-and-service.md:1553-1554`.
  - `route_on_track`'s doc comment (`platforms.rs:427-430`) states the same bound for platform edits. That's a second copy; name it in the report.
- **Open trees:** none of them edits `resplit_routed` or t3662.
  - t5348, t5878 and t5910 have an older `impact.rs` (the calls are at :286 and :334), but the text is the same.
  - t5348 edits shunt, stubturn and crossovers only.

## Deletes
symbols: none
net lines: about +30
- `wasm/tracksel_tests.rs:74-75`: the T-5417 comment and the weak `line_broken == check_line().is_err()` assert.
- `wasm/tracksel_tests.rs:76-80`: the refusal branch. `Issue::OneWayNoWay` is never built anywhere in `sim/src` since T-5417; it is only matched (`wasm.rs:578`, `copy.rs:96`, `rebuild.rs:990`).
- `resplit_routed`'s `path` parameter, replaced by `base`.

## 5. What the player will see
- **Today:** a split runs as two one-way single tracks with a stop on each, and a line stops at both, one each way. Setting one of the two tracks back to two-way can break that line, or make it run back and forth between the two stops.
- **After this:** the line stays as it was, one stop each way. The one-way preview shows the same, since it is a dry run of the same edit.
- **Unchanged:** a line that stops only on the switched track still starts stopping there both ways, where that needs no turning back.
- **On load:** a line whose re-split would add a reversal keeps its saved stops per run.
- There is no new player text.

## 6. Edit time
- **The bound costs** two `runs_partway_reversals` calls per routed candidate, each linear in the path length. There is no world scan, no loop over stops, pairs or lines, no skipped cache, and no whole-save work per edit or preview.
- **A refused line stays stale:** `affected_lines` (`impact.rs:228-231`) proposes it again on each edit that touches its stops. That costs one routed candidate, the same as refused candidates cost today.

## 7. Derived state
- **Nothing new is derived.** The run split itself (R19/E11) and the `line_ones`/`line_plats` caches (rebuilt every derive, `runs.rs:877`) are derived already and unchanged.
- **What changes:** stored runs may now differ from the writer's answer, for lines where that answer would add a reversal. Nothing has to be kept in sync for that.

## 8. Production files
- `runs.rs`
- `world/impact.rs`
- `world/load.rs`
- `wasm/tracksel_tests.rs`
- `docs/track-rules.md`
- `docs/track-and-service.md`
- `notes/T-5529.md` (the step 1 result)
- `runs_tests.rs`, only if the stop rule below fires

## 9. Done command, tests, fixture
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t3662 -- --nocapture` (step 1, then again after the fix)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5674` (leg flips, reload, refused re-split)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (needed because the change can keep old routes; her 12-08)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` (the load path on the real NYC and Tallinn saves)
  - `node trainworld/checks/gates.mjs --change fix`
- **Not needed:** no app change, no WASM build, no game run. The orchestrator runs the NYC figure diff beside the landing.
- **Fixtures:**
  - The scene is t3662's own `kerbside(right_hand, 40.0)` (`tracksel_tests.rs:29`).
  - For asserting "refused keeps its runs and route", copy `t5674_refused_resplit_keeps_old_runs_and_route` (`runs_tests.rs:782`).
  - The linked twin of the scene is `kerbside_complex` (`runs_tests.rs:573`).
- **Stop rule:**
  - If `t5674_resplit_invariant_across_leg_flips` fails only on its `[p, n, s, q]` line at the "two-way" step, with `resplit` returning Some, then its candidate there added a reversal. Switch `check_all`'s stale test (:626) from `resplit` to the accept rule (`resplit_routed` with a `route_cycle` closure, expecting None), and say so in the report.
  - On any other failure, report the test and the two reversal counts. Don't loosen any assert.

## 10. Estimate and builder
- **Similar finished work:**
  - t5912b took about 41 min for +62/-64 (`launches.jsonl:539`, `landings.jsonl:352`).
  - t5866 took about 75 min for +112/-98 (`launches.jsonl:532`, `landings.jsonl:349`).
- **This task:** about 50 min (roughly +40/-10, plus the full suite). About 20 min if step 1 shows master already holds and only the test lands.
- **Builder:** Gemini Neon; every command above is on its allowlist.

## Gaps, with owners
- **A new line written while N's leg is already two-way** has no stored cycle to fall back on, so the writer still puts N in both runs. Owner: T-5876; add this to its Goal.
- **Edit-time re-splits are never checked with `check_route_with`,** though load checks them (`load.rs:150-154`). This joins this landing only if step 1 shows an accepted candidate with no added reversal failing `check_line`. Otherwise it is a new task.
- **`Issue::OneWayNoWay` is dead.** Its pieces: `net.rs:1010`, `app/src/game/issues.ts:163`, `rebuild.ts:74`, `protocolEdits.ts:136`, and the docs at `wasm/oneway.rs:55` and `:104`. Owner: the code health review.
- **The kerbside fixture is copied** (`runs_tests.rs:573` copies `tracksel_tests.rs:29`). Owner: the code health review.

VERDICT: simplest
