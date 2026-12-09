I couldn't save the plan file: this session has no Write tool and the brief is read-only. The whole plan is below. Nothing was run; it was written against master as read on 12-09.

# T-5870 plan: a part-built line keeps the return `part_back` picked

Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

## The fault, traced on master
- `line_stretch_with_back` (net/paths.rs:372-435) returns the stretch, plus the return `part_back` accepted (steps 1-3, :462-492).
- When the stretch covers the whole plan but the line is not constructed:
  - every stop and every outbound entry is built;
  - `back_built` (:354-359) fails, so the stored return still crosses blueprint;
  - so `part_back`'s step 1 (a slice of the stored return) fails, and step 2 (partner tracks) or step 3 (routed) supplies the return.
- `build_line` then drops that return: the `.filter(stretch_is_part)` at service/build.rs:330 is false for a whole-plan stretch.
- It falls through to `build_on(…, running, None)` (:337). There `whole` is true (:354), so `back = net.back_run(l)` (:355). That is the stored return, over blueprint.
- What else goes wrong in that state:
  - `LineSvc.part` stays None.
  - Every `part_of` reader keeps reading the stored return: `line_back_path` (wasm/snapshot.rs:394-411), `runs_on` (service.rs:438), and the Line panel's Construct button (app/src/ui/inspector/LineInspector.tsx:1034 shows it only when `running && partly`).
  - `asymmetric` takes the whole-line shortcut (build.rs:358) instead of reading the return actually run.
  - A two-way line in this state with no stored return at all builds no run 1 and doesn't run.

## Simplest model and invariant
- **One owner decides what a line runs:** `Network::line_stretch_with_back`. It returns `(part, back)`:
  - `part` is None for a constructed line (it runs all of its plan), else `Some(stretch)`;
  - `back` is the return run 1 takes: the stored return for a constructed line, `part_back`'s pick for a part, None where it runs once.
- `build_on` takes both as given, never picks a return itself, and copies `part` into `LineSvc.part`.
- **Invariant:** a running line's run 1 is exactly the return `line_stretch_with_back` accepted, and `LineSvc.part` is Some exactly when that line is not wholly constructed. Nothing re-derives either from stop or path slices being equal.
- **Why nothing simpler works:**
  - **Patching only the filter** (`|| back.is_some()`) plus `part_back.or_else(back_run)` in `build_on`: two places would still decide the return, which is the shape that caused this. `part` would stay None, so `line_back_path`, `runs_on`, capacity (capacity.rs:504) and the Construct button would keep reading the blueprint return.
  - **Always running a slice of the stored return** (dropping `part_back` steps 2-3): this changes what runs. Her layout (one-way double with blueprint turnback crossovers) relies on step 2. That is her call and T-5877's area.
  - **Storing the part-built return on the network:** it depends only on built state and is worked out on each build. Storing it would add a repair after every Construct.

## Steps
1. **net/paths.rs `line_stretch_with_back` (:370-435).**
   - Return type becomes `Option<(Option<Stretch>, Option<(Vec<u32>, Vec<PathEntry>)>)>`.
   - Constructed branch (:381-383) becomes `return Some((None, self.back_run(l)))`.
   - End (:434) becomes `best.map(|(s, back, _, _)| (Some(s), back))`.
   - Rewrite the doc (:370-371) to the invariant.
2. **net/paths.rs `line_stretch` (:366-368):** `.map(|(s, _)| s.unwrap_or(Stretch { stop0: 0, stop1: stops.len(), path0: 0, path1: path.len() }))`. The literal moves here from :382. Its doc (:361-365) is unchanged.
3. **net/paths.rs:** delete `stretch_is_part` (:494-497).
4. **service/build.rs `build_line` (:325-337)** becomes:
   ```rust
   if let Some((part, back)) = net.line_stretch_with_back(l, cx) {
       let ls = build_on(net, l, part, true, back);
       if ls.ok { return ls; }
   }
   build_on(net, l, None, false, net.back_run(l))
   ```
   - A constructed line whose build fails now also tries the preview build.
   - That build fails the same way, because `build_run` succeeds or fails independently of `running`: `back?`, `d_entry?` and `match_run?` (:70, :82, :126) don't read it.
   - So the result is unchanged; it costs one extra failed build, and only on such lines.
5. **service/build.rs `build_on` (:341-388).**
   - The signature becomes `(net, l, part: Option<Stretch>, running, back)`.
   - `stops`/`path`/`stop0` come from `part`, else the whole plan.
   - `fwd_stops = &all_fwd[stop0..stop0 + stops.len()]`.
   - `ls = LineSvc { part, ..Default::default() }`.
   - Delete `whole` (:354) and the return pick (:355).
   - The asymmetric shortcut (:358) reads `part.is_none()`.
   - Add `Stretch` to the `net` import (:7).
6. **service.rs `part` doc (:177-178):** "T-3474: while its plan is not wholly constructed, the part its trains run (all of the plan when only its return is unbuilt); None for a constructed line or a preview."
7. **docs/track-and-service.md:2285-2292:** add one sentence. "A line whose stops and outward track are all built but whose way back is not counts as partly built too: it runs its whole plan out and comes back as above."
8. **Test:** add it to wasm/polylines_tests.rs after :788 (see the Done section).

## Readers, from a search
- **`line_stretch_with_back`** (owner net/paths.rs:372): service/build.rs:327 and net/paths.rs:367. Both change in steps 1, 2 and 4.
- **`line_stretch`** (signature unchanged): net/paths.rs:628 `stretch_runs_once`; tests.rs:195, :246, :352, :384; wasm/exact_tests.rs:2260.
- **`stretch_is_part`** (deleted): service/build.rs:330 only. No doc names it or `build_on`.
- **`build_on`:** build.rs:331, :335, :337, all inside `build_line`.
- **`LineSvc.part`** (owner `build_on`, from step 1). These now also see `Some(whole plan)` for the fixed case:
  - **sim:**
    - service.rs:438 `runs_on`, through capacity.rs:504, spacing.rs:194, wasm/kept.rs:1130, wasm/money.rs:381;
    - spacing.rs:186; wasm.rs:664; wasm/kept.rs:293, :405; wasm/money.rs:397; wasm/runrows.rs:97-101 (the faded slices come out empty);
    - wasm/snapshot.rs:373 `line_part`, :389 `part_of`, which feeds `line_run_stops` :382, `line_run_path` :386 and `line_back_path` :398-401.
  - **app:**
    - app/src/workers/stateRowsParts.ts:611-615 and clockPatchLines.ts:55-70;
    - app/src/game/invariants.ts:94-98: `planStops` starting at 0 equals the run's stops, so it passes;
    - LineInspector.tsx:592, :602, :698, :922, :979, :1034.
  - **tests:** tests.rs:211, :223, :264, :345, :354; exact_tests.rs:2265; polylines_tests.rs:738, :758, :780. None build the fixed case, so none change.
- **`LineSvc.asymmetric`** (owner `build_on`): demand/network.rs:526; service.rs:304; span.rs:337; wasm/snapshot.rs:500, :508; build.rs:366.
- **Run 1's entries** (`ls.runs[1].segs`) already drive the T-5833 rows: wasm/polylines.rs:404 (faded) and :445-464 (turn rows), and wasm/runrows.rs:77-84. They follow the fix with no edit.
- **Readers of the stored return:** `back_run` at paths.rs:308, :449, :561; validate.rs:710; passing.rs:427; save/migrate_runs.rs:164; vias.rs:298; wasm/detour.rs:75; wasm/lines.rs:158; wasm/polylines.rs:318 (the return spine); wasm/vias.rs:183, :270, :349. These read the plan, not what trains run, and stay unchanged.

## Deletes
```
## Deletes
- net/paths.rs:494-497  Network::stretch_is_part
- service/build.rs:330-337  the stretch_is_part filter branch and the third build_on call (two calls remain: running, preview)
- service/build.rs:354-355  build_on's `whole` and its return re-pick (`if whole { back_run } else { part_back }`)
- service/build.rs:341  build_on's `stop_range` and `path` parameters (replaced by `part`)
- net/paths.rs:382  the constructed branch's `None` return (now the stored return)
```

## What the player will see
Take a line whose stations and outward track are all built, but whose way back still crosses blueprint track, for example the crossover where trains turn at one end. Today its trains drive over that blueprint crossover and its round trip counts it. The Line panel shows it as fully running, with no Construct button for what is left. After the fix, its trains come back on built track: the other track of the pair, or a built route. The blueprint stays faded on the map. The Line panel shows it as partly built, with its Construct button and price, and the related-lines toggle is hidden, as on any partly built line. Once the rest is constructed, it runs its stored return as before. Its round trip, trains and riders can shift a little. A line in this state with no stored return at all now runs instead of not running. There is no new player text.

## Edit time
- **No new whole-world scan**, inside a loop or out.
- The stored-return clone moves from `build_on` into the constructed branch, so there is still one clone per build.
- `line_stretch` clones one more return, but its only production caller, `stretch_runs_once`, is itself only called from tests.
- A constructed line whose build fails pays one extra failed build (rare; broken lines return early at build.rs:316).
- No cache is skipped. When services are owed, lines in the fixed state now take the settle path instead of a patch (clockPatchLines.ts:55, `row.planPath`), as every partly built line already does.
- **Edit time ok.**

## Derived state
None stored. `part` and run 1 are worked out on every build, as before. The change removes the second derivation (build_on's slice-equality pick) and adds nothing to keep in sync.

## Production files
- sim/src/track/net/paths.rs
- sim/src/track/service/build.rs
- sim/src/track/service.rs (doc only)
- sim/src/track/wasm/polylines_tests.rs (new test)
- docs/track-and-service.md (:2285-2292)
- No app change, no WASM interface change, no save change. docs/track-rules.md is unchanged: no row covers part-built running, and its Part C says a bug fix doesn't touch the page. The rule enforced is track-and-service.md's "Only constructed track carries trains".

## Done command, tests, fixture
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (run 1 and capacity move for lines in this state, so the full suite per her 12-08 rule)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` (I5 on NYC and Tallinn; new breaks are real, report them)
  - `node trainworld/checks/gates.mjs --change fix`
  - No WASM build or boot-smoke: nothing in app/ or the interface changes.
- **Fixture:** her layout, copied from wasm/polylines_tests.rs:714-729 (`t5833_one_way_double_auto_blueprint_crossover_…`): a 6 km double run, three stations, `construct_all`, then the line, so its auto crossovers are blueprint. There is no scene for it in wasm/tests/scenes.rs, and t5917 is editing that file, so add none.
  1. Construct only the blueprint single-track pieces on `line_path(l)` with `a.construct(&those, &[])` (wasm/links.rs:179, the player's Construct).
  2. Premise asserts:
     - `!line_constructed(l)`;
     - `line_stretch(l)` equals `(0, stops.len(), 0, line_path.len())`;
     - `back_run(l).1` has an entry that is not `entry_built`.
  3. Run it on master first and see red: run 1 has a blueprint entry.
  4. After the fix, assert:
     - `ls.ok && ls.running && ls.part == Some(whole)`;
     - every `ls.runs[1].segs` entry is built (`entry_built(d_path_entry(x))`, as :747 does);
     - no unfaded `line_polylines` row is blueprint (as :763);
     - `check_i5`.
  5. Then `construct_all`, and assert `part.is_none()` and that run 1's entries equal the stored return's `d_entry`s.
  - **Stop rule:** if no blueprint crossover lies on `line_path` alone, or the premise fails in 2 runs, stop and report which crossover lies on which spine. Don't hand-set `line_back`: that needs `allow_invariant_breaks`, against T-5917.
  - These existing tests must pass unchanged: tests.rs:200-401 (the T-3474 set), exact_tests.rs:2238 (T-5669), polylines_tests.rs:714.
- **Budget:** "Trip figures, sim". The orchestrator runs one NYC figure diff at landing, beside it. Probably no NYC line is in this state; if one is, the diff names it.
- **Changelog:** one raw item, `--fix`, area lines: "A line with all its stations and outward track built but its way back still on blueprint track no longer runs trains over the blueprint; it comes back on built track and shows as partly built until the rest is constructed." The fault dates from T-3474 (`build.rs:330`), so it shipped. If the orchestrator finds the case unreachable before T-5669, add `--note "fixes unreleased T-5669"`.

## Overlap
- t5878 (paused for her answer) edits polylines_tests.rs elsewhere (:134-202, :313, plus a new test). The new test goes after :788, a separate hunk.
- t5917 (scene rule checks) may touch the same tests file: check the watch's clash lines at launch.
- T-5877 and T-5687 (queued) edit net/paths.rs around `part_back` and the hop search. This task touches only :361-435 and :494-497.

## Estimate and builder
- About +70/-35 lines.
- Similar finished work, launch to landing: T-5669, the same function family, 59 min (+83/-52, launches.jsonl:438, landings.jsonl:275); T-5665, 29 min (+23/-62).
- **50-65 min including the `--full` run. One landing. Builder: Gemini Neon** (track rework). The brief settles every design call; no advisor.

## Found on the way (not this task)
`stretch_runs_once` (net/paths.rs:627) has no production caller. Its three test asserts (tests.rs:334, :343, :401) repeat `ls.one_way` asserts beside them. It's a code-health fold for later.

On the edge: `LineSvc.part` now also holds a "part" that is the whole plan. That is right by the invariant (not wholly constructed means part), and step 6's doc says so.

Overall: PASS: one landing, nothing found that would be simpler.

VERDICT: simplest

## Amendment 2026-12-09 (Opus review finding 2, artifacts/trainworld/claude-reviews/t5870-review-2026-12-09.md)

links.rs line_parts adds the stored return's stops to Construct Line, so constructing a part-built line also builds its return's stops (the review's one-line fix, accepted by the orchestrator).
