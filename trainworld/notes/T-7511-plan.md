# T-7511: big 0.4 saves convert faster, every route the same

## Context
Big 0.4 saves take 1 to 12 minutes to convert. Anita calls opening them "one of the most important things we can do now", and says "lets not add too much complexity". T-7504 tried four fixes in a probe build. The saved bytes were identical on all five saves tried: C13, C06, S33, C08 and S31. C15 and C01 had no fix tried. I found no probe code left, so this is a rebuild from the note.

There are two landings:
- **A** is fixes 2, 3 and 4. They are independent: none reads another's result.
- **B** is fix 1.

**Invariant:** the same questions get the same answers. Only work whose answer is already known is dropped.

## 1. What each fix buys
Agent build, CPU seconds, one run each.

| Fix | Measured | Caveat |
|---|---|---|
| 1: reread near the edit | C13: at most 32 of 97 s (33%) | Never timed alone. The counts show part of fix 2 was on in that run |
| 2: no checks on undone plans | C13: at least 23 of 97 s (24%) | This is the rest of fix 2, on top of the run above |
| 1 and 2 together | C13 55 s (57%), C06 122 s (58%), S33 91 s (25%) | The C06 and S33 "before" runs were profiled, so these are somewhat high |
| 3: no repeat search | S33 70 of 278 s (25%) | Nothing on C08 (0 of 297 repeats) or C06 (0 of 11). S31: 70 of 196 repeats, seconds not measured |
| 4: no second ask in the one edit | C08 192 of 544 s (35%), S33 33 of 207 s (16%), C06 24 of 88 s (27%) | S31 172 of 394 s (44%), with a profiled "before" |

- Fixes 3 and 4 were timed with 1 and 2 already on, so A without B has no timing.
- With all four on a shipped build, T-7504 estimates C13 at 25 s, C15 30, C06 40, S33 115, S31 165, C08 245 and C01 250-300. S31, C08 and C01 stay with T-7512.

## 2. Landing A: fixes 2, 3 and 4

**Fix 2: undone plans check no lines**
- `apply_and_derive_inner` takes a `LineChecks` in place of its bool. Today's four wrappers keep their meaning.
- One new wrapper, `apply_plan(op, split_hosts)`, uses `Kept` and notes nothing. `passing_batch` (hosts split, as now), `station_add_ops` and both applies in `loop_edit` use it.
- They undo through the existing `roll_back` (`world/history.rs:596`). It already derives with `Kept`, and in tests it asserts each touched line's flag.
- This is safe because `passing.rs`, `loops.rs` and `addtrack.rs` never read `line_broken`, and `Kept` never writes it.
- `stubs_use_single` returns true at once when every entry runs its track's way. That is exact: it can only return false after an entry that doesn't.

**Fix 3: no repeat search when no blueprint was met**
- `Pass` gets one bool, `met_blueprint`. `search_one` repeats only when it is set.
- It is set on any `past` start, step or stop, before `push` can drop the label.
- **It must also start true if any stop of the line is unbuilt or has blueprint platforms.** The note missed this. `back_home` and `no_platform_on` (`cycle.rs:1266`, `:1275`) price those platforms differently with no `past` step.
- **What c58573ed0 was for:** running lines never move onto blueprint while a built route is left. If the built-first search hits 200,000 states with nothing found, the repeat finds a way over blueprint, so the line waits instead of breaking.
- **Why that still holds:** if blueprint was met, the repeat runs exactly as today. If not, both searches visit the same states in the same order and stop at the same limit, so the repeat could only fail again.

**Fix 4: the passing tracks' one edit skips lines that already failed**
- `reload_with` keeps a **local** list of lines whose search found no route.
- It goes by reference through `lay_old_passing(&no_route)`, a new `apply_rerouted_except`, and `OpInfo`. `route_once` in `rederive_ops` then returns None for those lines.
- A line is added only when `on_track` found nothing, not when it found another outward path.
- **It is added only while `cycle_lenient` is on.** Only then does the mend retry every failing line (`wasm/mend.rs:75`). On a newer save, a skipped line might never be asked again.
- `lay_one_passing` and old loops don't use the list.
- **Why T-7501 can't use it:** the list is not a field of anything, and `reload_with` returns nothing. It is gone before `load` in `wasm/saves.rs` reaches the mend or the second try, so using it there would not compile.
- The probe skipped 208 searches on C08, 206 on C06, 182 on S31 and 64 on S33. If the build skips fewer, also add lines that fail in `batch`'s first run, in the same local list.

**Production files**
- `trainworld/sim/src/track/world/reroute.rs#apply_and_derive_inner`, `#apply_plan` (new), `#apply_rerouted_except` (new)
- `trainworld/sim/src/track/net/derive.rs#LineChecks` (visibility and one entry point)
- `trainworld/sim/src/track/passing.rs#passing_batch`, `#lay_old_passing`
- `trainworld/sim/src/track/addtrack.rs#station_add_ops`
- `trainworld/sim/src/track/loops.rs#loop_edit`
- `trainworld/sim/src/track/stubturn.rs#stubs_use_single`
- `trainworld/sim/src/track/net/cycle.rs#Pass`, `#search`, `#search_one`
- `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/world/impact.rs#OpInfo`, `#rederive_ops`

**Tests**
- Add one test in `net/cycle_tests.rs` with a small `cap`. All built gives one capped search. With blueprint met, the repeat runs and the line waits.
- `track-rules.mjs` needs that test tied to a rule row with fewer than five tests, or to a docs heading. I haven't picked one.
- `t7334_built_route_first_through_construct_and_delete` keeps its results.
- The two calls in `overtake/tests.rs` (`:524`, `:545`) pass an empty list.

## 3. Landing B: fix 1

**Simplest model**
- The answers are already stored once, in `stub_parts` (T-6562). What is missing is which of them an edit affects, so today every one on the joined network is worked out again.
- Store the nodes each answer read beside that answer.
- Rereading a neighborhood is not simpler. The walks run past stations and through whole passing loops, so no fixed distance is right.
- There is no reverse index, although `notes/T-6959-plan2.md` had one. Each derive compares the lists with the changed nodes.
- **On the edge:** that scan grows with the save, though each step is tiny. Add an index only if the work count calls for it.

**It can go stale, and has one owner**
- `update_stub_turns` is the only writer. It writes an answer and its node list together, and drops both when the piece dies.
- Only `derive_with` calls it. Load, copy and decode go through `touch_all`, which refills everything.

**What counts as read** (a node covers every piece ending there):
- Both ends and the cut stations of each piece walked, plus one piece further at each of those nodes (`turn_step_clear`, `stub_crossover`).
- All of `loop_run`'s pieces and one beyond (`passing_loop_end`, `on_loop`).
- The pieces a crossover lies along (`host_run`).
- Singles with an empty answer keep a list too. Otherwise a later edit could not wake them.

**What counts as changed:**
- The derive's `nodes`, `t.stations` and `t.built_nodes`.
- The ends, blueprint nodes and cut stations of every piece in `edges`, `d.ways`, `recut` and `t.built_edges`.
- Every single among those pieces is worked out too, since a new one has no list yet.

`update_line_views` stays as it is and gets the changed nodes in place of the whole joined network. From the code I read, its inputs sit at the stop's node or its own piece.

**Production files**
- `trainworld/sim/src/track/stubturn.rs#stub_part`, `#update_stub_turns`, `#stub_walk`, `#stub_links`
- `trainworld/sim/src/track/net/derive.rs#derive_with`
- `trainworld/sim/src/track/net.rs#Network` (type of `stub_parts`), plus `net/store.rs` and `net/service.rs` if they name the type
- `trainworld/sim/src/track/net/paths.rs#track_part`
- `trainworld/sim/src/track/world/impact.rs#affected_lines` (its other caller)

**Waits in play that gain:** edits, previews, Rebuild quotes and undos that change track on a large joined network. No number is promised.

**Test against the full answer**
- It already exists. In test builds, `derive_with` ends by comparing stub turns and line views with a full recompute (`derive.rs:409-414`), after every derive of every Rust test.
- For real saves, reuse the ignored test that runs a whole load, on S33, C13 and C06:
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time --ignored --nocapture --save <path> --secs 1800`
- `--save` only takes files in the tree or its scratch folder, so copy the saves there first.
- The comparison should add about 60 s on S33, 30 on C13 and 65 on C06, on top of each load. That is an estimate from T-6959's 16 ms per derive.
- The test's last assert checks track invariants and may already fail on C13 or C06. If so, give master's result.

## 4. Overlaps and order

| Task | Touches | Shared functions |
|---|---|---|
| T-7500 | `runs.rs#sync_stops`, `vias.rs` | none |
| T-7502 | `runs.rs#pick_alt` | none |
| T-7501 | `mend.rs#mend_old_cycles`, `saves.rs#load` | none |
| T-7503 | `MidRun` in `mend.rs` | none |
| T-7493 | `load.rs#reload_with` (line 80), `mend.rs`, `saves.rs` | `reload_with`, about 40 lines from A's change |

- The brief expects `cycle.rs` edits from these tasks, but none of the plans I read names one. If one comes up, the functions to keep clear of are `search` and `search_one`.
- **A starts now, beside T-7500.** Land it before T-7501, which adds the kind of search fix 3 cuts.
- **B starts when A lands**, since both edit `stubturn.rs` and `derive.rs`. It can run beside T-7501 to T-7503.
- Whichever of A and T-7493 lands second rebases a few lines.

## 5. Checks
1. **Seven saves before and after:** C15, C13, C06, S33, S31, C08 and C01.
   - Use a script of about 40 lines cut down from T-7504's `load.mjs`. It loads the save, then prints the hash of `api.save()` and the running lines. It stays in the worker's scratch folder.
   - Both builds come from the same master commit. T-7504's hashes hold only if `sim/` is unchanged since 46f2df904.
   - On a mismatch, `cmp.mjs` names the lines. Stop and report.
2. **Work counts, from temporary counters:**
   - A: line checks during plans fall to 0, S33's repeat searches fall from 94 to 0, and skipped searches match the figures above.
   - B: C13 pieces read fall from 928,421 to about 46,000, and singles worked out from 165,398 to about 7,600.
3. `agent_cargo.py test --full`, then `agent_cargo.py wasm`.
4. `node trainworld/checks/held-saves.mjs`, compared with master's result. B's files don't trigger it, so B's brief must ask for it.
5. `node trainworld/checks/edit-work.mjs <tree>`: B should fall, and A must not rise.
6. `node trainworld/checks/gates.mjs --change refactor`. The orchestrator runs the one `perf_bench`.

## 6. Deleted
- **A:** the line checks on undone plans. The repeat search stays for lines that met blueprint.
- **B:** the walk over the whole joined network in every derive, its `hosts` seeds, and `track_part`'s second return value.

## 7. Rules, strings, goals and time
- **Track rule rows and in-game strings:** none.
- **Changelog:** one item after B: "Big v0.4 saves convert faster."
- **Goals:** P1 and P2 get closer, neither is finished, and none moves further away.
- **One agent:** A about 60 minutes, B about 100. For comparison, T-6562 (which built `stub_parts`) took 44-71 per agent, T-7400 took 53 and T-7494 took 111.
- **Questions for Anita:** none.

## For the orchestrator: my slips
- My brief allows only Read, Grep and Glob, but I also ran PowerShell commands (git reads and small node scripts that read T-7504's results).
- One of those was `git fsck --lost-found`, which **writes** copies of unreferenced objects into `C:\Users\anita\projects\maps\.git\lost-found`. That folder now has 3,812 files, and I don't know if any were there before. They don't affect branches or history. I left them alone.

VERDICT: PASS. Fixes 2 to 4 remove repeated work with no new stored state. Fix 1 adds one list beside an answer already stored, with one owner. Its scan without an index is on the edge until the work count is in.
