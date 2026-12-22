# T-7429: loading a save keeps running lines off blueprint track

**Calls made while it was built, 12-22 (orchestrator); they win over the text below.**
- `Network::saved_constructed` (net/paths.rs) judges a two-way line saved with no return by its path and the partner tracks. `was_built` (world/load.rs) is the note's only reader.
- The three new cases sit inside `t7334_built_route_first_through_construct_and_delete`, since R33 is at five tests. `reroute_against_ways` and `reroute_off_passing_sides` have no test: the review settled both by reading.
- T-7426 closed without code, so the held saves were compared with plain master: no line of 1,848 changed.
- Listing lines that stopped while loading for newer saves is Anita's question (a-2026-12-22-6), not built.

**After the plan check, 12-22 (notes/T-7429-check.md, pass with fixes):**
- `Frozen::capture` has a second caller, `Network::frozen_past` (impact.rs, tests only): it passes no note.
- A two-way line with no stored return is judged on its own path reversed (`path.iter().rev().map(|&p| net.reverse_entry(p))`), open or closed, not on `return_path`, which is empty for a closed loop.
- Line numbers in "Left alone" are a little off (service/build.rs): go by the names.

**Goals:** no new refusal, and no goal gets less true. The task has no goal tag.

**Differs from the ask:** TASKS.md suggests reusing `running_before_repairs`. This plan takes a new note instead, for three reasons:
- `running_before_repairs` is read after `TrackWorld::opened` has already routed lines.
- It is empty for saves at `LOOPS_LEVEL` or above whose joins aren't old.
- It answers "did trains run", for the stopped-lines card. A broken line on all-built track would count as not built, and `settle_lines` handles that line correctly today.

**Lands after T-7426.** They meet in `wasm/saves.rs#load`: T-7426 moves the join blocks, and this plan changes calls around them. `wasm/mend.rs` needs no edit here.

## Context

Load repairs ask `line_constructed` each time they route a line. A two-way line with no stored way back answers no, even on fully built track. `stop_every_pass` clears the way back, and some old saves never had one. Such a line is then routed over any track, blueprint included, and stops until Construct. Four other calls use `of_quickest`, which allows blueprint track even when the answer is yes.

## 1. The model

**Invariant:** a line whose saved route was all built is routed on built track first by every step of that load, whatever an earlier step did to its stored data.

- `TrackWorld` gets one yes/no per line, `load_built`, beside `load_routed`. It is never saved.
- It is read once in `reload_with`, right after `migrate_runs` and before `drop_no_track_stops`. The network is derived by then and no step has routed a line.
- It says what `line_constructed` says, with one exception. A two-way line with a path and no stored return is judged on `return_path`, the partner-track return old builds ran.
- One function, `TrackWorld::was_built(l)`, gives the note during a load and `line_constructed(l)` at any other time. Every load step asks it and passes the answer to `View::of_built`.
- `opened` arms the note. The second `reload_with` in `load` doesn't retake it. It is dropped at the end of `TrackApi::load` and of `TrackWorld::loaded`.

**Lines that waited:** they are noted "no" and keep their planned route. `AsBuilt` treats blueprint as the last choice, so a running line with only blueprint left still moves there and waits.

**Why nothing simpler works:**
- Swapping `of_quickest` for `of_built` alone misses every line with no stored return.
- If `line_constructed` ignored a missing return, a waiting line whose blueprint return was just cleared would start running on another route.

**Why T-7334 kept the old ranking on load:** to keep that landing's scope small ("no held route may change"). It didn't find built-first wrong. T-7380 and T-7422 have since moved `settle_lines` and the turnback repairs.

**Track rules:** 0 rows added, 0 removed, 0 reworded. R33 already says this. Only its code column gains `was_built`.

## 2. Places that change

Paths are under `trainworld/sim/src/track/`.

- `world.rs#TrackWorld`: the new field.
- `world/load.rs`
  - `opened`, `loaded`, `reload_with`: arm, take and drop the note. Add `was_built`.
  - `reload_with` fill: route by `was_built`. Where `autofill_in` has no hint, give it `PathHint::Search` with the same view.
  - `drop_no_track_stops`: the same two changes.
  - `settle_lines`: its three questions become `was_built`.
- `world/impact.rs#capture` and `world/reroute.rs#apply_rerouted_inner`: `Frozen.built` is filled from the world's `was_built`. This covers old loops and passing tracks laid on load.
- `passing.rs#outer_plat_ops`: asks `was_built`.
- `wasm/saves.rs`
  - `reroute_against_ways`: takes the world instead of the network, and uses `of_built(was_built)`.
  - `reroute_off_passing_sides`: uses `of_built(was_built)`.
  - `load`: drops the note after `record_stopped`.
- `wasm/turns.rs#plan_view`: still checks `load_repair`, then asks `was_built`. `Laid::load_repair` stays, because `lay_alongside` also reads it.
- `net.rs#View`: the `Quickest` comment no longer lists load's one-time repairs.

**Stop rules:**
- An existing test changes its expected result: stop and report it.
- A held line differs from T-7426's landed result: report the save, the line, both routes, and whether the old route used blueprint track. Don't pin it.

## 3. Readers

Line numbers are master's, before T-7426. The owner of the answer is `TrackWorld::was_built` for every row in this table.

| Reader | Today |
|---|---|
| `world/load.rs:134` missing-return fill | `of_quickest(line_constructed)` |
| `world/load.rs:119`, `:183` stop fill with no hint | Planned |
| `world/load.rs:193` `drop_no_track_stops` | `of_quickest` |
| `world/load.rs:356`, `:375`, `:420` `settle_lines` | `of_built` |
| `world/impact.rs:45`, read at `:61`, `:274`, `:293`, `:358` | `line_constructed` |
| `passing.rs:217`, called from `wasm/saves.rs:143` and `world/reroute.rs:271` | `of_built` |
| `wasm/saves.rs:84` `reroute_against_ways` | `of_quickest` |
| `wasm/saves.rs:169` `reroute_off_passing_sides` | `of_quickest` |
| `wasm/turns.rs:716` `plan_view`, read at `:727`, `:756`, `:790` | `of_built(load_repair && …)` |

**Left alone:**
- `wasm/mend.rs:189` and `service/build.rs:508` don't choose a route.
- `service/build.rs:746` decides whether trains run, so it must read the real state.
- `wasm/route_search.rs:126` and `world/load.rs:951` (`flip_right_hand`, which keeps its own copy) are edits.

## Deletes

- `of_quickest` at its four load calls.
- The separate `line_constructed` questions in the load steps, `outer_plat_ops`, `Frozen::capture` and `plan_view`.
- "Load's one-time repairs" from the `View::Quickest` comment.
- No old ranking stays beside the new one. `of_quickest` itself stays for `impact.rs` and `route_search.rs`.

## 5. What the player will see

Today, if you drew a quicker route beside a running line and didn't construct it, opening the save can move the line onto the drawn track, and its trains stop until you press Construct. After this, the line stays on its built track and keeps running. A line that was already waiting for Construct still waits on its planned route. There is no new text on screen.

Changelog: one track item with `--fix`, such as "Loading a save no longer moves running lines onto track that isn't constructed yet."

### Not asked for

- The load card lists stopped lines only for older saves. Should it also name a line in a newer save that stopped while loading?

## 6. Edit time

Unchanged. The note is one pass over the lines per load. During edits, `was_built` is the same question as today plus one check for a note.

## 7. Derived state

None is kept after loading. The note is a fact about the save, read once, and nothing needs to update it.

## 8. Production files

- `trainworld/sim/src/track/world.rs#TrackWorld`
- `trainworld/sim/src/track/world/load.rs#opened#loaded#reload_with#drop_no_track_stops#settle_lines#was_built` (`was_built` new)
- `trainworld/sim/src/track/world/impact.rs#capture`
- `trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner`
- `trainworld/sim/src/track/passing.rs#outer_plat_ops`
- `trainworld/sim/src/track/net.rs#View`
- `trainworld/sim/src/track/wasm/saves.rs#load#reroute_against_ways#reroute_off_passing_sides`
- `trainworld/sim/src/track/wasm/turns.rs#plan_view`
- `trainworld/sim/src/track/wasm/tram_tests.rs#t7334_built_route_first_through_construct_and_delete` (plus new `t7429_` helpers)
- `trainworld/docs/track-and-service.md` (one sentence in the paragraph on repairs after loading)
- `trainworld/docs/track-rules.md` (R33, code column only)

## 9. Tests and done

R33 already has five tests, so the new cases are helpers called from `t7334_built_route_first_through_construct_and_delete`. Copy `t7380_bypass_scene`. Each case saves, loads with `set_load_level` where a level matters, and then checks. (a) to (d) must fail on today's code.

- **(a) No stored way back:** the scene with a built arc and a quicker bypass, its return removed before saving. After loading, both directions are on built track, the line runs, and the bypass is still blueprint.
- **(b) Way back cleared by `stop_every_pass`:** a running loop line that passes one of its stations without stopping there, beside a quicker blueprint way. After loading it has the extra stop, stays on built track and runs.
- **(c) `reroute_against_ways`:** scene (a) with its return kept and its path stored against the track's way. After loading it runs on built track. `settle_lines` may fix this line first, so it may not reproduce.
- **(d) `reroute_off_passing_sides`:** the old-express scene in `passloop_tests.rs` (`t7194_old_express_moves_to_the_through_track`), with the through track still blueprint. After loading, the express still runs.
- **(e) Waiting lines, which pass before and after:** `t7380_bypass_scene(false, 140.0)`, and a line planned on blueprint beside a built way with its return cleared. Both still wait on the planned route after loading. Construct starts them.

If a scene doesn't reproduce in 2 runs, stop on that case and report the shape you need. (c) and (d) may be left out that way, with a line in the report. (a) and (b) may not.

**Budget row:** "Trip figures, sim", with the full suite and the save check. No benchmarks.

**Done commands:**
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
3. `node trainworld/checks/held-saves.mjs`: all 40 saves, about 14 minutes, against T-7426's landed result.
4. `node trainworld/checks/gates.mjs --change fix`

`held-saves.mjs` compares routes, not whether a line runs, so only the new tests cover running. A failure that also happens on master is reported with master's result.

## 10. Estimate

60-75 minutes for one Claude Opus worker, in one landing. T-7380 (+56/-31) was planned at 40 minutes and T-6604 (+103/-54) took 82. This one falls between them, and held-saves takes 14 of the minutes.

VERDICT: simplest
